import json
import pytest
from approaches import openeda_cep, openeda_nocep, openeda_periodic
from evaluate_cep import compare_cep, simulate_cep_offline
from llm import LLM
from openeda.models import Event
from run_experiments import execute, parser
from settings import MODELS, ROOT


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    import requests

    def forbidden(*a, **kw):
        raise AssertionError('Network forbidden during offline tests')

    monkeypatch.setattr(requests, 'post', forbidden)
    monkeypatch.setattr(requests, 'get', forbidden)


def _events(sensors_values):
    return [{'t': float(i), 'sensor': s, 'value': v} for i, (s, v) in enumerate(sensors_values)]


def test_non_motion_modalities_exclude_motion():
    assert openeda_cep.non_motion_modality('M17') is None
    assert openeda_cep.non_motion_modality('asterisk') == 'phone'
    assert openeda_cep.non_motion_modality('D01') == 'cabinet'
    assert openeda_cep.non_motion_modality('I06') == 'items'
    assert openeda_cep.non_motion_modality('AD1-A') == 'analog'
    assert openeda_cep.non_motion_modality('AD1-B') == 'analog'


def test_cep_rule_conditions_and_no_duplicate_on_final_observation():
    rule = openeda_cep.ADLEvidenceCEPRule()
    # Phone START -> END triggers once; immediate end=True does not duplicate.
    evs = _events([('M01', 'ON'), ('asterisk', 'START'), ('asterisk', 'END')])
    tr = openeda_cep.count_rule_triggers(evs, rule)
    assert tr == [{'event_index': 2, 'events_observed': 3, 't': 2.0, 'reason': 'phone_start_end'}]

    # Cabinet OPEN -> item -> CLOSE triggers.
    evs2 = _events([('D01', 'OPEN'), ('I06', 'ABSENT'), ('D01', 'CLOSE'), ('M13', 'ON')])
    tr2 = openeda_cep.count_rule_triggers(evs2, rule)
    assert [x['reason'] for x in tr2] == ['cabinet_item_cycle', 'episode_end']

    # >= 15 events and >= 2 non-motion modalities triggers.
    evs3 = _events([('M17', 'ON')] * 13 + [('AD1-A', '2.9'), ('I01', 'ABSENT'), ('M17', 'OFF')])
    tr3 = openeda_cep.count_rule_triggers(evs3, rule)
    assert [x['reason'] for x in tr3] == ['window_15_2modalities', 'episode_end']


def test_periodic_rule_avoids_duplicate_when_exact_multiple_of_25():
    rule = openeda_cep.PeriodicCEPRule(interval=25)
    evs = _events([('M17', 'ON')] * 25)
    tr = openeda_cep.count_rule_triggers(evs, rule)
    assert tr == [{'event_index': 24, 'events_observed': 25, 't': 24.0, 'reason': 'periodic_25'}]


def test_state_updates_on_every_event_and_single_action_at_end(tmp_path):
    model = LLM(MODELS['gemini'], tmp_path, mock=True)
    ep = {'events': _events([('M17', 'ON'), ('D01', 'OPEN'), ('I06', 'ABSENT'), ('D01', 'CLOSE'), ('M13', 'ON')])}
    model.begin('openeda_cep/test', max_calls=5)
    res = openeda_cep.run(ep, model)
    assert model.calls == 2
    assert len(res['intermediate_decisions']) == 2
    assert res['derived']['message_count'] == 5
    assert len(res['actions']) == 1 and res['actions'][0]['success']
    reg = [json.loads(l) for l in (tmp_path / 'activity_registry.jsonl').read_text().splitlines()]
    assert len(reg) == 1
    calls = [json.loads(l) for l in (tmp_path / 'calls.jsonl').read_text().splitlines() if l]
    reqs = [c for c in calls if c['event'] == 'request']
    # Intermediate prompt must contain accumulated attributes/documentation up to trigger, not empty payload.
    first_user = json.loads(reqs[0]['messages'][1]['content'])
    assert first_user['features']['episode_ended'] is False
    assert first_user['features']['documentation']['episode_ended'] is False
    assert first_user['features']['attributes']['message_count'] == 4
    assert 'I06 (medication container)' in first_user['features']['attributes']['non_motion_sensors']
    second_user = json.loads(reqs[1]['messages'][1]['content'])
    assert second_user['features']['episode_ended'] is True
    assert second_user['features']['attributes']['message_count'] == 5
    # Prior decision text/action must not leak into subsequent LLM request context.
    assert 'Mock transport' not in reqs[1]['messages'][1]['content']


def test_final_decision_failure_is_not_masked_by_intermediate_decision(tmp_path, monkeypatch):
    model = LLM(MODELS['gemini'], tmp_path, mock=True)
    ep = {'events': _events([('D01', 'OPEN'), ('I06', 'ABSENT'), ('D01', 'CLOSE'), ('M13', 'ON')])}
    orig_fake = model.fake
    n = [0]

    def fail_on_second(stage):
        n[0] += 1
        if n[0] == 2:
            return {'text': '{invalid json', 'usage': {'input_tokens': 1, 'output_tokens': 1}, 'truncated': False, 'raw': {}, 'model_version': 'mock'}
        return orig_fake(stage)

    monkeypatch.setattr(model, 'fake', fail_on_second)
    model.begin('openeda_cep/fail_end', max_calls=5)
    res = openeda_cep.run(ep, model)
    assert res['status'] == 'failure'
    assert res['decision'] is None
    assert res['actions'] == []
    assert res['derived']['message_count'] == 4
    assert res['stream_stats']['invalid_responses'] == 1
    assert res['intermediate_decisions'][0]['status'] == 'ok'
    assert res['intermediate_decisions'][1]['status'] == 'invalid_response'
    assert not (tmp_path / 'activity_registry.jsonl').exists()


def test_intermediate_invalid_response_does_not_halt_stream(tmp_path, monkeypatch):
    model = LLM(MODELS['gemini'], tmp_path, mock=True)
    ep = {'events': _events([('D01', 'OPEN'), ('I06', 'ABSENT'), ('D01', 'CLOSE'), ('M13', 'ON')])}
    orig_fake = model.fake
    n = [0]

    def fail_on_first(stage):
        n[0] += 1
        if n[0] == 1:
            return {'text': json.dumps({'action': 'RegisterPhoneCall', 'arguments': {}, 'evidence': ['too ' * 16 + 'long']}), 'usage': {'input_tokens': 1, 'output_tokens': 1}, 'truncated': False, 'raw': {}, 'model_version': 'mock'}
        return orig_fake(stage)

    monkeypatch.setattr(model, 'fake', fail_on_first)
    model.begin('openeda_cep/fail_step1', max_calls=5)
    res = openeda_cep.run(ep, model)
    assert res['status'] == 'ok'
    assert res['decision']['action'] == 'RegisterPhoneCall'
    assert res['derived']['message_count'] == 4
    assert res['stream_stats']['invalid_responses'] == 1
    assert res['intermediate_decisions'][0]['status'] == 'invalid_response'
    assert res['intermediate_decisions'][1]['status'] == 'ok'
    assert len(res['actions']) == 1 and res['actions'][0]['success']


def test_nocep_vs_cep_experimental_controls(tmp_path):
    ep = {'events': _events([('M17', 'ON'), ('D01', 'OPEN'), ('I06', 'ABSENT'), ('D01', 'CLOSE'), ('M13', 'ON')])}
    dir_n = tmp_path / 'nocep'
    dir_c = tmp_path / 'cep'
    dir_n.mkdir()
    dir_c.mkdir()

    m_n = LLM(MODELS['gemini'], dir_n, mock=True)
    m_n.begin('openeda_nocep/test', max_calls=10)
    res_n = openeda_nocep.run(ep, m_n)

    m_c = LLM(MODELS['gemini'], dir_c, mock=True)
    m_c.begin('openeda_cep/test', max_calls=10)
    res_c = openeda_cep.run(ep, m_c)

    # Identical final derived ADLState.
    assert res_n['derived'] == res_c['derived']
    # NoCEP triggers on every received event (5 sensory + 1 end_marker = 6).
    sn = res_n['stream_stats']
    assert sn['sensory_events_received'] == sn['sensory_events_processed'] == 5
    assert sn['end_markers_received'] == sn['end_markers_processed'] == 1
    assert sn['sensory_inferences_triggered'] == 5 and sn['sensory_inferences_suppressed'] == 0
    assert sn['end_marker_inferences_triggered'] == 1 and sn['end_marker_inferences_suppressed'] == 0
    assert all(d['window_events'] == 1 for d in res_n['intermediate_decisions'])
    # Causal check: first step attributes in NoCEP see only 1 event (M17), not future D01/I06.
    reqs_n = [json.loads(l) for l in (dir_n / 'calls.jsonl').read_text().splitlines() if l and json.loads(l)['event'] == 'request']
    attrs_0 = json.loads(reqs_n[0]['messages'][1]['content'])['features']['attributes']
    assert attrs_0['message_count'] == 1
    assert 'D01 (kitchen cabinet door)' not in json.dumps(attrs_0)
    assert 'I06 (medication container)' not in json.dumps(attrs_0)

    # CEP suppresses 4 of 5 sensory opportunities and fires at cabinet_item_cycle (window=4) + episode_end (window=2).
    sc = res_c['stream_stats']
    assert sc['sensory_events_received'] == sc['sensory_events_processed'] == 5
    assert sc['sensory_inferences_triggered'] == 1 and sc['sensory_inferences_suppressed'] == 4
    assert sc['end_marker_inferences_triggered'] == 1 and sc['end_marker_inferences_suppressed'] == 0
    assert [d['window_events'] for d in res_c['intermediate_decisions']] == [4, 2]
    assert sum(d['window_sensory_events'] for d in res_c['intermediate_decisions']) == 5


def test_evaluate_cep_on_mock_runs(tmp_path, monkeypatch):
    (tmp_path / 'dataset').symlink_to(ROOT / 'dataset')
    monkeypatch.setattr('run_experiments.ROOT', tmp_path)
    run_dir = execute(parser().parse_args(['--approach', 'openeda_nocep', 'openeda_cep', '--set', 'diagnostic', '--mock']))
    report = compare_cep(run_dir, nocep_dir=run_dir, bootstrap_samples=100)
    assert report['episodes'] == 5
    for key in ['OpenEDA-NoCEP', 'OpenEDA-CEP']:
        rb = report[key]['recognition_breakdown']
        assert rb['early_stable_correct_count'] + rb['without_early_correct_count'] == 5
        assert report[key]['stream_accounting']['sensory_events_processed'] == report[key]['stream_accounting']['sensory_events_received']
    assert report['relative_change_CEP_vs_NoCEP']['total_inferences_pct'] < 0
    assert 'paired_bootstrap_CEP_minus_NoCEP' in report


def test_simulate_cep_offline_diagnostic():
    rep = simulate_cep_offline('diagnostic')
    assert rep['real_inferences'] == 0
    assert rep['state_equivalence_verified'] is True
    n = rep['configs']['OpenEDA-NoCEP']
    c = rep['configs']['OpenEDA-CEP']
    assert n['total_inferences_triggered'] == n['total_inference_opportunities']
    assert c['total_inferences_triggered'] + c['total_inferences_suppressed'] == c['total_inference_opportunities']
