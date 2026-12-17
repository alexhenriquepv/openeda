import copy, json
import pytest
from pathlib import Path
from approaches import openeda_nosp
from compare_ablation import compare
from llm import LLM
from openeda.layers import PlanningLayer
from protocol import ACTION_TO_CLASS, CLASS_IDS
from run_experiments import execute, parser
from settings import MODELS, ROOT


def _small():
    return {
        'events': [
            {'t': 0.0, 'sensor': 'I06', 'value': 'PRESENT'},
            {'t': 2.0, 'sensor': 'I06', 'value': 'ABSENT'},
            {'t': 3.0, 'sensor': 'AD1-C', 'value': '0.3'},
        ]
    }


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    import requests

    def forbidden(*a, **kw):
        raise AssertionError('Network forbidden during offline tests')

    monkeypatch.setattr(requests, 'post', forbidden)
    monkeypatch.setattr(requests, 'get', forbidden)


def test_openeda_nosp_rejects_private_metadata(tmp_path):
    model = LLM(MODELS['gemini'], tmp_path, mock=True)
    model.begin('openeda_nosp/private')
    with pytest.raises(ValueError, match='private metadata'):
        openeda_nosp.run(dict(_small(), activity=4), model)
    assert model.calls == 0


def test_openeda_nosp_preserves_layers_and_sends_raw_events_only(tmp_path, monkeypatch):
    model = LLM(MODELS['gemini'], tmp_path, mock=True)
    seen = []
    original = openeda_nosp.NoSPProcessingTask.process

    async def track(self, event):
        seen.append(copy.deepcopy(event.payload))
        return await original(self, event)

    monkeypatch.setattr(openeda_nosp.NoSPProcessingTask, 'process', track)
    assert openeda_nosp.EndPlanning._build_prompt is PlanningLayer._build_prompt

    model.begin('openeda_nosp/test')
    result = openeda_nosp.run(_small(), model)

    assert len(seen) == 4 and seen[-1] == {'end': True}
    for s, orig in zip(seen[:-1], _small()['events']):
        assert s == {'observation': orig}

    assert model.calls == 1
    assert result['derived'] == {}
    assert result['decision']['action'] in ACTION_TO_CLASS
    assert result['actions'][0]['success'] is True

    calls = [json.loads(l) for l in (tmp_path / 'calls.jsonl').read_text().splitlines() if l]
    req = [c for c in calls if c['event'] == 'request'][0]
    user_payload = json.loads(req['messages'][1]['content'])
    assert req['stage'] == 'openeda_nosp_decision'
    assert user_payload['features']['events'] == _small()['events']
    assert 'attributes' not in user_payload['features']
    assert 'key_timeline' not in req['messages'][1]['content']
    assert 'motion_trajectory' not in req['messages'][1]['content']
    assert all(label in req['messages'][1]['content'] for label in CLASS_IDS.values())


def test_compare_ablation_works_with_mock_runs(tmp_path, monkeypatch):
    (tmp_path / 'dataset').symlink_to(ROOT / 'dataset')
    monkeypatch.setattr('run_experiments.ROOT', tmp_path)
    oe_dir = execute(parser().parse_args(['--approach', 'openeda', '--set', 'diagnostic', '--mock']))
    no_dir = execute(parser().parse_args(['--approach', 'openeda_nosp', '--set', 'diagnostic', '--mock']))
    report = compare(oe_dir, no_dir, bootstrap_samples=200)
    assert report['episodes'] == 5
    assert report['separate_runs'] is True
    assert report['OpenEDA-NoSP']['decision_context_size']['count'] == 5
    assert report['OpenEDA']['decision_context_size']['count'] == 5
    assert 'delta_f1_macro_ci95' in report['cluster_bootstrap_95ci']['difference_OpenEDA_minus_NoSP']
