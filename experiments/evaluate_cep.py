#!/usr/bin/env python3
"""Offline CEP simulation and OpenEDA-NoCEP vs OpenEDA-CEP comparison."""
import argparse, json, random, statistics, tempfile, time
from datetime import datetime, timezone
from pathlib import Path
from approaches import openeda_cep, openeda_nocep
from evaluate_results import summarize_har
from protocol import ACTION_TO_CLASS, CLASS_IDS, MOCK_DECISION, SYSTEM, parse, public_episode
from run_experiments import data_hash, fingerprint, select, sources
from settings import MODELS, ROOT, SEED

LABELS = list(CLASS_IDS.values())


def _load(directory, approach):
    directory = Path(directory)
    manifest = json.loads((directory / 'manifest.json').read_text())
    if approach not in manifest['plan']['approaches']:
        raise ValueError(f'{approach} not found in {directory}')
    refs = json.loads((directory / 'private_references.json').read_text())
    rows = [
        json.loads(line)
        for line in (directory / 'episodes.jsonl').read_text().splitlines()
        if line and json.loads(line)['approach'] == approach
    ]
    calls = [
        json.loads(line)
        for line in (directory / 'calls.jsonl').read_text().splitlines()
        if line and json.loads(line)['scope'].startswith(approach + '/')
    ]
    return manifest, refs, rows, calls


def _steps_for_row(row):
    if row.get('intermediate_decisions'):
        return row['intermediate_decisions']
    if row.get('status') == 'ok' and row.get('decision'):
        evs = row['source_events']
        return [{'event_index': len(evs) - 1, 't': evs[-1]['t'], 'reason': 'episode_end', 'complete_state': True, 'decision': row['decision']}]
    return []


def summarize_cep_approach(manifest, refs, rows, calls):
    ids = manifest['episode_ids']
    base = summarize_har(rows, ids, refs, calls, action_mode=True, parser=parse)
    cfg = manifest['model']
    in_tok = base['input_tokens']
    out_tok = base['output_tokens']
    tot_tok = in_tok + out_tok
    usd = (in_tok * cfg['input_price'] + out_tok * cfg['output_price']) / 1e6

    total_events = sum(len(r['source_events']) for r in rows)
    queries = base['logical_queries']
    suppression_rate = 1.0 - (queries / total_events) if total_events else None

    # First-query accuracy
    first_correct = 0
    first_valid = 0
    early_correct = []
    end_only_correct = []
    incorrect_at_end = []
    all_final_correct = []

    multi_step_episodes = 0
    first_eq_final = 0
    adjacent_total = 0
    adjacent_same = 0
    episodes_with_flips = 0
    reasons = {}

    for r in rows:
        eid = r['id']
        evs = r['source_events']
        n_ev = len(evs)
        t0 = evs[0]['t']
        span = evs[-1]['t'] - t0
        true_cls = CLASS_IDS[refs[eid]['activity']]
        steps = _steps_for_row(r)
        for st in steps:
            reasons[st.get('reason') or 'unknown'] = reasons.get(st.get('reason') or 'unknown', 0) + 1

        if steps and steps[0].get('decision'):
            first_valid += 1
            if ACTION_TO_CLASS.get(steps[0]['decision']['action']) == true_cls:
                first_correct += 1

        if len(steps) >= 2:
            multi_step_episodes += 1
            valid_actions = [s['decision']['action'] for s in steps if s.get('decision')]
            if len(valid_actions) >= 2 and valid_actions[0] == valid_actions[-1]:
                first_eq_final += 1
            flips = sum(1 for a, b in zip(valid_actions, valid_actions[1:]) if a != b)
            if flips > 0:
                episodes_with_flips += 1
            if len(valid_actions) >= 2:
                adjacent_total += len(valid_actions) - 1
                adjacent_same += (len(valid_actions) - 1) - flips

        if r.get('status') != 'ok' or not r.get('decision') or ACTION_TO_CLASS.get(r['decision']['action']) != true_cls:
            incorrect_at_end.append(eid)
            continue

        # Final decision is correct; find earliest stable correct step.
        stable_idx = len(steps) - 1
        while (
            stable_idx > 0
            and steps[stable_idx - 1].get('decision')
            and ACTION_TO_CLASS.get(steps[stable_idx - 1]['decision']['action']) == true_cls
        ):
            stable_idx -= 1
        st = steps[stable_idx]
        ev_idx = st['event_index']
        t_rel = st['t'] - t0
        lead_s = span - t_rel
        lead_ev = (n_ev - 1) - ev_idx
        rec = {
            'id': eid,
            't_stable_s': t_rel,
            'span_s': span,
            'time_fraction': (t_rel / span) if span > 0 else 1.0,
            'event_fraction': (ev_idx + 1) / n_ev,
            'anticipation_s': lead_s,
            'anticipation_events': lead_ev,
        }
        all_final_correct.append(rec)
        if ev_idx < n_ev - 1:
            early_correct.append(rec)
        else:
            end_only_correct.append(rec)

    def agg_timing(records):
        if not records:
            return None
        return {
            'count': len(records),
            'mean_time_fraction': statistics.mean(x['time_fraction'] for x in records),
            'median_time_fraction': statistics.median(x['time_fraction'] for x in records),
            'mean_event_fraction': statistics.mean(x['event_fraction'] for x in records),
            'median_event_fraction': statistics.median(x['event_fraction'] for x in records),
            'mean_anticipation_s': statistics.mean(x['anticipation_s'] for x in records),
            'median_anticipation_s': statistics.median(x['anticipation_s'] for x in records),
            'mean_anticipation_events': statistics.mean(x['anticipation_events'] for x in records),
        }

    n_eps = len(ids)
    without_early = len(end_only_correct) + len(incorrect_at_end)
    opportunities_obs_only = total_events
    opportunities_with_end = total_events + n_eps

    stream_summary = None
    if rows and all('stream_stats' in r for r in rows):
        ss = [r['stream_stats'] for r in rows]
        all_steps = [st for r in rows for st in _steps_for_row(r)]
        win_evs = [st['window_events'] for st in all_steps if 'window_events' in st]
        win_sens = [st['window_sensory_events'] for st in all_steps if 'window_sensory_events' in st]
        ctx_chars = [st['context_chars'] for st in all_steps if 'context_chars' in st]
        ctx_bytes = [st['context_bytes'] for st in all_steps if 'context_bytes' in st]

        def _dist(vals):
            if not vals:
                return None
            return {
                'count': len(vals),
                'sum': sum(vals),
                'min': min(vals),
                'max': max(vals),
                'mean': statistics.mean(vals),
                'median': statistics.median(vals),
            }

        s_opp = sum(x['sensory_inference_opportunities'] for x in ss)
        e_opp = sum(x['end_marker_inference_opportunities'] for x in ss)
        t_opp = sum(x['total_inference_opportunities'] for x in ss)
        s_trig = sum(x['sensory_inferences_triggered'] for x in ss)
        e_trig = sum(x['end_marker_inferences_triggered'] for x in ss)
        t_trig = sum(x['total_inferences_triggered'] for x in ss)
        s_sup = sum(x['sensory_inferences_suppressed'] for x in ss)
        e_sup = sum(x['end_marker_inferences_suppressed'] for x in ss)
        t_sup = sum(x['total_inferences_suppressed'] for x in ss)
        stream_summary = {
            'sensory_events_received': sum(x['sensory_events_received'] for x in ss),
            'end_markers_received': sum(x['end_markers_received'] for x in ss),
            'total_events_received': sum(x['total_events_received'] for x in ss),
            'sensory_events_processed': sum(x['sensory_events_processed'] for x in ss),
            'end_markers_processed': sum(x['end_markers_processed'] for x in ss),
            'total_events_processed': sum(x['total_events_processed'] for x in ss),
            'sensory_inference_opportunities': s_opp,
            'end_marker_inference_opportunities': e_opp,
            'total_inference_opportunities': t_opp,
            'sensory_inferences_triggered': s_trig,
            'end_marker_inferences_triggered': e_trig,
            'total_inferences_triggered': t_trig,
            'sensory_inferences_suppressed': s_sup,
            'end_marker_inferences_suppressed': e_sup,
            'total_inferences_suppressed': t_sup,
            'sensory_suppression_rate': s_sup / s_opp if s_opp else None,
            'end_marker_suppression_rate': e_sup / e_opp if e_opp else None,
            'total_suppression_rate': t_sup / t_opp if t_opp else None,
            'invalid_responses': sum(x['invalid_responses'] for x in ss),
            'window_events': _dist(win_evs),
            'window_sensory_events': _dist(win_sens),
            'decision_context_chars': _dist(ctx_chars),
            'decision_context_bytes': _dist(ctx_bytes),
        }

    return {
        'episodes': n_eps,
        'total_source_events': total_events,
        'stream_accounting': stream_summary,
        'inference_opportunities_without_cep': {
            'observation_events': opportunities_obs_only,
            'including_episode_end': opportunities_with_end,
            'cep_query_reduction_vs_observations': 1.0 - (queries / opportunities_obs_only) if opportunities_obs_only else None,
            'cep_query_reduction_vs_all_events': 1.0 - (queries / opportunities_with_end) if opportunities_with_end else None,
        },
        'logical_queries': queries,
        'mean_queries_per_episode': queries / n_eps if n_eps else None,
        'event_suppression_rate': suppression_rate,
        'trigger_reasons': dict(sorted(reasons.items())),
        'input_tokens': in_tok,
        'output_tokens': out_tok,
        'total_tokens': tot_tok,
        'estimated_usd': usd,
        'processing_s': base['processing_s'],
        'inference_s': base['inference_s'],
        'final_accuracy': base['correct_over_all_expected'],
        'final_f1_macro': base['f1_macro'],
        'first_query_accuracy': first_correct / n_eps if n_eps else None,
        'first_query_valid_count': first_valid,
        'recognition_breakdown': {
            'early_stable_correct_count': len(early_correct),
            'early_stable_correct_rate': len(early_correct) / n_eps if n_eps else None,
            'end_only_correct_count': len(end_only_correct),
            'end_only_correct_rate': len(end_only_correct) / n_eps if n_eps else None,
            'incorrect_at_end_count': len(incorrect_at_end),
            'incorrect_at_end_rate': len(incorrect_at_end) / n_eps if n_eps else None,
            'without_early_correct_count': without_early,
            'without_early_correct_rate': without_early / n_eps if n_eps else None,
        },
        'timing_early_stable_correct_only': agg_timing(early_correct),
        'timing_all_final_correct': agg_timing(all_final_correct),
        'decision_stability': {
            'multi_step_episodes': multi_step_episodes,
            'first_equals_final_rate': first_eq_final / multi_step_episodes if multi_step_episodes else None,
            'adjacent_step_agreement_rate': adjacent_same / adjacent_total if adjacent_total else None,
            'episodes_with_action_changes': episodes_with_flips,
        },
    }


def _cluster_metrics(eids, pred_map):
    cm = [[0] * 5 for _ in range(5)]
    rt = [0] * 5
    correct = 0
    for eid in eids:
        ti, pi = pred_map[eid]
        rt[ti] += 1
        if pi is not None:
            cm[ti][pi] += 1
            if pi == ti:
                correct += 1
    cs = [sum(cm[i][j] for i in range(5)) for j in range(5)]
    f1s = [2 * cm[i][i] / (cs[i] + rt[i]) if (cs[i] + rt[i]) else 0.0 for i in range(5)]
    return correct / len(eids), sum(f1s) / 5


def _paired_bootstrap(ids, refs, rows_a, rows_b, bootstrap_samples):
    pred_a = {
        r['id']: (refs[r['id']]['activity'] - 1, LABELS.index(ACTION_TO_CLASS[r['decision']['action']]) if r['status'] == 'ok' and r.get('decision') else None)
        for r in rows_a
    }
    pred_b = {
        r['id']: (refs[r['id']]['activity'] - 1, LABELS.index(ACTION_TO_CLASS[r['decision']['action']]) if r['status'] == 'ok' and r.get('decision') else None)
        for r in rows_b
    }
    by_part = {}
    for eid in ids:
        by_part.setdefault(refs[eid]['participant'], []).append(eid)
    parts = sorted(by_part)
    rng = random.Random(SEED)
    pt_a = _cluster_metrics(ids, pred_a)
    pt_b = _cluster_metrics(ids, pred_b)
    b_diff = []
    for _ in range(bootstrap_samples):
        sp = [parts[rng.randrange(len(parts))] for _ in range(len(parts))]
        se = [eid for p in sp for eid in by_part[p]]
        ra = _cluster_metrics(se, pred_a)
        rb = _cluster_metrics(se, pred_b)
        b_diff.append((ra[0] - rb[0], ra[1] - rb[1]))

    def ci95(idx):
        s = sorted(x[idx] for x in b_diff)
        return [s[int(0.025 * len(s))], s[int(0.975 * len(s))]]

    def p_two(idx):
        v = [x[idx] for x in b_diff]
        return min(1.0, 2 * min(sum(x <= 0 for x in v) / len(v), sum(x >= 0 for x in v) / len(v)))

    return {
        'participants': len(parts),
        'bootstrap_samples': bootstrap_samples,
        'delta_accuracy': pt_a[0] - pt_b[0],
        'delta_accuracy_ci95': ci95(0),
        'delta_accuracy_p': p_two(0),
        'delta_f1_macro': pt_a[1] - pt_b[1],
        'delta_f1_macro_ci95': ci95(1),
        'delta_f1_macro_p': p_two(1),
    }


def compare_cep(cep_dir, nocep_dir=None, openeda_dir=None, periodic_dir=None, bootstrap_samples=10000):
    mc, rc, rowsc, callsc = _load(cep_dir, 'openeda_cep')
    summary_c = summarize_cep_approach(mc, rc, rowsc, callsc)

    def _pct(new_val, base_val):
        return (new_val - base_val) / base_val if base_val else None

    result = {
        'task': mc['task'],
        'episodes': len(mc['episode_ids']),
        'OpenEDA-CEP': summary_c,
    }

    if nocep_dir is not None:
        mn, rn, rowsn, callsn = _load(nocep_dir, 'openeda_nocep')
        for field in ['task', 'data_hash', 'episode_ids']:
            if mn[field] != mc[field]:
                raise ValueError(f'Mismatch on {field}')
        if rn != rc:
            raise ValueError('Private references differ')
        summary_n = summarize_cep_approach(mn, rn, rowsn, callsn)
        result['OpenEDA-NoCEP'] = summary_n
        rel = {
            'logical_queries_pct': _pct(summary_c['logical_queries'], summary_n['logical_queries']),
            'input_tokens_pct': _pct(summary_c['input_tokens'], summary_n['input_tokens']),
            'output_tokens_pct': _pct(summary_c['output_tokens'], summary_n['output_tokens']),
            'total_tokens_pct': _pct(summary_c['total_tokens'], summary_n['total_tokens']),
            'estimated_usd_pct': _pct(summary_c['estimated_usd'], summary_n['estimated_usd']),
            'inference_s_pct': _pct(summary_c['inference_s'], summary_n['inference_s']),
            'processing_s_pct': _pct(summary_c['processing_s'], summary_n['processing_s']),
        }
        if summary_c.get('stream_accounting') and summary_n.get('stream_accounting'):
            sc = summary_c['stream_accounting']
            sn = summary_n['stream_accounting']
            rel['sensory_inferences_pct'] = _pct(sc['sensory_inferences_triggered'], sn['sensory_inferences_triggered'])
            rel['end_marker_inferences_pct'] = _pct(sc['end_marker_inferences_triggered'], sn['end_marker_inferences_triggered'])
            rel['total_inferences_pct'] = _pct(sc['total_inferences_triggered'], sn['total_inferences_triggered'])
        result['relative_change_CEP_vs_NoCEP'] = rel
        result['paired_bootstrap_CEP_minus_NoCEP'] = _paired_bootstrap(
            mc['episode_ids'], rc, rowsc, rowsn, bootstrap_samples
        )

    if openeda_dir is not None:
        mo, ro, rowso, callso = _load(openeda_dir, 'openeda')
        for field in ['task', 'data_hash', 'episode_ids']:
            if mo[field] != mc[field]:
                raise ValueError(f'Mismatch on {field}')
        if ro != rc:
            raise ValueError('Private references differ')
        summary_o = summarize_cep_approach(mo, ro, rowso, callso)
        result['OpenEDA'] = summary_o
        result['overhead_CEP_vs_OpenEDA'] = {
            'logical_queries_pct': _pct(summary_c['logical_queries'], summary_o['logical_queries']),
            'input_tokens_pct': _pct(summary_c['input_tokens'], summary_o['input_tokens']),
            'output_tokens_pct': _pct(summary_c['output_tokens'], summary_o['output_tokens']),
            'total_tokens_pct': _pct(summary_c['total_tokens'], summary_o['total_tokens']),
            'estimated_usd_pct': _pct(summary_c['estimated_usd'], summary_o['estimated_usd']),
            'inference_s_pct': _pct(summary_c['inference_s'], summary_o['inference_s']),
        }
        result['paired_bootstrap_CEP_minus_OpenEDA'] = _paired_bootstrap(
            mc['episode_ids'], rc, rowsc, rowso, bootstrap_samples
        )

    if periodic_dir is not None:
        mp, rp, rowsp, callsp = _load(periodic_dir, 'openeda_periodic')
        for field in ['task', 'data_hash', 'episode_ids']:
            if mp[field] != mc[field]:
                raise ValueError(f'Mismatch on {field}')
        if rp != rc:
            raise ValueError('Private references differ')
        summary_p = summarize_cep_approach(mp, rp, rowsp, callsp)
        result['OpenEDA-Periodic'] = summary_p
        result['relative_change_CEP_vs_Periodic'] = {
            'logical_queries_pct': _pct(summary_c['logical_queries'], summary_p['logical_queries']),
            'input_tokens_pct': _pct(summary_c['input_tokens'], summary_p['input_tokens']),
            'total_tokens_pct': _pct(summary_c['total_tokens'], summary_p['total_tokens']),
            'estimated_usd_pct': _pct(summary_c['estimated_usd'], summary_p['estimated_usd']),
            'inference_s_pct': _pct(summary_c['inference_s'], summary_p['inference_s']),
        }
        result['paired_bootstrap_CEP_minus_Periodic'] = _paired_bootstrap(
            mc['episode_ids'], rc, rowsc, rowsp, bootstrap_samples
        )

    return result


class _SimulatedPlanningLLM:
    """Offline counting client invoking OpenEDA PlanningLayer without provider calls or fake metrics."""

    def __init__(self, directory):
        self.directory = Path(directory)
        self.scope = ''
        self.responses = []
        self.calls = 0
        self.system_bytes = len(SYSTEM.encode('utf-8'))

    def begin(self, scope):
        self.scope = scope
        self.responses = []

    def generate(self, messages, stage='step', cap=None):
        self.calls += 1
        self.responses.append({'usage': {}, 'elapsed_s': 0.0, 'simulated': True})
        return MOCK_DECISION


def _dist_stats(vals):
    if not vals:
        return None
    return {
        'count': len(vals),
        'sum': sum(vals),
        'min': min(vals),
        'max': max(vals),
        'mean': statistics.mean(vals),
        'median': statistics.median(vals),
    }


def simulate_cep_offline(which_set='development', out_path=None):
    """Run real OpenEDAEngine with OpenEDA-NoCEP and OpenEDA-CEP offline using SimulatedPlanningLLM."""
    episodes = select(which_set, limit=None)
    cfg = MODELS['gemini']
    report = {
        'mode': 'offline_simulation',
        'real_inferences': 0,
        'set': which_set,
        'episodes': len(episodes),
        'task': 'har-actions-direct-v3',
        'note': 'Classification metrics, billed tokens, and LLM latency are intentionally omitted in offline simulation.',
        'code_fingerprint': fingerprint(),
        'source_hashes': sources(),
        'data_hash': data_hash(),
        'rule_limits': openeda_cep.CEP_RULE_LIMITS,
        'timestamp_utc': datetime.now(timezone.utc).isoformat(),
        'configs': {},
    }

    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = Path(tmp)
        runners = [('OpenEDA-NoCEP', openeda_nocep), ('OpenEDA-CEP', openeda_cep)]
        per_ep_derived = {}
        for label, mod in runners:
            sub_dir = tmp_root / label
            sub_dir.mkdir()
            sim = _SimulatedPlanningLLM(sub_dir)
            results = []
            wall_started = time.perf_counter()
            for ep in episodes:
                sim.begin(f'{label}/{ep["id"]}')
                res = mod.run(public_episode(ep), sim)
                assert len(res['actions']) == 1 and res['actions'][0]['success'], f'Unexpected action audit in {ep["id"]}'
                results.append(res)
                per_ep_derived.setdefault(ep['id'], {})[label] = res['derived']
            wall_s = time.perf_counter() - wall_started

            reg_lines = (sub_dir / 'activity_registry.jsonl').read_text().splitlines()
            assert len(reg_lines) == len(episodes), 'Must produce exactly one local registration per episode'

            ss = [r['stream_stats'] for r in results]
            steps = [st for r in results for st in r['intermediate_decisions']]
            reasons = {}
            for st in steps:
                reasons[st['reason']] = reasons.get(st['reason'], 0) + 1

            s_rec = sum(x['sensory_events_received'] for x in ss)
            e_rec = sum(x['end_markers_received'] for x in ss)
            s_proc = sum(x['sensory_events_processed'] for x in ss)
            e_proc = sum(x['end_markers_processed'] for x in ss)
            s_opp = sum(x['sensory_inference_opportunities'] for x in ss)
            e_opp = sum(x['end_marker_inference_opportunities'] for x in ss)
            t_opp = sum(x['total_inference_opportunities'] for x in ss)
            s_trig = sum(x['sensory_inferences_triggered'] for x in ss)
            e_trig = sum(x['end_marker_inferences_triggered'] for x in ss)
            t_trig = sum(x['total_inferences_triggered'] for x in ss)
            s_sup = sum(x['sensory_inferences_suppressed'] for x in ss)
            e_sup = sum(x['end_marker_inferences_suppressed'] for x in ss)
            t_sup = sum(x['total_inferences_suppressed'] for x in ss)

            assert sim.calls == t_trig
            assert s_rec == s_proc == s_opp
            assert e_rec == e_proc == e_opp == len(episodes)
            assert s_trig + s_sup == s_opp
            assert e_trig + e_sup == e_opp

            report['configs'][label] = {
                'sensory_events_received': s_rec,
                'end_markers_received': e_rec,
                'total_events_received': s_rec + e_rec,
                'sensory_events_processed': s_proc,
                'end_markers_processed': e_proc,
                'total_events_processed': s_proc + e_proc,
                'sensory_inference_opportunities': s_opp,
                'end_marker_inference_opportunities': e_opp,
                'total_inference_opportunities': t_opp,
                'sensory_inferences_triggered': s_trig,
                'end_marker_inferences_triggered': e_trig,
                'total_inferences_triggered': t_trig,
                'sensory_inferences_suppressed': s_sup,
                'end_marker_inferences_suppressed': e_sup,
                'total_inferences_suppressed': t_sup,
                'sensory_suppression_rate': s_sup / s_opp if s_opp else None,
                'end_marker_suppression_rate': e_sup / e_opp if e_opp else None,
                'total_suppression_rate': t_sup / t_opp if t_opp else None,
                'window_events': _dist_stats([st['window_events'] for st in steps]),
                'window_sensory_events': _dist_stats([st['window_sensory_events'] for st in steps]),
                'trigger_reasons': dict(sorted(reasons.items())),
                'decision_context_chars': _dist_stats([st['context_chars'] for st in steps]),
                'decision_context_bytes': _dist_stats([st['context_bytes'] for st in steps]),
                'local_processing_s': sum(r['processing_s'] for r in results),
                'local_engine_wall_s': wall_s,
                'single_end_registrations': len(reg_lines),
            }

    # Verify identical ADLState final snapshots on every episode between NoCEP and CEP.
    state_mismatches = sum(
        1 for vals in per_ep_derived.values() if vals['OpenEDA-NoCEP'] != vals['OpenEDA-CEP']
    )
    assert state_mismatches == 0, f'ADLState mismatch across {state_mismatches} episodes'
    report['state_equivalence_verified'] = True

    n = report['configs']['OpenEDA-NoCEP']
    c = report['configs']['OpenEDA-CEP']
    report['reduction_CEP_vs_NoCEP'] = {
        'sensory_inferences_delta': c['sensory_inferences_triggered'] - n['sensory_inferences_triggered'],
        'sensory_inferences_pct': (c['sensory_inferences_triggered'] - n['sensory_inferences_triggered']) / n['sensory_inferences_triggered'],
        'end_marker_inferences_delta': c['end_marker_inferences_triggered'] - n['end_marker_inferences_triggered'],
        'end_marker_inferences_pct': (c['end_marker_inferences_triggered'] - n['end_marker_inferences_triggered']) / n['end_marker_inferences_triggered'],
        'total_inferences_delta': c['total_inferences_triggered'] - n['total_inferences_triggered'],
        'total_inferences_pct': (c['total_inferences_triggered'] - n['total_inferences_triggered']) / n['total_inferences_triggered'],
        'total_context_bytes_delta': c['decision_context_bytes']['sum'] - n['decision_context_bytes']['sum'],
        'total_context_bytes_pct': (c['decision_context_bytes']['sum'] - n['decision_context_bytes']['sum']) / n['decision_context_bytes']['sum'],
    }

    # Pre-run token/cost estimate calibrated from historical pilot results/historical/cep_periodic_pilot_gemini
    # (original run 20261217T145159Z-320fe81b: 47 queries, mean 8551.04 prompt chars -> 2193.57 input tokens = 3.8982 chars/tok; 55.53 output tokens/query).
    sys_chars = len(SYSTEM)
    est = {}
    for label, d in report['configs'].items():
        q = d['total_inferences_triggered']
        mean_prompt_chars = sys_chars + d['decision_context_chars']['mean']
        est_in_tok = round(q * (mean_prompt_chars / 3.8982))
        est_out_tok = round(q * 55.53)
        est_usd = (est_in_tok * cfg['input_price'] + est_out_tok * cfg['output_price']) / 1e6
        est[label] = {
            'queries': q,
            'mean_prompt_chars': round(mean_prompt_chars, 1),
            'estimated_input_tokens': est_in_tok,
            'estimated_output_tokens': est_out_tok,
            'estimated_total_tokens': est_in_tok + est_out_tok,
            'estimated_usd_gemini_25_flash_lite': est_usd,
        }
    report['real_inference_estimate_gemini'] = est

    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + '\n')
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, help='Single run containing openeda_cep and openeda_nocep (or openeda_periodic)')
    p.add_argument('--nocep', type=Path)
    p.add_argument('--periodic', type=Path)
    p.add_argument('--cep', type=Path)
    p.add_argument('--openeda', type=Path)
    p.add_argument('--bootstrap', type=int, default=10000)
    p.add_argument('--simulate', action='store_true', help='Run offline PlanningLayer invocation count simulation')
    p.add_argument('--set', dest='which_set', choices=['pilot', 'diagnostic', 'development', 'final'], default='development')
    p.add_argument('--out', type=Path)
    args = p.parse_args()
    if args.simulate:
        report = simulate_cep_offline(args.which_set, out_path=args.out)
        print(json.dumps(report, indent=2))
        return
    c_dir = args.run or args.cep
    if not c_dir:
        p.error('Provide --simulate or --run / --cep')
    n_dir = args.nocep
    p_dir = args.periodic
    if args.run and not n_dir and not p_dir:
        apps = json.loads((args.run / 'manifest.json').read_text())['plan']['approaches']
        if 'openeda_nocep' in apps:
            n_dir = args.run
        if 'openeda_periodic' in apps:
            p_dir = args.run
    report = compare_cep(
        c_dir,
        nocep_dir=n_dir,
        openeda_dir=args.openeda,
        periodic_dir=p_dir,
        bootstrap_samples=args.bootstrap,
    )
    text = json.dumps(report, indent=2)
    if args.out:
        args.out.write_text(text + '\n')
    print(text)


if __name__ == '__main__':
    main()
