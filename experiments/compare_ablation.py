#!/usr/bin/env python3
"""Offline ablation comparison between OpenEDA and OpenEDA-NoSP with participant-clustered bootstrap."""
import argparse, json, random, statistics
from pathlib import Path
from evaluate_results import summarize_har
from protocol import ACTION_TO_CLASS, CLASS_IDS, parse
from settings import SEED

LABELS = list(CLASS_IDS.values())


def _load_approach(directory, approach):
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


def _context_sizes(calls):
    sizes = [
        len(c['messages'][1]['content'].encode('utf-8'))
        for c in calls
        if c['event'] == 'request'
    ]
    if not sizes:
        return {'count': 0, 'total_bytes': 0, 'mean_bytes': None, 'median_bytes': None, 'min_bytes': None, 'max_bytes': None}
    return {
        'count': len(sizes),
        'total_bytes': sum(sizes),
        'mean_bytes': statistics.mean(sizes),
        'median_bytes': statistics.median(sizes),
        'min_bytes': min(sizes),
        'max_bytes': max(sizes),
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


def compare(openeda_dir, nosp_dir, bootstrap_samples=10000):
    m_oe, refs_oe, rows_oe, calls_oe = _load_approach(openeda_dir, 'openeda')
    m_no, refs_no, rows_no, calls_no = _load_approach(nosp_dir, 'openeda_nosp')

    for field in ['task', 'data_hash', 'episode_ids']:
        if m_oe[field] != m_no[field]:
            raise ValueError(f'Experimental mismatch on {field}: {m_oe[field]} != {m_no[field]}')
    for key in ['provider', 'model', 'temperature', 'output_tokens']:
        if m_oe['model'][key] != m_no['model'][key]:
            raise ValueError(f'Model mismatch on {key}')
    if refs_oe != refs_no:
        raise ValueError('Private references differ between runs')

    ids = m_oe['episode_ids']
    sum_oe = summarize_har(rows_oe, ids, refs_oe, calls_oe, action_mode=True, parser=parse)
    sum_no = summarize_har(rows_no, ids, refs_no, calls_no, action_mode=True, parser=parse)

    def build_entry(summary, rows, calls, model_cfg):
        in_tok = summary['input_tokens']
        out_tok = summary['output_tokens']
        usd = (in_tok * model_cfg['input_price'] + out_tok * model_cfg['output_price']) / 1e6
        return {
            'summary': summary,
            'decision_context_size': _context_sizes(calls),
            'total_tokens': in_tok + out_tok,
            'estimated_usd': usd,
        }

    oe_entry = build_entry(sum_oe, rows_oe, calls_oe, m_oe['model'])
    no_entry = build_entry(sum_no, rows_no, calls_no, m_no['model'])

    pred_oe = {}
    pred_no = {}
    for target, rows in [(pred_oe, rows_oe), (pred_no, rows_no)]:
        for r in rows:
            ti = refs_oe[r['id']]['activity'] - 1
            pi = LABELS.index(ACTION_TO_CLASS[r['decision']['action']]) if r['status'] == 'ok' and r.get('decision') else None
            target[r['id']] = (ti, pi)

    both_ok = oe_only = no_only = both_bad = 0
    for eid in ids:
        ti, poe = pred_oe[eid]
        _, pno = pred_no[eid]
        if poe == ti and pno == ti:
            both_ok += 1
        elif poe == ti:
            oe_only += 1
        elif pno == ti:
            no_only += 1
        else:
            both_bad += 1

    by_part = {}
    for eid in ids:
        by_part.setdefault(refs_oe[eid]['participant'], []).append(eid)
    parts = sorted(by_part)

    rng = random.Random(SEED)
    pt_oe = _cluster_metrics(ids, pred_oe)
    pt_no = _cluster_metrics(ids, pred_no)
    b_oe = []
    b_no = []
    b_diff = []
    for _ in range(bootstrap_samples):
        sp = [parts[rng.randrange(len(parts))] for _ in range(len(parts))]
        se = [eid for p in sp for eid in by_part[p]]
        r_oe = _cluster_metrics(se, pred_oe)
        r_no = _cluster_metrics(se, pred_no)
        b_oe.append(r_oe)
        b_no.append(r_no)
        b_diff.append((r_oe[0] - r_no[0], r_oe[1] - r_no[1]))

    def ci95(arr, idx):
        s = sorted(x[idx] for x in arr)
        return [s[int(0.025 * len(s))], s[int(0.975 * len(s))]]

    def p_two(arr, idx):
        v = [x[idx] for x in arr]
        return min(1.0, 2 * min(sum(x <= 0 for x in v) / len(v), sum(x >= 0 for x in v) / len(v)))

    def pct(new_val, base_val):
        return (new_val - base_val) / base_val if base_val else None

    return {
        'task': m_oe['task'],
        'set': m_oe['set'],
        'episodes': len(ids),
        'participants': len(parts),
        'separate_runs': Path(openeda_dir).resolve() != Path(nosp_dir).resolve(),
        'openeda_dir': str(openeda_dir),
        'openeda_nosp_dir': str(nosp_dir),
        'OpenEDA': oe_entry,
        'OpenEDA-NoSP': no_entry,
        'relative_change_OpenEDA_vs_NoSP': {
            'context_mean_bytes_pct': pct(oe_entry['decision_context_size']['mean_bytes'], no_entry['decision_context_size']['mean_bytes']),
            'input_tokens_pct': pct(sum_oe['input_tokens'], sum_no['input_tokens']),
            'output_tokens_pct': pct(sum_oe['output_tokens'], sum_no['output_tokens']),
            'total_tokens_pct': pct(oe_entry['total_tokens'], no_entry['total_tokens']),
            'estimated_usd_pct': pct(oe_entry['estimated_usd'], no_entry['estimated_usd']),
            'inference_s_pct': pct(sum_oe['inference_s'], sum_no['inference_s']),
        },
        'paired_contingency': {
            'both_correct': both_ok,
            'openeda_only_correct': oe_only,
            'openeda_nosp_only_correct': no_only,
            'both_wrong': both_bad,
        },
        'cluster_bootstrap_95ci': {
            'bootstrap_samples': bootstrap_samples,
            'seed': SEED,
            'OpenEDA': {'accuracy': pt_oe[0], 'accuracy_ci95': ci95(b_oe, 0), 'f1_macro': pt_oe[1], 'f1_macro_ci95': ci95(b_oe, 1)},
            'OpenEDA-NoSP': {'accuracy': pt_no[0], 'accuracy_ci95': ci95(b_no, 0), 'f1_macro': pt_no[1], 'f1_macro_ci95': ci95(b_no, 1)},
            'difference_OpenEDA_minus_NoSP': {
                'delta_accuracy': pt_oe[0] - pt_no[0],
                'delta_accuracy_ci95': ci95(b_diff, 0),
                'delta_accuracy_p': p_two(b_diff, 0),
                'delta_f1_macro': pt_oe[1] - pt_no[1],
                'delta_f1_macro_ci95': ci95(b_diff, 1),
                'delta_f1_macro_p': p_two(b_diff, 1),
            },
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, help='Single run directory containing both openeda and openeda_nosp')
    p.add_argument('--openeda', type=Path, help='Run directory containing OpenEDA')
    p.add_argument('--nosp', type=Path, help='Run directory containing OpenEDA-NoSP')
    p.add_argument('--bootstrap', type=int, default=10000)
    p.add_argument('--out', type=Path)
    args = p.parse_args()
    openeda_dir = args.run or args.openeda
    nosp_dir = args.run or args.nosp
    if not openeda_dir or not nosp_dir:
        p.error('Provide --run or both --openeda and --nosp')
    report = compare(openeda_dir, nosp_dir, bootstrap_samples=args.bootstrap)
    text = json.dumps(report, indent=2)
    if args.out:
        args.out.write_text(text + '\n')
    print(text)


if __name__ == '__main__':
    main()
