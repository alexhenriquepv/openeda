#!/usr/bin/env python3
"""Offline training on development (20) and evaluation on final (200) for the 3 conventional baselines."""
import argparse, hashlib, importlib.metadata, json, platform, random, sys, time, uuid
from datetime import datetime, timezone
from pathlib import Path
from settings import ROOT, SEED
from protocol import TASK_VERSION, ACTION_TO_CLASS, public_episode, parse
from actions import argument_validation
from llm import append
from run_experiments import fingerprint, data_hash
from baselines import BASELINES


def _select_split(split_name):
    base = ROOT / 'dataset/prepared'
    selection = json.loads((base / 'selection.json').read_text())
    episodes = json.loads((base / 'episodes.json').read_text())
    lookup = {e['id']: e for e in episodes}
    ids = sorted(e for e, s in selection['split'].items() if s == split_name)
    random.Random(SEED).shuffle(ids)
    return [lookup[e] for e in ids]


def _execute_local(decision, directory, scope):
    name = decision['action']
    arguments = decision['arguments']
    check = argument_validation(name, arguments)
    entry = {
        'action': name,
        'arguments': arguments,
        'argument_validation': check,
        'attempted': False,
        'success': False,
        'external_execution': False,
    }
    if not check['valid']:
        entry['status'] = 'invalid_arguments'
    else:
        entry['attempted'] = True
        record = {'scope': scope, 'action': name, 'activity': ACTION_TO_CLASS[name]}
        append(directory / 'activity_registry.jsonl', record)
        entry.update(status='executed', success=True, record=record)
    append(directory / 'actions.jsonl', dict(entry, scope=scope))
    return [entry]


def run(eval_set='final', approaches=None, lopo_dev=False):
    approaches = approaches or list(BASELINES)
    dev_episodes = _select_split('development')
    eval_episodes = dev_episodes if eval_set == 'development' else _select_split('final')
    references = json.loads((ROOT / 'dataset/prepared/references.json').read_text())

    directory = ROOT / 'results' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:8])
    directory.mkdir(parents=True)

    manifest = {
        'task': TASK_VERSION,
        'presentation_seed': SEED,
        'baseline_mode': 'lopo_development' if lopo_dev else f'train_development_eval_{eval_set}',
        'post_hoc_note': 'Conventional baselines implemented post hoc after final LLM evaluation; trained/defined solely on development (20 episodes) and knowledge.py.',
        'privacy': 'Reference labels/IDs are private evaluation metadata, never model inputs.',
        'plan': {
            'episodes': len(eval_episodes),
            'result_rows': len(eval_episodes) * len(approaches),
            'approaches': approaches,
            'logical_calls_no_failures': 0,
            'task': TASK_VERSION,
            'presentation_seed': SEED,
            'real_inference': False,
        },
        'mock': False,
        'set': eval_set,
        'episode_ids': [e['id'] for e in eval_episodes],
        'model': {'provider': 'offline_conventional', 'model': 'no_llm'},
        'code_fingerprint': fingerprint(),
        'data_hash': data_hash(),
        'python': sys.version,
        'platform': platform.platform(),
        'dependencies': sorted(f'{d.metadata["Name"]}=={d.version}' for d in importlib.metadata.distributions()),
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'dataset': json.loads((ROOT / 'dataset/manifest.json').read_text()),
    }
    (directory / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    (directory / 'private_references.json').write_text(
        json.dumps({e['id']: references[e['id']] for e in eval_episodes}, indent=2)
    )

    started_all = time.perf_counter()
    completed = 0
    for approach in approaches:
        cls = BASELINES[approach]
        if not lopo_dev:
            model = cls().fit(dev_episodes)
        for ep in eval_episodes:
            if lopo_dev:
                part = references[ep['id']]['participant']
                train_fold = [d for d in dev_episodes if references[d['id']]['participant'] != part]
                model = cls().fit(train_fold)
            t0 = time.perf_counter()
            decision = parse(json.dumps(model.predict(public_episode(ep))))
            proc_s = time.perf_counter() - t0
            actions = _execute_local(decision, directory, f'{approach}/{ep["id"]}')
            row = {
                'id': ep['id'],
                'original_id': references[ep['id']]['original_id'],
                'reference_activity': references[ep['id']]['activity'],
                'reference_condition': references[ep['id']]['condition'],
                'approach': approach,
                'model': manifest['model'],
                'source_events': ep['events'],
                'status': 'ok',
                'decision': decision,
                'actions': actions,
                'derived': {},
                'processing_s': proc_s,
                'input_tokens': 0,
                'output_tokens': 0,
                'inference_s': 0.0,
                'total_s': proc_s,
                'logical_queries': 0,
                'attempts': 0,
            }
            append(directory / 'episodes.jsonl', row)
            completed += 1

    (directory / 'totals.json').write_text(
        json.dumps(
            {
                'logical_queries': 0,
                'physical_attempts': 0,
                'charged_or_reserved_tokens': 0,
                'estimated_or_reserved_usd': 0.0,
                'wall_s': time.perf_counter() - started_all,
                'completed': completed,
                'failures': 0,
            },
            indent=2,
        )
    )
    print('Results:', directory)
    return directory


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--set', choices=['development', 'final'], default='final')
    p.add_argument('--approach', nargs='+', choices=['all', *BASELINES], default=['all'])
    p.add_argument('--lopo-dev', action='store_true')
    args = p.parse_args()
    approaches = list(BASELINES) if 'all' in args.approach else args.approach
    run(eval_set=args.set, approaches=approaches, lopo_dev=args.lopo_dev)


if __name__ == '__main__':
    main()
