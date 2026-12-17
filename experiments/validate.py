#!/usr/bin/env python3
"""Local regression and all-four full-pilot validation, no providers."""
import json, shutil, subprocess, sys
from datetime import datetime, timezone
from settings import ROOT
from run_experiments import execute, parser, fingerprint, sources, data_hash
from evaluate_results import evaluate
from protocol import CLASS_IDS, TASK_VERSION, ACTION_TO_CLASS


def main():
    (ROOT / 'results').mkdir(exist_ok=True)
    subprocess.run([sys.executable, '-m', 'pytest', '-q', 'tests'], cwd=ROOT, check=True)
    directory = execute(parser().parse_args(['--approach', 'all', '--mock']))
    try:
        rows = [json.loads(l) for l in (directory / 'episodes.jsonl').read_text().splitlines()]
        assert len(rows) == 80 and all(r['status'] == 'ok' for r in rows)
        manifest = json.loads((directory / 'manifest.json').read_text())
        assert manifest['task'] == TASK_VERSION and len(manifest['episode_ids']) == 20
        for approach in manifest['plan']['approaches']:
            assert [r['id'] for r in rows if r['approach'] == approach] == manifest['episode_ids']
        calls = [json.loads(l) for l in (directory / 'calls.jsonl').read_text().splitlines()]
        private = json.loads((directory / 'private_references.json').read_text())
        forbidden = ['adl_error', 'adl_noerror', 'START_INSTRUCT', 'STOP_INSTRUCT', 'E01', '2008-'] + list(private)
        forbidden += [r['original_id'] for r in private.values()]
        for call in calls:
            if call['event'] != 'request':
                continue
            text = json.dumps(call['messages'], ensure_ascii=False)
            assert not any(value in text for value in forbidden)
            assert all(label in text for label in CLASS_IDS.values())
        assert all(r['decision']['action'] in ACTION_TO_CLASS and len(r['actions']) == 1 and r['actions'][0]['success'] for r in rows)
        registry = [json.loads(l) for l in (directory / 'activity_registry.jsonl').read_text().splitlines()]
        assert len(registry) == 80

        totals = json.loads((directory / 'totals.json').read_text())
        assert totals['logical_queries'] == totals['physical_attempts'] == 120
        result = evaluate(directory)
        assert result['mock']
    finally:
        shutil.rmtree(directory, ignore_errors=True)
    marker = {
        'task': TASK_VERSION,
        'passed': True,
        'fingerprint': fingerprint(),
        'source_hashes': sources(),
        'data_hash': data_hash(),
        'mock_run': 'ephemeral_mock_pilot_verified_and_cleaned',
        'rows': 80,
        'queries': 120,
        'real_inferences': 0,
        'timestamp_utc': datetime.now(timezone.utc).isoformat(),
    }
    (ROOT / 'results/validation.json').write_text(json.dumps(marker, indent=2) + '\n')
    print('Validation passed. No real inference performed.')


if __name__ == '__main__':
    main()
