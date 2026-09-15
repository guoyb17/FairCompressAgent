"""Verify finished scientific artifacts, trajectory charges and credential redaction.

This reads saved records only; it never trains a model or makes an API request.
Run after finalist freezing, replication, online acceptance and test evaluation.
"""
import argparse
import ast
import csv
import json
import math
import hashlib
from pathlib import Path
import zipfile

import numpy as np

from faircompressagent.metrics import calculate_metrics
from faircompressagent.experiments.protocol import ExperimentConfig, choose, file_hash, initial_ids, requirements
from faircompressagent.experiments.store import RunStore, load_credentials, read_json


def structured_messages(value):
    """Recover tool/context JSON embedded in SDK text blocks without reading prose as code."""
    if isinstance(value, dict):
        yield value
        for item in value.values():
            yield from structured_messages(item)
    elif isinstance(value, list):
        for item in value:
            yield from structured_messages(item)
    elif isinstance(value, str):
        value = value.lstrip()
        for prefix in ('New task:\n', 'Observation:\n'):
            if value.startswith(prefix):
                value = value[len(prefix):].lstrip()
        if not value.startswith('{'):
            return
        try:
            parsed, _ = json.JSONDecoder().raw_decode(value)
        except json.JSONDecodeError:
            try:
                # smolagents 1.26 uses literal dict representations in Observation blocks.
                # literal_eval accepts data literals only and cannot run functions or code.
                parsed = ast.literal_eval(value)
            except (ValueError, SyntaxError):
                return
        yield from structured_messages(parsed)


def audit(config):
    store = RunStore(config)
    # Loading the exact configured secret permits a boolean-only leak check.
    _, configured_model, _ = load_credentials(config, store)
    checks = {}
    code = Path(__file__).resolve().parents[1] / 'src/faircompressagent/experiments'
    frozen = store.load('controller-frozen.json')
    source_archive = store.root / 'source-snapshot.zip'
    if source_archive.exists():
        assert file_hash(source_archive) == store.load('source-snapshot.json')['sha256']
        with zipfile.ZipFile(source_archive) as archive:
            assert all(hashlib.sha256(archive.read('src/faircompressagent/experiments/' + name)).hexdigest() == digest for name, digest in frozen['implementation_sha256'].items())
        checks['verified_implementation_source'] = 'Exact archived source; current code may contain documented post-run repairs.'
    else:
        assert all(file_hash(code / name) == digest for name, digest in frozen['implementation_sha256'].items())
        checks['verified_implementation_source'] = 'Current source matches frozen controller hashes.'
    checks['frozen_controller_hashes'] = True
    assert not (store.root / 'gpu.lock').exists()
    assert all(r['status'] in {'completed', 'failed', 'interrupted'} for r in store.ledger())
    assert store.used_seconds() <= config.model_budget_seconds
    checks['model_budget_and_no_running_job'] = True
    searches = sorted((store.root / 'search').glob('*/result.json'))
    assert len(searches) == 24
    query_total = 0
    structured_count = 0
    for path in searches:
        state = read_json(path)
        observations = state['observations']
        assert state['status'] in {'completed', 'failed'}
        assert state['bounds'] == requirements(state['profile'])
        assert [r['candidate_id'] for r in observations[:3]] == initial_ids()
        assert len({r['candidate_id'] for r in observations}) == len(observations) <= config.session_candidates
        assert state['selection'] == choose(observations, state['bounds'])
        total = 0.
        for r in observations:
            bank = store.load(f"bank-index/{r['candidate_id']}.json")
            assert r['metrics'] == bank['metrics'] and r['cost'] == bank['cost']
            assert r['model_seconds'] == bank['model_seconds']
            total += r['model_seconds']
            assert math.isclose(total, r['cumulative_model_seconds'], abs_tol=1e-8)
        assert math.isclose(total, state['charged_model_seconds'], abs_tol=1e-8)
        assert total <= config.session_model_seconds
        calls = [read_json(p) for p in sorted((path.parent / 'calls').glob('*.json'))]
        assert len(calls) <= config.session_api_requests
        assert [c['request_number'] for c in calls] == list(range(1, len(calls) + 1))
        for call in calls:
            request = call['request']
            assert request['temperature'] == 0.2 and request['seed'] == state['seed']
            assert request['max_completion_tokens'] == 8192
            assert request['model'] == configured_model
            assert request.get('parallel_tool_calls') is False
            serialized = json.dumps(request, ensure_ascii=False)
            assert str(config.dataset_dir) not in serialized and str(config.checkpoint) not in serialized
            assert 'sample_id' not in serialized and 'checkpoint_sha256' not in serialized
            known = {e['candidate_id'] for e in state['events'] if e['kind'] == 'observation' and e['unix'] <= call['started_unix']}
            for value in structured_messages(request['messages']):
                if 'candidate_id' in value and 'metrics' in value:
                    assert value['candidate_id'] in known, 'Unqueried candidate metrics entered a request.'
                    assert value['metrics'] == store.load(f"bank-index/{value['candidate_id']}.json")['metrics']
                    structured_count += 1
        if state['controller'] == 'oneshot' and state['status'] == 'completed':
            assert [r['candidate_id'] for r in observations[3:]] == read_json(path.parent / 'order.json')['candidate_ids']
        report = (path.parent / 'report.md').read_text(encoding='utf-8')
        assert all(f"{r['metrics']['p_avg']:.10f}" in report and f"{r['metrics']['eopp1']:.10f}" in report for r in observations)
        query_total += len(observations)
    checks['search_sessions'] = len(searches)
    checks['independently_charged_observations'] = query_total
    checks['structured_llm_observations_known_before_request'] = True
    assert structured_count > 0
    checks['structured_llm_observation_instances_checked'] = structured_count
    finalists = store.load('replication/frozen-finalists.json')['finalists']
    assert store.load('test/frozen-evaluation.json')['finalists'] == finalists
    prediction_count = 0
    for candidate_id in finalists:
        for seed in config.replication_seeds:
            result = store.load(f'replication/seed-{seed}/{candidate_id}/result.json')
            assert result['status'] == 'completed'
            assert result['seed'] == seed
            assert file_hash(store.root / result['directory'] / 'model.pt') == result['checkpoint_sha256']
    # Verify saved metric arithmetic on all additional seeds, online models and test.
    paths = list((store.root / 'replication').glob('seed-*/*/validation.json'))
    paths += list((store.root / 'online').glob('*/executions/seed-*/*/validation.json'))
    paths += list((store.root / 'test').glob('*/test.json'))
    manifests = {}
    for split, filename in [('train', 'train_score.csv'), ('validation', 'all_val.csv'), ('test', config.test_manifest)]:
        with (config.dataset_dir / filename).open(encoding='utf-8-sig', newline='') as stream:
            manifest_rows = list(csv.DictReader(stream))
        manifests[split] = [(r['md5hash'], int(r['low']), -1 if int(r['fitzpatrick']) == -1 else int(int(r['fitzpatrick']) >= 4)) for r in manifest_rows]
        assert len({r[0] for r in manifests[split]}) == len(manifests[split])
    train_ids, validation_ids, test_ids = ({r[0] for r in manifests[split]} for split in ('train', 'validation', 'test'))
    assert not (train_ids & validation_ids or train_ids & test_ids or validation_ids & test_ids)
    for path in paths:
        evidence = read_json(path)
        with path.with_name(path.stem + '-predictions.csv').open(encoding='utf-8', newline='') as stream:
            rows = list(csv.DictReader(stream))
        assert [(r['sample_id'], int(r['target']), int(r['group'])) for r in rows] == manifests[evidence['split']]
        metrics = calculate_metrics(np.array([int(r['target']) for r in rows]),
            np.array([int(r['prediction']) for r in rows]), np.array([int(r['group']) for r in rows]), 114)
        assert len(rows) == evidence['samples'] and metrics == evidence['metrics']
        prediction_count += len(rows)
    assert len(list((store.root / 'test').glob('*/test.json'))) == 1 + 3 * len(finalists)
    checks['additional_prediction_rows_recomputed'] = prediction_count
    checks['fixed_split_rows_and_id_disjointness'] = True
    checks['distinct_seed11_finalists'] = len(finalists)
    for profile in ('U', 'F'):
        path = store.root / f'online/agent-{profile}-11'
        state = read_json(path / 'result.json')
        assert state['status'] == 'completed'
        assert 3 <= len(state['observations']) <= config.online_candidates
        assert [r['candidate_id'] for r in state['observations'][:3]] == initial_ids()
        assert state['bounds']['max_p_avg_drop'] == (0.02 if profile == 'U' else 0.03)
        assert state['bounds']['max_eopp1'] == (requirements('U')['max_eopp1'] if profile == 'U' else 0.19)
        for r in state['observations']:
            actual = read_json(path / f"executions/seed-{config.bank_seed}/{r['candidate_id']}/result.json")
            assert actual['status'] == 'completed' and actual['metrics'] == r['metrics']
            assert actual['directory'].startswith(f'online/agent-{profile}-11/executions/')
            jobs = [job for job in store.ledger() if job['label'] == f"online/agent-{profile}-11/executions/{config.bank_seed}/{r['candidate_id']}" and job['status'] == 'completed']
            assert len(jobs) == 1 and math.isclose(jobs[0]['seconds'], actual['model_seconds'], abs_tol=1e-8)
            assert file_hash(store.root / actual['directory'] / 'model.pt') == actual['checkpoint_sha256']
        tools = [read_json(p) for p in (path / 'tools').glob('*.json')]
        assert {'update_requirements', 'write_note', 'read_note', 'export_report'} <= {r['tool'] for r in tools if r['status'] == 'completed'}
        assert (path / 'notes/discussion.md').is_file() and (path / 'report.md').is_file()
    checks['real_online_cases'] = 2
    checked_files = 0
    for path in store.root.rglob('*'):
        if path.is_file() and path.suffix.lower() in {'.json', '.md', '.txt', '.csv', '.xml'}:
            content = path.read_text(encoding='utf-8-sig')
            if any(secret and secret in content for secret in store.secrets):
                raise ValueError('Credential leak detected; secret content intentionally omitted.')
            checked_files += 1
    checks['credential_scan_files'] = checked_files
    checks['credentials_found'] = False
    checks['status'] = 'passed'
    store.save('verification/final-audit.json', checks)
    print(json.dumps(checks, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/experiment.json')
    audit(ExperimentConfig.read(parser.parse_args().config))
