"""Verify archived experiment evidence, mount the original assets, or run frozen M3."""

import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results'
LABELS = ('angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise')


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


def csv_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(a, b, context):
    require(math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-12), f'{context}: {a} != {b}')


def verify_manifest():
    for line in (ROOT / 'BUNDLE_SHA256SUMS').read_text(encoding='utf-8').splitlines():
        expected, rel = line.split('  ', 1)
        path = ROOT / rel
        require(path.is_file() and sha256(path) == expected, f'Bundle file changed or missing: {rel}')


def cohort(rows, count):
    require(len(rows) == len({r['file'] for r in rows}) == count, f'Expected {count} distinct samples')


def classification(rows, method, dataset):
    selected = [(r, r['methods'][method]) for r in rows if r['methods'][method]['status'] == 'ok']
    n = len(rows)
    summary = {'successful': len(selected)}
    for k in ('vit', 'raf') if dataset != 'fer' else ('vit',):
        summary[k + '_ecr'] = sum(r['original'][k] == p[k] for r, p in selected) / n
    if dataset == 'pins':
        summary['identity_hits'] = sum(r['truth'] == p['identity'] for r, p in selected)
        summary['identity_accuracy'] = summary['identity_hits'] / n
    if dataset == 'fer':
        truth = Counter(LABELS.index(r['truth']) for r in rows)
        predictions = Counter(p['vit'] for r, p in selected)
        correct = Counter(p['vit'] for r, p in selected if LABELS[p['vit']] == r['truth'])
        summary.update(accuracy=sum(correct.values()) / n,
                       macro_f1=sum(2 * correct[i] / (truth[i] + predictions[i])
                                    if truth[i] + predictions[i] else 0 for i in range(7)) / 7)
    return summary


def verify_main():
    root = RESULTS / 'adaptive_m3'
    lookup = {}
    for name, method, count in (('pins', '0.05', 120), ('hq', '0.05', 300), ('fer', '0.25', 350)):
        rows = jsonl(root / f'final_{name}' / 'per_image.jsonl')
        cohort(rows, count)
        lookup[name] = [classification(rows, m, name) for m in ('balanced', method)]
        for row in rows:
            picked = row['methods'][method]
            if picked['status'] == 'ok':
                require(picked['arcface_cosine'] <= float(method), f'ArcFace cap exceeded for {row["file"]}')
    keys = [('pins', 'identity_accuracy'), ('pins', 'vit_ecr'), ('hq', 'vit_ecr'),
            ('hq', 'raf_ecr'), ('fer', 'vit_ecr'), ('fer', 'accuracy'), ('fer', 'macro_f1')]
    report = csv_rows(root / 'challenge_results.csv')
    require(len(report) == len(keys), 'Expected seven primary metrics')
    passed = 0
    for row, (dataset, field) in zip(report, keys):
        base, updated = lookup[dataset]
        close(row['rerun_balanced'], base[field], row['metric'])
        close(row['adaptive'], updated[field], row['metric'])
        require(updated['successful'] == int(row['successful']), f'Coverage differs for {dataset}')
        value, target = updated[field], float(row['target'])
        reached = value <= target if row['operator'] == '<=' else value >= target
        require(reached == (row['reached'] == 'True'), f'Incorrect challenge outcome for {row["metric"]}')
        passed += reached
    print(f'M3 final: 770 samples, seven metrics matched, {passed} challenge reached')


def verify_scoring_and_m4():
    m3 = RESULTS / 'adaptive_m3'
    m4 = RESULTS / 'adaptive_m4'
    result = load(m4 / 'paired_fer_development.json')
    for root, name in ((m3, 'm3'), (m4, 'm4')):
        rows = jsonl(root / 'dev_fer' / 'per_image.jsonl')
        cohort(rows, 70)
        for key, value in classification(rows, '0.25', 'fer').items():
            close(value, result[name][key], f'M4 comparison {name} {key}')
    root = RESULTS / 'fer_scoring'
    for split, count in (('dev', 70), ('validation', 140)):
        rows = jsonl(root / f'{split}_per_image.jsonl')
        cohort(rows, count)
        summary = load(root / f'{split}_metrics.json')['methods']
        for method, expected in summary.items():
            for key, value in classification(rows, method, 'fer').items():
                close(value, expected[key], f'Scoring {split} {method} {key}')
    print('M4 and scorer comparison: all saved expression metrics matched')


def verify_oracle():
    root = RESULTS / 'fer_oracle_joint'
    report = load(root / 'summary.json')
    samples = csv_rows(root / 'per_sample.csv')
    candidates = csv_rows(root / 'per_candidate.csv')
    protocol = load(root / 'protocol.json')
    cohort(samples, 140)
    require(len(candidates) == 1242, 'Unexpected Oracle candidate count')
    require(sha256(RESULTS / 'adaptive_m3/frozen_config.json') == protocol['config_sha256'],
            'Oracle used a different M3 configuration')
    require([(r['file'], r['truth'], int(r['seed'])) for r in samples] ==
            [(r['file'], r['truth'], r['seed']) for r in protocol['inputs']], 'Oracle sample manifest differs')
    feasible = defaultdict(list)
    for candidate in candidates:
        admitted = float(candidate['arcface_cosine']) <= protocol['threshold']
        require(admitted == (candidate['status'] == 'feasible'), 'Oracle candidate violates its threshold')
        if admitted:
            feasible[candidate['file']].append(candidate)
    for method in report['comparison']:
        name = method['method']
        hits = ecr = 0
        choices = []
        for row in samples:
            pool = feasible[row['file']]
            require(len(pool) == int(row['feasible']), 'Incorrect feasible count')
            if name == 'oracle':
                hits += any(c['vit_label'] == row['truth'] for c in pool)
                ecr += any(c['vit_label'] == row['original_vit'] for c in pool)
            elif pool:
                def key(c):
                    return (float(c[name + '_score']), float(c['arcface_cosine']),
                            float(c['eyes']) + float(c['mouth']), int(c['candidate_id']))
                choice = min(pool, key=key)
                require(choice['candidate_id'] == row[name + '_candidate'], f'Incorrect choice for {name}')
                hits += choice['vit_label'] == row['truth']
                ecr += choice['vit_label'] == row['original_vit']
                choices.append((row, choice))
        close(hits / 140, method['accuracy'], name)
        close(ecr / 140, method['vit_ecr'], name)
        if choices:
            labels = Counter(p['vit_label'] for _, p in choices)
            correct = Counter(p['vit_label'] for r, p in choices if p['vit_label'] == r['truth'])
            close(sum(2 * correct[c] / (20 + labels[c]) for c in LABELS) / 7, method['macro_f1'], name)
    no_feasible = sum(not feasible[r['file']] for r in samples)
    require(no_feasible == report['candidate_statistics']['samples_without_feasible_candidate'], 'Incorrect Oracle failures')
    print(f'Oracle: {sum(map(len, feasible.values()))} feasible candidates; both upper bounds and all rankings matched')


def verify_m5():
    root = RESULTS / 'm5'
    rows = [load(path) for path in sorted((root / 'records').glob('*.json'))]
    cohort(rows, 140)
    for summary in csv_rows(root / 'comparison.csv'):
        method = summary['method']
        evaluation = classification(rows, method, 'fer')
        for key in ('vit_ecr', 'accuracy', 'macro_f1', 'successful'):
            close(evaluation[key], summary[key], f'M5 {method} {key}')
        for metric in ('ecr', 'accuracy'):
            close(mean(row['pools'][method][f'oracle_{metric}_hit'] for row in rows),
                  summary[f'oracle_{metric}'], f'M5 {method} Oracle')
    privacy = load(root / 'privacy.json')
    raw = [load(path) for path in sorted((root / 'privacy_records').glob('*.json'))]
    cohort(raw, 120)
    for method, expected in privacy['methods'].items():
        accepted = [row[method] for row in raw if row[method]['status'] == 'ok']
        hits = sum(row['correct_identity'] for row in accepted)
        require(cap_ok(accepted, privacy['arcface_threshold']), f'M5 privacy cap exceeded by {method}')
        close(len(accepted), expected['successful'], method)
        close(hits / len(raw), expected['identity_rate'], method)
        close(hits / len(accepted), expected['identity_rate_successful'], method)
        close(mean(row['sface_cosine'] for row in accepted), expected['sface_mean'], method)
    require(not privacy['privacy_passed'] and not privacy['selection']['clear_development_gain'],
            'Reported decision no longer follows the archived checks')
    print('M5: eight ablations and 120 identity checks matched; retained M3')


def cap_ok(accepted, cap):
    return all(row['arcface_cosine'] <= cap for row in accepted)


def assets(source, scope, bind):
    source = source.expanduser().resolve()
    if not source.is_dir() or source == ROOT:
        raise ValueError('Use the original face_project directory as --source')
    manifest = load(ROOT / 'manifests/assets.json')
    files = {rel: v for rel, v in manifest['files'].items()
             if scope == 'evaluation' or v['scope'] == 'inference'}
    errors = []
    for rel, expected in files.items():
        path = source / rel
        if not path.is_file():
            errors.append(f'missing: {rel}')
        elif path.stat().st_size != expected['size'] or sha256(path) != expected['sha256']:
            errors.append(f'mismatch: {rel}')
    if scope == 'evaluation':
        errors.extend(f'expected absent in original evaluation: {p}'
                      for p in manifest['intentionally_missing_for_evaluation'] if (source / p).exists())
    if errors:
        raise ValueError(f'{len(errors)} asset check errors:\n' + '\n'.join(errors[:12]))
    if bind:
        links = [(ROOT / rel, source / rel) for rel in ('models', 'results/v2_pilot20')]
        for link, path in links:
            if (link.exists() or link.is_symlink()) and (not link.is_symlink() or link.resolve() != path):
                raise ValueError(f'Existing destination needs review: {link}')
        for link, path in links:
            if not link.is_symlink():
                link.symlink_to(path, target_is_directory=True)
    print(f'Asset check passed ({scope}): {len(files)} files' + ('; local links ready' if bind else ''))


def infer(args):
    source = args.input.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if not source.exists():
        raise ValueError(f'Input does not exist: {source}')
    if output == source:
        raise ValueError('Choose an output path different from the input')
    if not (ROOT / 'models/inswapper_128.onnx').is_file() or not (RESULTS / 'v2_pilot20/identity_bank.npz').is_file():
        raise ValueError('Bind original assets first with the assets command')
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1')
    env.pop('FACE_USE_DML', None)
    call = [sys.executable, str(ROOT / 'v2/anonymize_v2.py'), '--input', str(source), '--output', str(output),
            '--profile', 'adaptive', '--adaptive-config', str(RESULTS / 'adaptive_m3/frozen_config.json'),
            '--domain', args.domain, '--threads', str(args.threads)]
    if args.limit is not None:
        call += ['--limit', str(args.limit)]
    return subprocess.run(call, cwd=ROOT, env=env).returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('verify', help='recompute archived metrics and verify included hashes')
    attach = sub.add_parser('assets', help='validate external asset hashes')
    attach.add_argument('--source', required=True, type=Path)
    attach.add_argument('--scope', choices=('inference', 'evaluation'), default='inference')
    attach.add_argument('--bind', action='store_true')
    inference = sub.add_parser('infer', help='run the final M3 configuration')
    inference.add_argument('--input', required=True, type=Path)
    inference.add_argument('--output', required=True, type=Path)
    inference.add_argument('--domain', choices=('standard', 'fer'), default='standard')
    inference.add_argument('--threads', type=int, default=2)
    inference.add_argument('--limit', type=int)
    args = parser.parse_args()
    if args.command == 'verify':
        verify_manifest()
        verify_main()
        verify_scoring_and_m4()
        verify_oracle()
        verify_m5()
    elif args.command == 'assets':
        assets(args.source, args.scope, args.bind)
    else:
        if args.threads < 1 or (args.limit is not None and args.limit < 1):
            parser.error('--threads and --limit must be positive')
        return infer(args)
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        sys.exit(1)
