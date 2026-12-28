from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import shutil
import subprocess
import sys
from zipfile import ZIP_STORED, ZipFile

from assets import IDENTITY, M3 as PROJECT

SOURCE = Path(os.environ["COURSE_M3_SDK"]).resolve()
WORK = Path(os.environ["COURSE_M3_RUNS"]).resolve()
CODE = WORK / "runtime"


LINK = WORK / 'linked_m3'
OUT = WORK / 'outputs'
CONTROL = PROJECT / 'results/adaptive_m3/frozen_config.json'
BANK = SOURCE / 'results/v2_pilot20/identity_bank.npz'
ARCHIVE = SOURCE.parent / 'archive(1).zip'
DATASETS = {'fer': 9, 'hq': 8, 'pins': 3}
COUNTS = {'fer': 350, 'hq': 300, 'pins': 120}
LABELS = ('angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise')


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, columns=None):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


def source_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def expected_rows():
    return {d: jsonl(PROJECT / f'results/adaptive_m3/final_{d}/per_image.jsonl') for d in DATASETS}


def assign_path(key, suffix):
    p = PureWindowsPath(key)
    if p.anchor or not p.parts or any(part in ('.', '..') or ':' in part for part in p.parts):
        raise ValueError(f'Unexpected archive key: {key}')
    return Path(*p.parts).with_suffix(suffix)


def prepare():
    LINK.mkdir(exist_ok=True)
    identities = IDENTITY / 'audit/image_manifest.csv'
    index = {r['zip_path'].split('archive(2)/', 1)[-1]: r['sample_id'] for r in read_csv(identities)}
    sources_fer = {x['archive_path']: PureWindowsPath(x['file']).parts for x in json.loads(
        (SOURCE / 'data/fer2013_holdout_manifest.json').read_text(encoding='utf-8'))}
    sources_pins = {x['file']: x for x in json.loads((SOURCE / 'data/pins_manifest.json').read_text(encoding='utf-8'))}
    rows = []
    keys = set()
    cohorts = expected_rows()
    with ZipFile(ARCHIVE) as hq:
        for dataset, group in cohorts.items():
            if len(group) != COUNTS[dataset]:
                raise ValueError(f'{dataset} does not contain the frozen cohort')
            for i, entry in enumerate(group):
                key = entry['file']
                label = entry['truth'] or ''
                if dataset == 'hq':
                    content = hq.read(key)
                    suffix, coordinate, dimensions = '.jpg', 'celebahq256_source', 256
                elif dataset == 'fer':
                    content = SOURCE.joinpath(*sources_fer[key]).read_bytes()
                    suffix, coordinate, dimensions = '.jpg', 'fer2013_48_to_256_bicubic', 48
                else:
                    stem = PureWindowsPath(key).stem
                    image = SOURCE / 'results/pins_gan/original' / label / f'{stem}.png'
                    content = image.read_bytes() if image.is_file() else None
                    suffix, coordinate, dimensions = '.png', 'canonical256_v1', 256
                sample_id = (index[sources_pins[key]['archive_path']] if dataset == 'pins' else
                             f'{dataset}_{hashlib.sha256(key.encode()).hexdigest()[:16]}')
                if sample_id in keys:
                    raise ValueError(f'Duplicate sample ID: {sample_id}')
                keys.add(sample_id)
                relative = (Path('originals') / dataset / f'{sample_id}{suffix}').as_posix() if content else ''
                if content:
                    target = LINK / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if not target.exists() or target.read_bytes() != content:
                        target.write_bytes(content)
                rows.append({'sample_id': sample_id, 'dataset': dataset, 'original_path': relative,
                             'input_sha256': hashlib.sha256(content).hexdigest() if content else '',
                             'coordinate_contract': coordinate, 'width': dimensions, 'height': dimensions,
                             'seed_key': key, 'label': label, 'index': i})
    write_csv(LINK / 'evaluator_index.csv', rows)
    request_columns = ['sample_id', 'dataset', 'original_path', 'input_sha256', 'coordinate_contract', 'width', 'height']
    write_csv(LINK / 'requests.csv', [{k: row[k] for k in request_columns} for row in rows], request_columns)
    print(f'Frozen cohort staged: {dict(Counter(r["dataset"] for r in rows))}', flush=True)


def job_path(dataset, part, stage):
    return LINK / stage / 'jobs' / f'{dataset}-{part:02d}'


def group_jobs(stage):
    cohorts = defaultdict(list)
    for row in read_csv(LINK / 'evaluator_index.csv'):
        cohorts[row['dataset']].append(row)
    for dataset in DATASETS:
        rows = cohorts[dataset]
        if stage != 'full':
            yield dataset, 0, rows[:3]
        else:
            count = DATASETS[dataset]
            for i in range(count):
                yield dataset, i, rows[len(rows) * i // count:len(rows) * (i + 1) // count]


def load_original(row):
    path = LINK / row['original_path']
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != row['input_sha256']:
        raise ValueError(f'{row["sample_id"]}: input SHA-256 mismatch')
    return content


def generate(stage, dataset, part, rows, environment):
    job = job_path(dataset, part, stage)
    job.mkdir(parents=True, exist_ok=True)
    pending = {f'{r["sample_id"]}{Path(r["original_path"]).suffix}': r for r in rows if r['original_path']}
    zip_path = job / 'requests.zip'
    if not (job / 'rendered/run_log.csv').exists():
        with ZipFile(zip_path, 'w', compression=ZIP_STORED) as staged:
            for key, row in pending.items():
                assign_path(key, '.png')
                staged.writestr(key, load_original(row))
        if pending:
            seed_map = job / 'seed_map.json'
            seed_map.write_text(json.dumps({key: row['seed_key'] for key, row in pending.items()}), encoding='utf-8')
            command = [sys.executable, '-B', str(CODE / 'v2/anonymize_v2.py'), '--input', str(zip_path),
                       '--output', str(job / 'rendered'), '--profile', 'adaptive', '--adaptive-config', str(CONTROL),
                       '--bank', str(BANK), '--threads', '2', '--domain', 'fer' if dataset == 'fer' else 'standard',
                       '--seed-map', str(seed_map)]
            with (job / 'generator.log').open('a', encoding='utf-8') as stream:
                process = subprocess.run(command, env=environment, stdout=stream, stderr=subprocess.STDOUT,
                                         creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            if process.returncode not in (0, 2):
                raise RuntimeError(f'Generator failed. See {job / "generator.log"}')
    log = job / 'rendered/run_log.csv'
    rendered = read_csv(log) if log.exists() else []
    keys = [r['input'] for r in rendered]
    if len(set(keys)) != len(keys) or set(keys) != set(pending):
        raise ValueError(f'{dataset} part {part}: unexpected generator return IDs')
    by_key = {r['input']: r for r in rendered}
    manifest = []
    for request in rows:
        sample_id = request['sample_id']
        key = f'{sample_id}{Path(request["original_path"]).suffix}'
        row = by_key.get(key, {})
        status = row.get('status', 'failed')
        if status not in ('ok', 'failed'):
            raise ValueError(f'{sample_id}: unsupported generator status {status}')
        output = digest = ''
        if status == 'ok':
            path = (job / 'rendered' / assign_path(key, '.png')).resolve()
            if path != Path(row['output']).resolve() or not path.is_file():
                raise ValueError(f'{sample_id}: unexpected returned path')
            if not path.read_bytes().startswith(b'\x89PNG\r\n\x1a\n'):
                raise ValueError(f'{sample_id}: output is not PNG')
            named = LINK / stage / 'anon' / dataset / f'{sample_id}.png'
            named.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, named)
            output = named.relative_to(LINK).as_posix()
            digest = source_digest(named)
        manifest.append({**request, 'anonymized_path': output, 'output_sha256': digest, 'status': status,
                         'reason': row.get('reason', '') if row else 'input_missing',
                         'arcface_cosine': row.get('identity_cosine', ''),
                         'alpha_eye': row.get('eyes', ''), 'alpha_mouth': row.get('mouth', '')})
    write_csv(job / 'handoff.csv', manifest)


def evaluate(stage, dataset, part):
    import onnxruntime
    import cv2
    import numpy as np

    sys.path.insert(0, str(CODE / 'v2'))
    from evaluation_v2 import Evaluator
    from vit_emotion import ViTEmotion

    cv2.setNumThreads(1)
    job = job_path(dataset, part, stage)
    manifest = read_csv(job / 'handoff.csv')
    screen = Evaluator(CODE, threshold=0.3 if dataset == 'fer' else 0.7)
    expression = ViTEmotion(CODE)
    classifier = None
    if dataset == 'pins':
        with np.load(SOURCE / 'results/pins_gan/classifier.npz') as bank:
            classifier = bank['labels'], bank['centroids']

    def score(image):
        face = screen.face(image)
        if dataset == 'fer':
            return {'vit': expression.predict(image)[0]}
        if face is None:
            return None
        return {'vit': expression.predict(image, face)[0], 'raf': screen.expression(image, face),
                'identity': str(classifier[0][np.argmax(classifier[1] @ screen.identity(image, face))]) if classifier else None}

    evidence = []
    for row in manifest:
        original = None
        if row['original_path']:
            raw = load_original(row)
            image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if image is None or image.shape != (int(row['height']), int(row['width']), 3):
                raise ValueError(f'{row["sample_id"]}: original dimensions or channels differ from contract')
            if dataset == 'fer':
                image = cv2.resize(image, (256, 256), interpolation=cv2.INTER_CUBIC)
            original = score(image)
        anonymous = {'status': row['status']}
        if row['status'] == 'ok':
            data = (LINK / row['anonymized_path']).read_bytes()
            if hashlib.sha256(data).hexdigest() != row['output_sha256']:
                raise ValueError(f'{row["sample_id"]}: output SHA-256 mismatch')
            image_out = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
            if image_out is None or image_out.shape != image.shape or image_out.dtype != np.uint8:
                raise ValueError(f'{row["sample_id"]}: anonymous dimensions, channels or bit depth changed')
            result = score(image_out)
            if result is None:
                anonymous['status'] = 'evaluation_face_failed'
            else:
                anonymous.update(result)
        evidence.append({**row, 'original': original, 'anonymous': anonymous})
    (job / 'evaluation.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in evidence), encoding='utf-8')


def run_one(stage, dataset, part, rows, environment):
    generate(stage, dataset, part, rows, environment)
    job = job_path(dataset, part, stage)
    args = [sys.executable, '-B', str(Path(__file__).resolve()), 'eval', stage, dataset, str(part)]
    with (job / 'evaluator.log').open('a', encoding='utf-8') as stream:
        subprocess.run(args, env=environment, check=True, stdout=stream, stderr=subprocess.STDOUT,
                       creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    return dataset, part, len(rows)


def run(stage, workers):
    e = os.environ.copy()
    e.setdefault('PYTHONUTF8', '1')
    e.setdefault('OPENBLAS_NUM_THREADS', '1')
    e.pop('FACE_USE_DML', None)
    jobs = list(group_jobs(stage))
    errors = []
    with ThreadPoolExecutor(max_workers=workers) as group:
        processes = {group.submit(run_one, stage, d, i, rows, e): (d, i) for d, i, rows in jobs}
        for future in as_completed(processes):
            d, i = processes[future]
            try:
                _, _, count = future.result()
                print(f'{stage} {d} shard {i}: {count} input IDs generated and evaluated', flush=True)
            except (ValueError, subprocess.SubprocessError, RuntimeError) as exc:
                errors.append((d, i))
                print(f'{stage} {d} shard {i} failed: {exc}', flush=True)
    if errors:
        raise RuntimeError(f'Failed jobs: {errors}')


def assemble(stage):
    groups = defaultdict(list)
    seen = set()
    for dataset, part, requested in group_jobs(stage):
        returned = jsonl(job_path(dataset, part, stage) / 'evaluation.jsonl')
        expected = {r['sample_id'] for r in requested}
        ids = {r['sample_id'] for r in returned}
        if len(ids) != len(returned) or ids != expected or ids & seen:
            raise ValueError(f'{dataset} part {part}: incomplete or duplicated sample IDs')
        for result in returned:
            groups[dataset].append(result)
        seen.update(ids)
    return groups


def report(stage):
    import onnxruntime
    sys.path.insert(0, str(CODE / 'v2'))
    from benchmark_adaptive import metrics

    groups = assemble(stage)
    old = expected_rows()
    summary = []
    pairs = []
    details = []
    issues = []
    for d, rows in groups.items():
        threshold = '0.25' if d == 'fer' else '0.05'
        historical = {x['file']: x for x in old[d]}
        aligned = []
        for row in rows:
            previous = historical[row['seed_key']]
            old_result = previous['methods'][threshold]
            keys = ['vit'] if d == 'fer' else ['vit', 'raf'] if d == 'hq' else ['vit', 'raf', 'identity']
            old_ok = old_result['status'] == 'ok'
            new_ok = row['anonymous']['status'] == 'ok'
            changes = [k for k in keys if (row['original'] or {}).get(k) != (previous['original'] or {}).get(k)
                       or (new_ok and row['anonymous'].get(k) != old_result.get(k))]
            if old_ok != new_ok or changes:
                issues.append((d, row['sample_id'], old_ok, new_ok, changes))
            aligned.append({'file': row['seed_key'], 'truth': row['label'], 'original': row['original'],
                            'methods': {'anon': row['anonymous']}})
            pairs.append({'sample_id': row['sample_id'], 'dataset': d, 'split': 'test',
                          'original_path': row['original_path'], 'anonymized_path': row['anonymized_path'],
                          'label': row['label'], 'status': row['anonymous']['status']})
            details.append({'sample_id': row['sample_id'], 'dataset': d, 'input_sha256': row['input_sha256'],
                            'output_sha256': row['output_sha256'], 'return_status': row['status'],
                            'evaluation_status': row['anonymous']['status'], 'reason': row['reason'],
                            **{f'original_{key}': (row['original'] or {}).get(key) for key in keys},
                            **{f'anonymous_{key}': row['anonymous'].get(key) for key in keys}})
        anon = metrics(aligned, d, 'anon')
        original = metrics(aligned, d, 'original')
        row = {'dataset': d, 'n': anon['count'], 'output_ok': anon['successful'],
               'coverage': anon['coverage'], 'viT_ECR': anon['vit_ecr'], 'RAF_ECR': anon.get('raf_ecr'),
               'original_accuracy': original.get('accuracy', original.get('identity_accuracy')),
               'anonymous_accuracy': anon.get('accuracy', anon.get('identity_accuracy')),
               'anonymous_macro_f1': anon.get('macro_f1')}
        if d == 'pins':
            n, correct = anon['count'], anon['identity_correct']
            row.update(anonymous_success_only_top1=anon['identity_accuracy_successful'],
                       lower_bound_top1=correct / n, upper_bound_top1=(correct + n - anon['successful']) / n)
        summary.append(row)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print('Differences against last in-memory run:', len(issues), issues[:10], flush=True)
    print('Failures:', Counter((r['dataset'], r['return_status'], r['reason']) for r in details
                                if r['evaluation_status'] != 'ok'), flush=True)
    if stage == 'full':
        assert sum(x['n'] for x in summary) == 770
        OUT.mkdir(parents=True, exist_ok=True)
        write_csv(LINK / stage / 'paired_expression_manifest.csv', pairs)
        ready_for_expression = [r for r in pairs if r['dataset'] == 'fer' and r['status'] == 'ok']
        write_csv(LINK / stage / 'fer_labeled_pairs.csv', ready_for_expression)
        write_csv(OUT / 'M3联调_指标.csv', summary, list(dict.fromkeys(k for r in summary for k in r)))
        write_csv(OUT / 'M3联调_逐样本校验.csv', details, list(dict.fromkeys(k for r in details for k in r)))
        (LINK / stage / 'differences.json').write_text(json.dumps(issues, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    match sys.argv[1:]:
        case ['prepare']:
            prepare()
        case ['run', stage, workers]:
            run(stage, int(workers))
        case ['eval', stage, dataset, part]:
            evaluate(stage, dataset, int(part))
        case ['report', stage]:
            report(stage)
        case _:
            raise ValueError('prepare | run STAGE WORKERS | report STAGE')
