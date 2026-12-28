"""Calibrate on development splits and compare a frozen policy on final splits."""
import argparse
import csv
import json
import os
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PureWindowsPath

import cv2
import numpy as np

from adaptive import AdaptiveAnonymizer, Rejected, load_threshold
from evaluation_v2 import save
from swap_core import ROOT
from vit_emotion import ViTEmotion

THRESHOLDS = (0.05, 0.10, 0.15, 0.25, 0.35)
DATASETS = ('hq', 'pins', 'fer')
CHALLENGES = (
    ('Pins 原身份识别率', 'pins', 'identity_accuracy', 'pins_anonymous_identity_accuracy', '<=', 0.10),
    ('Pins ViT 表情一致率', 'pins', 'vit_ecr', 'pins_vit_ecr', '>=', 0.80),
    ('CelebA-HQ ViT 表情一致率', 'hq', 'vit_ecr', 'hq_vit_ecr', '>=', 0.88),
    ('CelebA-HQ RAF 表情一致率', 'hq', 'raf_ecr', 'hq_raf_ecr', '>=', 0.90),
    ('FER-2013 ViT 表情一致率', 'fer', 'vit_ecr', 'fer_ecr', '>=', 0.60),
    ('FER-2013 匿名图准确率', 'fer', 'accuracy', 'fer_anonymous_accuracy', '>=', 0.50),
    ('FER-2013 Macro-F1', 'fer', 'macro_f1', None, '>=', 0.45),
)
FINAL_COUNTS = {'hq': 300, 'pins': 120, 'fer': 350}


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def imread(path):
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR) if path.is_file() else None


def read_fer_image(source, file):
    image = imread(source.joinpath(*PureWindowsPath(file).parts))
    if image is not None:
        image = cv2.resize(image, (256, 256), interpolation=cv2.INTER_CUBIC)
    return image


def samples(source, dataset, split, interleave_fer_dev=False):
    if dataset == 'hq':
        with zipfile.ZipFile(source.parent / 'archive(1).zip') as archive:
            if split == 'final':
                names = read_json(source / 'results/v2_final300/manifest.json')
            else:
                names = sorted(n for n in archive.namelist() if n.endswith('.jpg'))
                order = np.random.default_rng(20261123).permutation(len(names))
                names = [names[i] for i in order[:40]]
            for name in names:
                yield name, cv2.imdecode(np.frombuffer(archive.read(name), np.uint8), 1), None
    elif dataset == 'pins':
        people = defaultdict(list)
        for row in read_json(source / 'data/pins_manifest.json'):
            people[row['identity']].append(row)
        for person, records in sorted(people.items()):
            for row in (records[:2] if split == 'dev' else records[4:]):
                file = PureWindowsPath(row['file'])
                saved = source / 'results/pins_gan/original' / person / (file.stem + '.png')
                image = imread(saved)
                if image is None and split == 'dev':
                    image = imread(source.joinpath(*file.parts))
                yield row['file'], image, person
    else:
        manifest = 'fer2013_test_manifest.json' if split == 'dev' else 'fer2013_holdout_manifest.json'
        rows = read_json(source / 'data' / manifest)
        if interleave_fer_dev:
            groups = defaultdict(list)
            for row in rows:
                groups[row['label']].append(row)
            rows = [groups[label][i] for i in range(10) for label in ViTEmotion.names]
        counts = Counter()
        for row in rows:
            label = row['label']
            if split == 'dev' and counts[label] >= 10:
                continue
            counts[label] += 1
            yield row['archive_path'], read_fer_image(source, row['file']), label


def prediction(runner, vit, classifier, image, face, dataset):
    evaluator = runner.evaluator
    return {
        'vit': vit.predict(image, None if dataset == 'fer' else face)[0],
        'raf': evaluator.expression(image, face) if dataset != 'fer' else None,
        'identity': str(classifier[0][np.argmax(classifier[1] @ evaluator.identity(image, face))])
        if classifier is not None else None,
    }


def evaluate_sample(runner, vit, classifier, image, key, truth, dataset, mode, thresholds, out, save_images,
                    raf_weight=0.0):
    names = ['balanced'] + [f'{x:.2f}' for x in thresholds]
    row = {'file': key, 'truth': truth, 'original': None, 'methods': {}}
    started = time.perf_counter()
    face = runner.evaluator.face(image) if image is not None else None
    row['status'] = 'source_failed' if face is None else 'ok'
    if face is None:
        if image is not None and dataset == 'fer':
            row['original'] = {'vit': vit.predict(image)[0]}
        row['methods'] = {name: {'status': 'source_failed'} for name in names}
        return row
    row['original'] = prediction(runner, vit, classifier, image, face, dataset)
    try:
        baseline, options = runner.select(image, key, thresholds, mode, include_baseline=True, face=face,
                                          raf_weight=raf_weight)
        best = {'balanced': baseline, **{f'{t:.2f}': item for t, item in options.items()}}
    except Rejected:
        row['methods'] = {name: {'status': 'source_failed'} for name in names}
        row['status'] = 'source_failed'
        return row
    memo = {}
    for name, item in best.items():
        if item is None:
            row['methods'][name] = {'status': 'output_detection_failed' if name == 'balanced'
                                    else 'no_feasible_candidate'}
            continue
        if id(item) not in memo:
            memo[id(item)] = prediction(runner, vit, classifier, item.image, item.face, dataset)
        result = dict(memo[id(item)], status='ok', alpha_eye=item.eyes, alpha_mouth=item.mouth,
                      arcface_cosine=item.identity_cosine, distance=item.expression_distance,
                      mixture=item.mixture, beta=item.beta)
        if raf_weight:
            result.update(raf_weight=raf_weight, raf_distance=item.raf_distance)
        row['methods'][name] = result
        if save_images and name != 'balanced':
            stem = PureWindowsPath(key).stem
            if dataset == 'pins':
                stem = f'{truth}__{stem}'
            save(out / 'anonymous' / (stem + '.png'), item.image)
    row['seconds'] = time.perf_counter() - started
    return row


def metrics(rows, dataset, name):
    result = [r['original'] if name == 'original' else r['methods'][name] for r in rows]
    ok = [p is not None and p.get('status', 'ok') == 'ok' for p in result]
    n = len(rows)
    stats = {'count': n, 'successful': sum(ok), 'coverage': sum(ok) / n}
    stats['statuses'] = dict(Counter(p.get('status', 'ok') if p else 'source_failed' for p in result))
    for classifier in ('vit', 'raf') if dataset != 'fer' else ('vit',):
        matches = sum(valid and row['original'] is not None and
                      row['original'][classifier] == pred[classifier]
                      for row, pred, valid in zip(rows, result, ok))
        stats[f'{classifier}_ecr'] = matches / n
    if dataset == 'pins':
        hit = sum(valid and row['truth'] == p['identity'] for row, p, valid in zip(rows, result, ok))
        stats.update(identity_accuracy=hit / n, identity_correct=hit,
                     identity_accuracy_successful=hit / sum(ok) if any(ok) else None)
    if dataset == 'fer':
        truth = np.array([ViTEmotion.names.index(r['truth']) for r in rows])
        pred = np.array([p['vit'] if valid else -1 for p, valid in zip(result, ok)])
        by_class = {}
        for i, label in enumerate(ViTEmotion.names):
            actual = truth == i
            predicted = pred == i
            correct = int((actual & predicted).sum())
            support = int(actual.sum())
            denominator = support + int(predicted.sum())
            by_class[label] = {'count': support, 'correct': correct,
                               'accuracy': correct / support if support else None,
                               'f1': 2 * correct / denominator if denominator else 0}
        stats.update(accuracy=float((pred == truth).mean()), macro_f1=float(np.mean(
            [entry['f1'] for entry in by_class.values()])), per_class=by_class)
    return stats


def calibrate(base_dir, mode):
    runs = {d: read_json(base_dir / f'dev_{d}/metrics.json') for d in DATASETS}
    expected = {'hq': 40, 'pins': 60, 'fer': 70}
    if any(r['run']['mode'] != mode or r['methods']['balanced']['count'] != expected[d]
           or r['run']['thresholds'] != list(THRESHOLDS) for d, r in runs.items()):
        raise ValueError('Calibration requires all development sets and thresholds in the requested mode')
    dev = {d: r['methods'] for d, r in runs.items()}
    keys = [f'{x:.2f}' for x in THRESHOLDS]

    def standard_score(key):
        pins, hq = dev['pins'][key], dev['hq'][key]
        coverage_ok = all(dev[d][key]['successful'] >= dev[d]['balanced']['successful'] - 1
                          for d in ('pins', 'hq'))
        privacy_ok = pins['identity_accuracy'] <= 0.10
        utility = (pins['vit_ecr'] + hq['vit_ecr'] + hq['raf_ecr']) / 3
        return (coverage_ok, privacy_ok, 0 if privacy_ok else -pins['identity_accuracy'],
                utility, -pins['identity_accuracy'], -float(key))

    def fer_score(key):
        fer = dev['fer'][key]
        coverage_ok = fer['successful'] >= dev['fer']['balanced']['successful'] - 1
        return coverage_ok, fer['vit_ecr'] + fer['accuracy'] + fer['macro_f1'], -float(key)

    return {'mode': mode, 'auxiliary': 'FERPlus', 'identity': 'ArcFace',
            'identity_thresholds': {'standard': float(max(keys, key=standard_score)),
                                    'fer': float(max(keys, key=fer_score))},
            'candidates': THRESHOLDS,
            'development_counts': {d: dev[d]['balanced']['count'] for d in DATASETS}}


def report(source, output, mode):
    config = read_json(output / 'frozen_config.json')
    finals = {d: read_json(output / f'final_{d}/metrics.json') for d in DATASETS}
    if config['mode'] != mode or any(
        final['run']['mode'] != mode or final['methods']['balanced']['count'] != FINAL_COUNTS[d]
        for d, final in finals.items()
    ):
        raise ValueError('The challenge report requires the full final datasets and frozen mode')
    if finals['fer']['run'].get('fer_raf_weight', 0.0) != config.get('fer_raf_weight', 0.0):
        raise ValueError('The FER results use a different scoring weight from the frozen configuration')
    historical = read_json(source / 'FINAL_DELIVERY/Final_metrics.json')
    historical_fer = read_json(source / 'results/v2_final_fer350/metrics.json')
    rows = []
    for label, dataset, metric, historic_key, operator, target in CHALLENGES:
        domain = 'fer' if dataset == 'fer' else 'standard'
        threshold = f"{config['identity_thresholds'][domain]:.2f}"
        tested = finals[dataset]['methods']
        adaptive = tested[threshold][metric]
        rows.append({'metric': label, 'historical': historical[historic_key] if historic_key
                     else historical_fer['anonymous_macro_f1'],
                     'rerun_balanced': tested['balanced'][metric], 'adaptive': adaptive,
                     'operator': operator, 'target': target,
                     'reached': adaptive <= target if operator == '<=' else adaptive >= target,
                     'successful': tested[threshold]['successful'], 'count': tested[threshold]['count']})
    summary = {'mode': mode, 'frozen_config': config, 'targets_reached': sum(r['reached'] for r in rows),
               'metrics': rows}
    (output / 'challenge_results.json').write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    with (output / 'challenge_results.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


def main(args):
    source = args.source.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.split == 'report':
        report(source, output, args.mode)
        return
    if args.split == 'calibrate':
        config = calibrate(output, args.mode)
        with (output / 'frozen_config.json').open('x', encoding='utf-8') as stream:
            json.dump(config, stream, indent=2)
        print(config)
        return
    out = output / f'{args.split}_{args.dataset}'
    out.mkdir(exist_ok=True)
    domain = 'fer' if args.dataset == 'fer' else 'standard'
    raf_weight = 0.0
    if args.split == 'final':
        config = read_json(output / 'frozen_config.json')
        if config['mode'] != args.mode:
            raise ValueError('Mode must match the frozen development configuration')
        thresholds = (load_threshold(output / 'frozen_config.json', domain),)
        if args.dataset == 'fer':
            raf_weight = float(config.get('fer_raf_weight', 0.0))
            if not 0 <= raf_weight <= 1:
                raise ValueError('fer_raf_weight must be in [0, 1]')
    else:
        thresholds = (args.dev_threshold,) if args.dev_threshold is not None else THRESHOLDS
    run = {'source': str(source), 'split': args.split, 'dataset': args.dataset,
           'mode': args.mode, 'thresholds': list(thresholds), 'limit': args.limit}
    if args.interleave_fer_dev:
        run['sample_order'] = 'interleaved'
    if raf_weight:
        run['fer_raf_weight'] = raf_weight
    run_file = out / 'run.json'
    if run_file.exists() and read_json(run_file) != run:
        raise ValueError('Existing run uses a different configuration. Use a different output directory.')
    run_file.write_text(json.dumps(run, indent=2), encoding='utf-8')
    cv2.setNumThreads(1)
    os.environ.pop('FACE_USE_DML', None)
    runner = AdaptiveAnonymizer(ROOT, source / 'results/v2_pilot20/identity_bank.npz',
                                args.threads, domain)
    vit = ViTEmotion(ROOT)
    classifier = None
    if args.dataset == 'pins':
        with np.load(source / 'results/pins_gan/classifier.npz') as model:
            classifier = model['labels'], model['centroids']
    checkpoint = out / 'per_image.jsonl'
    rows = [json.loads(line) for line in checkpoint.read_text(encoding='utf-8').splitlines()] if checkpoint.exists() else []
    with checkpoint.open('a', encoding='utf-8', buffering=1) as stream:
        items = samples(source, args.dataset, args.split, args.interleave_fer_dev)
        for index, (key, image, truth) in enumerate(items):
            if args.limit and index >= args.limit:
                break
            if index < len(rows):
                if rows[index]['file'] != key:
                    raise ValueError('Sample order differs from the existing checkpoint')
                continue
            row = evaluate_sample(runner, vit, classifier, image, key, truth, args.dataset,
                                  args.mode, thresholds, out, args.save_images, raf_weight=raf_weight)
            stream.write(json.dumps(row) + '\n')
            rows.append(row)
            if len(rows) == 1 or len(rows) % 10 == 0:
                print(args.split, args.dataset, len(rows), flush=True)
    names = ['original', 'balanced'] + [f'{x:.2f}' for x in thresholds]
    summary = {'run': run, 'methods': {name: metrics(rows, args.dataset, name) for name in names},
               'mean_seconds': sum(r.get('seconds', 0) for r in rows) / len(rows)}
    (out / 'metrics.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    flat = [dict(file=r['file'], truth=r['truth'], method=name, **value)
            for r in rows for name, value in r['methods'].items()]
    with (out / 'per_image.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, sorted(set().union(*(row.keys() for row in flat))))
        writer.writeheader()
        writer.writerows(flat)
    print(out / 'metrics.json', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--split', choices=('dev', 'calibrate', 'final', 'report'), required=True)
    parser.add_argument('--dataset', choices=DATASETS)
    parser.add_argument('--mode', choices=('m3', 'm4'), default='m3')
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--dev-threshold', type=float, choices=THRESHOLDS)
    parser.add_argument('--interleave-fer-dev', action='store_true')
    parser.add_argument('--save-images', action='store_true')
    arguments = parser.parse_args()
    if arguments.split in ('dev', 'final') and arguments.dataset is None:
        parser.error('--dataset is required for dev/final')
    if arguments.limit is not None and arguments.limit < 1:
        parser.error('--limit must be positive')
    if arguments.dev_threshold is not None and arguments.split != 'dev':
        parser.error('--dev-threshold requires --split dev')
    if arguments.interleave_fer_dev and (arguments.split, arguments.dataset) != ('dev', 'fer'):
        parser.error('--interleave-fer-dev requires --split dev --dataset fer')
    main(arguments)
