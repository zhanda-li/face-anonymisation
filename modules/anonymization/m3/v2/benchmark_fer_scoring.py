"""Calibrate FER candidate ranking while holding the identity candidates and ArcFace cap fixed."""

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import cv2

from adaptive import AdaptiveAnonymizer, Rejected, expression_score
from benchmark_adaptive import metrics, read_fer_image, read_json, samples
from swap_core import ROOT
from vit_emotion import ViTEmotion

DEV_WEIGHTS = (0.0, 0.25, 0.50, 0.75, 1.0)


def weight_name(weight):
    return f'{weight:.2f}'


def validation_samples(source):
    records = read_json(source / 'data/fer2013_test_manifest.json')
    groups = defaultdict(list)
    for record in records:
        groups[record['label']].append(record)
    for index in range(10, 30):
        for label in ViTEmotion.names:
            record = groups[label][index]
            yield record['archive_path'], read_fer_image(source, record['file']), label


def evaluate(runner, vit, image, key, truth, threshold, weights):
    original = {'vit': vit.predict(image)[0]} if image is not None else None
    methods = {weight_name(weight): {'status': 'source_failed'} for weight in weights}
    row = {'file': key, 'truth': truth, 'original': original, 'methods': methods}
    if image is None:
        return row
    face = runner.evaluator.face(image)
    if face is None:
        return row
    policies = [(threshold, weight) for weight in weights]
    try:
        _, selected = runner.select_policies(image, key, policies, face=face)
    except Rejected:
        return row

    source = runner.evaluator.identity(image, face)
    memo = {}
    for (limit, weight), candidate in selected.items():
        if candidate is None:
            methods[weight_name(weight)] = {'status': 'no_feasible_candidate'}
            continue
        if id(candidate) not in memo:
            recognized = runner.evaluator.identity(candidate.image, candidate.face)
            memo[id(candidate)] = (vit.predict(candidate.image)[0], float(source @ recognized))
        label, cosine = memo[id(candidate)]
        methods[weight_name(weight)] = {
            'status': 'ok', 'vit': label, 'eyes': candidate.eyes, 'mouth': candidate.mouth,
            'ferplus_distance': candidate.expression_distance, 'raf_distance': candidate.raf_distance,
            'selection_distance': expression_score(candidate, weight),
            'arcface_cosine': candidate.identity_cosine, 'sface_cosine': cosine,
        }
    return row


def summarize(rows, weights):
    out = {}
    for weight in weights:
        name = weight_name(weight)
        info = metrics(rows, 'fer', name)
        cosines = [r['methods'][name]['sface_cosine'] for r in rows if r['methods'][name]['status'] == 'ok']
        info['mean_sface_cosine'] = sum(cosines) / len(cosines) if cosines else None
        out[name] = info
    return out


def improves(new, base):
    return (new['accuracy'] > base['accuracy'] and new['macro_f1'] >= base['macro_f1']
            and new['vit_ecr'] >= base['vit_ecr'] and new['successful'] >= base['successful'])


def main(args):
    args.output.mkdir(parents=True, exist_ok=True)
    config = read_json(args.reference / 'frozen_config.json')
    if config['mode'] != 'm3' or config.get('fer_raf_weight', 0) != 0:
        raise ValueError('Expected the original frozen M3 configuration')
    threshold = config['identity_thresholds']['fer']
    selection = args.output / 'selection.json'
    if args.split == 'dev':
        items = samples(args.source, 'fer', 'dev', interleave_fer_dev=True)
        weights = DEV_WEIGHTS
        expected = 10
    else:
        weight = read_json(selection)['raf_weight']
        if weight == 0:
            print('No adjusted scorer met the development criteria.')
            return
        items = validation_samples(args.source)
        weights = (0.0, weight)
        expected = 20

    checkpoint = args.output / f'{args.split}_per_image.jsonl'
    rows = [json.loads(line) for line in checkpoint.read_text(encoding='utf-8').splitlines()] if checkpoint.exists() else []
    run_path = args.output / f'{args.split}_run.json'
    run = {'source': str(args.source.resolve()), 'weights': weights, 'threshold': threshold}
    run_json = json.dumps(run, indent=2)
    if run_path.exists() and run_path.read_text(encoding='utf-8') != run_json:
        raise ValueError('Existing FER checkpoint uses different settings')
    run_path.write_text(run_json, encoding='utf-8')

    cv2.setNumThreads(1)
    os.environ.pop('FACE_USE_DML', None)
    runner = AdaptiveAnonymizer(ROOT, args.source / 'results/v2_pilot20/identity_bank.npz', args.threads, 'fer')
    vit = ViTEmotion(ROOT)
    with checkpoint.open('a', encoding='utf-8', buffering=1) as stream:
        for index, (key, image, truth) in enumerate(items):
            if index < len(rows):
                if rows[index]['file'] != key:
                    raise ValueError('FER sample order differs from the existing checkpoint')
                continue
            row = evaluate(runner, vit, image, key, truth, threshold, weights)
            stream.write(json.dumps(row) + '\n')
            rows.append(row)
            if len(rows) % 7 == 0:
                print(args.split, len(rows), flush=True)
    if Counter(r['truth'] for r in rows) != dict.fromkeys(ViTEmotion.names, expected):
        raise ValueError('Incorrect FER class counts')

    if args.split == 'dev':
        ref = {r['file']: r for r in map(json.loads, (args.reference / 'dev_fer/per_image.jsonl').read_text().splitlines())}
        for r in rows:
            old = ref[r['file']]
            before, after = old['methods'][f'{threshold:.2f}'], r['methods']['0.00']
            if (old['original'] or {}).get('vit') != (r['original'] or {}).get('vit') or any(
                before.get(key) != after.get(key) for key in ('status', 'vit')
            ) or (before['status'] == 'ok'
                  and (before['alpha_eye'], before['alpha_mouth']) != (after['eyes'], after['mouth'])):
                raise ValueError(f'Weight-zero selection differs from previous M3 for {r["file"]}')

    stats = summarize(rows, weights)
    result = {'run': run, 'methods': stats}
    base = stats[weight_name(0.0)]
    if args.split == 'dev':
        qualified = [w for w in weights if improves(stats[weight_name(w)], base)]
        weight = max(qualified, key=lambda w: (stats[weight_name(w)]['accuracy'],
                                               stats[weight_name(w)]['macro_f1'],
                                               stats[weight_name(w)]['vit_ecr'], -w), default=0.0)
        selection.write_text(json.dumps({'raf_weight': weight, 'threshold': threshold}, indent=2),
                             encoding='utf-8')
    else:
        result['passed'] = improves(stats[weight_name(weight)], base)
        if result['passed']:
            config['fer_raf_weight'] = weight
            (args.output / 'frozen_config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')

    summary = args.output / f'{args.split}_metrics.json'
    summary.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(summary, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--reference', type=Path, default=ROOT / 'results/adaptive_m3')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--split', choices=('dev', 'validation'), required=True)
    parser.add_argument('--threads', type=int, default=2)
    main(parser.parse_args())
