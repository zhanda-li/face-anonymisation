"""Paired M5 ablation on the existing 140-image FER validation split."""

import argparse
import hashlib
import math
import os
from collections import Counter
from pathlib import Path
from statistics import mean

import cv2
import numpy as np

from adaptive import AdaptiveAnonymizer, BLENDS, usable_face
from benchmark_adaptive import metrics, read_json
from fer_oracle_candidates import sha256, write_json
from fer_oracle_report import rank_candidates, write_csv
from swap_core import ROOT
from vit_emotion import ViTEmotion

EXTRA_BLENDS = ((0.0, 0.50), (0.35, 0.65), (0.50, 0.0))
ALL_BLENDS = BLENDS + EXTRA_BLENDS
CAP = 0.25
OPTIONS = {
    'M3': ('bicubic', False, False),
    'joint': ('bicubic', False, True),
    'blends': ('bicubic', True, False),
    'lanczos': ('lanczos4', False, False),
    'joint_blends': ('bicubic', True, True),
    'joint_lanczos': ('lanczos4', False, True),
    'blends_lanczos': ('lanczos4', True, False),
    'joint_blends_lanczos': ('lanczos4', True, True),
}


def resize(image, interpolation):
    return cv2.resize(image, (256, 256), interpolation=(
        cv2.INTER_CUBIC if interpolation == 'bicubic' else cv2.INTER_LANCZOS4))


def score_candidates(runner, image, key, pairs):
    evaluator = runner.evaluator
    face = evaluator.face(image)
    if not usable_face(face):
        return [], {}, None
    source = runner.swapper.embedding(image, face)
    pseudonym, _ = runner.swapper.pseudonym(source, runner.bank, key, k=4, repel=0.25)
    prepared = runner.swapper.prepare_swap(image, face, pseudonym)
    _, fer_source = runner.auxiliary.predict(image, face)
    raf_source = evaluator.expression_probabilities(image, face)
    recognized_source = evaluator.identity(image, face)
    candidates, available = [], {}
    for index, eyes, mouth in pairs:
        anonymous = prepared.render(eyes, mouth)
        detected = evaluator.face(anonymous)
        candidate = {'candidate_id': index, 'eyes': eyes, 'mouth': mouth, 'status': 'output_detection_failed'}
        candidates.append(candidate)
        if not usable_face(detected):
            continue
        similarity = float(source @ runner.swapper.embedding(anonymous, detected))
        if not math.isfinite(similarity):
            candidate['status'] = 'invalid_identity_score'
            continue
        candidate['arcface_cosine'] = similarity
        if similarity > CAP:
            candidate['status'] = 'above_arcface_cap'
            continue
        _, fer = runner.auxiliary.predict(anonymous, detected)
        raf = evaluator.expression_probabilities(anonymous, detected)
        candidate.update(status='feasible', ferplus_distance=float(np.square(fer_source - fer).sum()),
                         raf_distance=float(np.square(raf_source - raf).sum()))
        if not all(math.isfinite(candidate[k]) for k in ('ferplus_distance', 'raf_distance')):
            raise ValueError(f'Nonfinite expression score for {key}')
        available[index] = (anonymous, detected)
    return candidates, available, recognized_source


def select(candidates, joint):
    return rank_candidates(candidates)['joint_50_50' if joint else 'M3_FERPlus']


def utility(runner, vit, source, available, candidate, include_identity=False):
    if 'vit' not in candidate:
        candidate['vit'] = vit.predict(available[candidate['candidate_id']][0])[0]
    if include_identity and 'sface_cosine' not in candidate:
        image, face = available[candidate['candidate_id']]
        candidate['sface_cosine'] = float(source @ runner.evaluator.identity(image, face))
    return candidate['vit']


def evaluate_pool(runner, vit, candidates, source, available, original, truth):
    results = {}
    for expanded in (False, True):
        pool = [c for c in candidates if expanded or c['candidate_id'] < len(BLENDS)]
        feasible = [c for c in pool if c['status'] == 'feasible']
        chosen = {}
        for joint in (False, True):
            candidate = select(pool, joint)
            if candidate is None:
                chosen[joint] = {'status': 'no_feasible_candidate'}
                continue
            label = utility(runner, vit, source, available, candidate, include_identity=True)
            chosen[joint] = {'status': 'ok', 'vit': label, **{
                k: candidate[k] for k in ('candidate_id', 'eyes', 'mouth', 'arcface_cosine', 'sface_cosine')
            }}
        consistent = correct = False
        # Chosen candidates already carry labels. The exact Oracle can stop once both hits are proved.
        for candidate in sorted(feasible, key=lambda c: 'vit' not in c):
            label = utility(runner, vit, source, available, candidate)
            consistent |= label == original
            correct |= label == truth
            if consistent and correct:
                break
        results[expanded] = {'methods': chosen, 'oracle_ecr_hit': int(consistent),
                             'oracle_accuracy_hit': int(correct), 'generated': len(pool),
                             'feasible': len(feasible)}
    return results


def development_row(runner, vit, image, key, truth, cached):
    if hashlib.sha256(resize(image, 'bicubic').tobytes()).hexdigest() != cached['resized_pixels_sha256']:
        raise ValueError(f'Validation input changed for {key}')
    original = cached['original_vit']
    truth_index = ViTEmotion.names.index(truth)
    pools = {}
    for name in ('bicubic', 'lanczos4'):
        offset = len(BLENDS) if name == 'bicubic' else 0
        blends = [(i, *ALL_BLENDS[i]) for i in range(offset, len(ALL_BLENDS))]
        new, available, source = score_candidates(runner, resize(image, name), key, blends)
        if name == 'bicubic':
            old = cached['candidates']
            if bool(new) != bool(old):
                raise ValueError(f'Bicubic source detection differs for {key}')
            new = old + new
        pools[name] = evaluate_pool(runner, vit, new, source, available, original, truth_index)
    row = {'file': key, 'truth': truth, 'original': {'vit': original}, 'methods': {}, 'pools': {}}
    for name, (interpolation, expanded, joint) in OPTIONS.items():
        pool = pools[interpolation][expanded]
        row['methods'][name] = pool['methods'][joint]
        row['pools'][name] = {k: v for k, v in pool.items() if k != 'methods'}
    return row


def paired_accuracy(rows, name):
    wins = losses = 0
    for r in rows:
        expected = ViTEmotion.names.index(r['truth'])
        before = r['methods']['M3'].get('vit') == expected
        after = r['methods'][name].get('vit') == expected
        wins += after and not before
        losses += before and not after
    n = wins + losses
    p = sum(math.comb(n, k) for k in range(wins, n + 1)) / (2 ** n)
    return wins, losses, p


def summarize_dev(rows, output, old):
    table, individual, by_class = [], [], []
    for name, (interpolation, expanded, joint) in OPTIONS.items():
        stats = metrics(rows, 'fer', name)
        info = [r['pools'][name] for r in rows]
        accepted = [r['methods'][name] for r in rows if r['methods'][name]['status'] == 'ok']
        wins, losses, p = paired_accuracy(rows, name)
        table.append({
            'method': name, 'interpolation': interpolation, 'blend_count': len(ALL_BLENDS if expanded else BLENDS),
            'joint_ranking': joint, 'inputs': len(rows), 'successful': len(accepted),
            'success_rate': stats['coverage'], 'vit_ecr': stats['vit_ecr'], 'accuracy': stats['accuracy'],
            'macro_f1': stats['macro_f1'], 'oracle_ecr': mean(q['oracle_ecr_hit'] for q in info),
            'oracle_accuracy': mean(q['oracle_accuracy_hit'] for q in info),
            'mean_arcface_cosine': mean(q['arcface_cosine'] for q in accepted),
            'mean_sface_cosine': mean(q['sface_cosine'] for q in accepted),
            'generated_candidates': sum(q['generated'] for q in info),
            'feasible_candidates': sum(q['feasible'] for q in info),
            'accuracy_wins': wins, 'accuracy_losses': losses, 'paired_one_sided_p': p,
        })
        for r in rows:
            individual.append(dict(file=r['file'], truth=r['truth'], original_vit=r['original']['vit'],
                                   method=name, **r['methods'][name], **r['pools'][name]))
        by_class.extend(dict(method=name, label=label, **result)
                        for label, result in stats['per_class'].items())

    references = read_json(old / 'summary.json')['comparison']
    for name, reference in zip(('M3', 'joint'), (references[0], references[3])):
        result = next(r for r in table if r['method'] == name)
        for field in ('vit_ecr', 'accuracy', 'macro_f1'):
            if not math.isclose(result[field], reference[field], abs_tol=1e-12):
                raise ValueError(f'{name} fails to reproduce cached validation {field}')
    base = table[0]
    ranked = sorted((r for r in table if r['joint_ranking']), key=lambda r: (
        r['successful'] >= base['successful'] and r['vit_ecr'] >= base['vit_ecr']
        and r['macro_f1'] >= base['macro_f1'],
        r['accuracy'], r['vit_ecr'], r['macro_f1'], r['successful'],
        r['interpolation'] == 'bicubic', -r['blend_count'],
    ), reverse=True)
    best = ranked[0]
    clear = (best['accuracy'] > base['accuracy'] and best['paired_one_sided_p'] <= 0.05
             and all(best[k] >= base[k] for k in ('successful', 'vit_ecr', 'macro_f1')))
    write_csv(output / 'comparison.csv', table)
    write_csv(output / 'per_sample.csv', individual)
    write_csv(output / 'per_class.csv', by_class)
    write_json(output / 'selection.json', {'selected': best, 'baseline': base, 'clear_development_gain': clear})


def development(args):
    old = args.cache
    protocol = read_json(old / 'protocol.json')
    config_path = ROOT / 'results/adaptive_m3/frozen_config.json'
    if sha256(config_path) != protocol['config_sha256'] or protocol['threshold'] != CAP:
        raise ValueError('M3 configuration changed')
    for model, digest in protocol['model_sha256'].items():
        if sha256(ROOT / 'models' / model) != digest:
            raise ValueError(f'Model changed: {model}')
    bank = args.source / 'results/v2_pilot20/identity_bank.npz'
    if sha256(bank) != protocol['bank_sha256']:
        raise ValueError('Identity bank changed')
    entries = read_json(args.source / 'data/fer2013_test_manifest.json')
    paths = {r['archive_path']: args.source.joinpath(*Path(r['file'].replace('\\', '/')).parts) for r in entries}
    plan = {'cache_protocol_sha256': sha256(old / 'protocol.json'), 'extra_blends': [list(a) for a in EXTRA_BLENDS],
            'alternative_interpolation': 'INTER_LANCZOS4', 'paired_one_sided_p_cap': 0.05}
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / 'development_plan.json'
    if path.exists() and read_json(path) != plan:
        raise ValueError('Existing results use a different development plan')
    if not path.exists():
        write_json(path, plan)
    records = args.output / 'records'
    records.mkdir(exist_ok=True)

    cv2.setNumThreads(1)
    os.environ.pop('FACE_USE_DML', None)
    runner = AdaptiveAnonymizer(ROOT, bank, args.threads, 'fer')
    vit = ViTEmotion(ROOT)
    for i in range(args.shard_index, len(protocol['inputs']), args.shard_count):
        destination = records / f'{i:03d}.json'
        if destination.exists():
            continue
        cached = read_json(old / 'records' / f'{i:03d}.json')
        entry = protocol['inputs'][i]
        key, truth = entry['file'], entry['truth']
        image = cv2.imdecode(np.fromfile(paths[key], np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f'Unable to decode {key}')
        row = development_row(runner, vit, image, key, truth, {**cached, **entry})
        write_json(destination, row)
        print(f'Cached {i + 1}/140', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cache', type=Path, default=ROOT / 'results/fer_oracle_joint')
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--shard-count', type=int, default=1)
    parser.add_argument('--shard-index', type=int, default=0)
    parser.add_argument('--report', action='store_true')
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.shard_count:
        parser.error('--shard-index must be in [0, shard-count)')
    if args.report:
        rows = [read_json(args.output / 'records' / f'{i:03d}.json') for i in range(140)]
        if Counter(r['truth'] for r in rows) != dict.fromkeys(ViTEmotion.names, 20):
            raise ValueError('Unexpected validation samples')
        summarize_dev(rows, args.output, args.cache)
    else:
        development(args)
