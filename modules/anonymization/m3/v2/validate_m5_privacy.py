"""Check the selected FER setting on labeled Pins images under matched low resolution."""

import argparse
import os
from collections import Counter
from pathlib import Path
from statistics import mean

import cv2
import numpy as np

from adaptive import AdaptiveAnonymizer, BLENDS, usable_face
from benchmark_adaptive import read_json, samples
from benchmark_m5 import ALL_BLENDS, CAP, resize, score_candidates, select
from fer_oracle_candidates import sha256, write_json
from fer_oracle_report import write_csv
from swap_core import ROOT


def evaluate(runner, key, aligned, truth, choice, labels, centers):
    row = {'file': key, 'truth': truth, 'original_prediction': None,
           'M3': {'status': 'source_failed'}, 'M5_candidate': {'status': 'source_failed'}}
    if aligned is None:
        return row
    image = cv2.resize(aligned, (48, 48), interpolation=cv2.INTER_AREA)
    cubic = resize(image, 'bicubic')
    face = runner.evaluator.face(cubic)
    reference = runner.evaluator.identity(cubic, face) if usable_face(face) else None
    if reference is not None:
        row['original_prediction'] = str(labels[int(np.argmax(centers @ reference))])

    interp = choice['interpolation']
    count = choice['blend_count']
    cubic_count = count if interp == 'bicubic' else len(BLENDS)
    cubic_pool = score_candidates(runner, cubic, key, [
        (i, *pair) for i, pair in enumerate(ALL_BLENDS[:cubic_count])
    ])
    selected_pool = cubic_pool
    if interp != 'bicubic':
        selected_pool = score_candidates(runner, resize(image, interp), key, [
            (i, *pair) for i, pair in enumerate(ALL_BLENDS[:count])
        ])
    for name, (candidates, images, _), number, joint in (
        ('M3', cubic_pool, len(BLENDS), False), ('M5_candidate', selected_pool, count, True)
    ):
        row[name] = {'status': 'no_feasible_candidate' if candidates else 'source_failed'}
        candidate = select([c for c in candidates if c['candidate_id'] < number], joint)
        if candidate is None:
            continue
        anon, points = images[candidate['candidate_id']]
        descriptor = runner.evaluator.identity(anon, points)
        prediction = str(labels[int(np.argmax(centers @ descriptor))])
        row[name] = {'status': 'ok', 'predicted_identity': prediction,
                     'correct_identity': prediction == truth,
                     'arcface_cosine': candidate['arcface_cosine'],
                     'sface_cosine': float(reference @ descriptor) if reference is not None else None}
    return row


def summarize(rows, selection, output):
    stats = {}
    paired = [r for r in rows if all(r[name].get('sface_cosine') is not None for name in ('M3', 'M5_candidate'))]
    for name in ('M3', 'M5_candidate'):
        accepted = [r[name] for r in rows if r[name]['status'] == 'ok']
        hits = sum(c['correct_identity'] for c in accepted)
        assert all(c['arcface_cosine'] <= CAP for c in accepted)
        stats[name] = {'successful': len(accepted), 'identity_hits': hits, 'identity_rate': hits / len(rows),
                       'identity_rate_successful': hits / len(accepted),
                       'arcface_mean': mean(c['arcface_cosine'] for c in accepted),
                       'sface_mean': mean(r[name]['sface_cosine'] for r in paired),
                       'max_arcface': max(c['arcface_cosine'] for c in accepted)}
    base, best = stats['M3'], stats['M5_candidate']
    passed = (best['successful'] >= base['successful']
              and all(best[k] <= base[k] for k in ('identity_rate', 'identity_rate_successful', 'sface_mean')))
    changes = Counter((r['M3'].get('correct_identity', False),
                       r['M5_candidate'].get('correct_identity', False)) for r in rows)
    original_hits = sum(r['original_prediction'] == r['truth'] for r in rows)
    report = {'inputs': len(rows), 'identities': len({r['truth'] for r in rows}),
              'arcface_threshold': CAP, 'sface_common_reference_pairs': len(paired), 'original_identity_hits': original_hits,
              'original_identity_rate': original_hits / len(rows), 'methods': stats,
              'selection': selection, 'privacy_passed': passed,
              'identity_recognition_gained': changes[False, True], 'identity_recognition_lost': changes[True, False]}
    write_json(output / 'privacy.json', report)
    write_csv(output / 'privacy_per_sample.csv', [
        dict(file=r['file'], truth=r['truth'], original_prediction=r['original_prediction'],
             method=name, **r[name]) for r in rows for name in stats
    ])
    if selection['clear_development_gain'] and passed:
        config = read_json(ROOT / 'results/adaptive_m3/frozen_config.json')
        frozen = {'mode': 'm5_fer', 'baseline_config_sha256': sha256(ROOT / 'results/adaptive_m3/frozen_config.json'),
                  'baseline': config, 'choice': selection['selected'], 'ferplus_weight': 0.50, 'raf_weight': 0.50,
                  'mix_count': 4, 'repel': 0.25, 'arcface_cap': CAP}
        write_json(output / 'frozen_config.json', frozen)
    print(output / 'privacy.json', flush=True)


def main(args):
    selection = read_json(args.output / 'selection.json')
    choice = selection['selected']
    records = args.output / 'privacy_records'
    records.mkdir(exist_ok=True)
    if args.report:
        rows = [read_json(records / f'{i:03d}.json') for i in range(120)]
        if Counter(r['truth'] for r in rows).most_common()[-1][1] != 4 or len({r['truth'] for r in rows}) != 30:
            raise ValueError('Expected 30 Pins identities with four test images each')
        summarize(rows, selection, args.output)
        return
    metadata = {'selection_sha256': sha256(args.output / 'selection.json'), 'source': str(args.source.resolve()),
                'source_resolution': [48, 48], 'arcface_cap': CAP, 'classifier': 'frozen_pins_sface_centroids'}
    path = args.output / 'privacy_plan.json'
    if path.exists() and read_json(path) != metadata:
        raise ValueError('Existing identity results use a different development choice')
    if not path.exists():
        write_json(path, metadata)
    cv2.setNumThreads(1)
    os.environ.pop('FACE_USE_DML', None)
    bank = args.source / 'results/v2_pilot20/identity_bank.npz'
    runner = AdaptiveAnonymizer(ROOT, bank, args.threads, 'fer')
    with np.load(args.source / 'results/pins_gan/classifier.npz') as classifier:
        labels, centers = classifier['labels'], classifier['centroids']
    for index, (key, image, truth) in enumerate(samples(args.source, 'pins', 'final')):
        if index % args.shard_count != args.shard_index:
            continue
        destination = records / f'{index:03d}.json'
        if not destination.exists():
            write_json(destination, evaluate(runner, key, image, truth, choice, labels, centers))
        print(f'Cached Pins {index + 1}/120', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--shard-count', type=int, default=1)
    parser.add_argument('--shard-index', type=int, default=0)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--report', action='store_true')
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.shard_count:
        parser.error('--shard-index must be in [0, shard-count)')
    main(args)
