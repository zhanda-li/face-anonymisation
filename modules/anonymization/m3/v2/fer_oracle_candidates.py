"""Cache the fixed M3 candidate pool for the existing 140-image FER validation split."""

import argparse
import hashlib
import json
import math
import os
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import onnxruntime

from adaptive import AdaptiveAnonymizer, BLENDS, usable_face
from benchmark_adaptive import read_json
from benchmark_fer_scoring import validation_samples
from evaluation_v2 import save
from swap_core import ROOT
from vit_emotion import ViTEmotion

MODELS = (
    'arcface_w600k_r50.onnx', 'inswapper_128.onnx', 'inswapper_128.emap.npy',
    'yunet.onnx', 'sface.onnx', 'expression.onnx', 'emotion_ferplus.onnx',
    'vit_fer2013.onnx', 'vit_config.json', 'vit_preprocessor_config.json',
)


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, data):
    temp = path.with_suffix(f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temp.replace(path)


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


def cache_seed(key):
    return int.from_bytes(hashlib.sha256(key.encode('utf-8')).digest()[:8], 'little')


def prior_evaluation(prior, candidate):
    for previous in prior['methods'].values():
        if previous['status'] != 'ok' or (previous['eyes'], previous['mouth']) != (candidate['eyes'], candidate['mouth']):
            continue
        keys = ('arcface_cosine', 'ferplus_distance', 'raf_distance')
        if all(math.isclose(previous[k], candidate[k], abs_tol=1e-7, rel_tol=1e-6) for k in keys):
            return previous
    return None


def collect_candidates(runner, vit, output, index, image, key, truth, threshold, prior):
    evaluator = runner.evaluator
    original_label = vit.predict(image)[0]
    previous_label = (prior['original'] or {}).get('vit')
    if original_label != previous_label:
        raise ValueError(f'Original ViT prediction changed for {key}')
    row = {'index': index, 'file': key, 'truth': truth, 'original_vit': original_label,
           'source_status': 'ok', 'seed': cache_seed(key), 'candidates': []}
    face = evaluator.face(image)
    if not usable_face(face):
        row['source_status'] = 'source_failed'
        return row

    source_arc = runner.swapper.embedding(image, face)
    identity, _ = runner.swapper.pseudonym(source_arc, runner.bank, key, k=4, repel=0.25)
    source_sface = evaluator.identity(image, face)
    _, source_ferplus = runner.auxiliary.predict(image, face)
    source_raf = evaluator.expression_probabilities(image, face)

    prepared = None
    for candidate_id, (eyes, mouth) in enumerate(BLENDS):
        relative = Path('candidates') / f'{index:03d}' / f'{candidate_id:02d}.png'
        path = output / relative
        if path.exists():
            anonymous = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if anonymous is None or anonymous.shape != image.shape:
                raise ValueError(f'Invalid cached candidate {path}')
        else:
            if prepared is None:
                prepared = runner.swapper.prepare_swap(image, face, identity)
            anonymous = prepared.render(eyes, mouth)
            temp = path.with_name(path.stem + '.tmp.png')
            save(temp, anonymous)
            temp.replace(path)
        candidate = {'candidate_id': candidate_id, 'eyes': eyes, 'mouth': mouth,
                     'image': relative.as_posix(), 'status': 'output_detection_failed'}
        row['candidates'].append(candidate)
        detected = evaluator.face(anonymous)
        if not usable_face(detected):
            continue
        similarity = float(source_arc @ runner.swapper.embedding(anonymous, detected))
        if not math.isfinite(similarity):
            candidate['status'] = 'invalid_identity_score'
            continue
        candidate['arcface_cosine'] = similarity
        if similarity > threshold:
            candidate['status'] = 'above_arcface_cap'
            continue

        _, ferplus = runner.auxiliary.predict(anonymous, detected)
        raf = evaluator.expression_probabilities(anonymous, detected)
        candidate['ferplus_distance'] = float(np.square(source_ferplus - ferplus).sum())
        candidate['raf_distance'] = float(np.square(source_raf - raf).sum())
        if not all(math.isfinite(candidate[k]) for k in ('ferplus_distance', 'raf_distance')):
            raise ValueError(f'Nonfinite ranking score for feasible candidate {key} {candidate_id}')
        existing = prior_evaluation(prior, candidate)
        if existing is None:
            candidate['vit'] = vit.predict(anonymous)[0]
            candidate['sface_cosine'] = float(source_sface @ evaluator.identity(anonymous, detected))
        else:
            candidate['vit'] = existing['vit']
            candidate['sface_cosine'] = existing['sface_cosine']
        candidate.update(status='feasible', evaluation='prior_validation' if existing else 'fresh')
    return row


def main(args):
    args.output.mkdir(parents=True, exist_ok=True)
    config = read_json(args.config)
    threshold = float(config['identity_thresholds']['fer'])
    if config['mode'] != 'm3' or config.get('fer_raf_weight', 0) != 0 or threshold != 0.25:
        raise ValueError('Expected the existing M3 FER configuration with ArcFace cap 0.25')

    file = args.prior / 'validation_per_image.jsonl'
    previous = load_jsonl(file)
    expected_counts = dict.fromkeys(ViTEmotion.names, 20)
    if len({r['file'] for r in previous}) != 140 or Counter(r['truth'] for r in previous) != expected_counts:
        raise ValueError('Prior cache must consist of the 140 existing FER validation images')
    prior_run = read_json(args.prior / 'validation_run.json')
    if (prior_run['source'], prior_run['threshold'], prior_run['weights']) != (
        str(args.source.resolve()), threshold, [0.0, 1.0]
    ):
        raise ValueError('Prior scoring cache uses a different setup')

    items = list(validation_samples(args.source))
    if [(key, label) for key, _, label in items] != [(r['file'], r['truth']) for r in previous]:
        raise ValueError('Validation sample order or labels changed')
    if any(image is None for _, image, _ in items):
        raise ValueError('A validation image could not be decoded')

    bank = args.source / 'results/v2_pilot20/identity_bank.npz'
    protocol = {
        'version': 1, 'dataset': 'existing_140_fer_validation', 'source': str(args.source.resolve()),
        'threshold': threshold, 'mode': 'm3', 'mix_count': 4, 'repel': 0.25,
        'blend_strengths': [list(pair) for pair in BLENDS], 'threads': args.threads,
        'opencv': cv2.__version__, 'onnxruntime': onnxruntime.__version__,
        'numpy': np.__version__, 'config_sha256': sha256(args.config),
        'model_sha256': {name: sha256(ROOT / 'models' / name) for name in MODELS},
        'bank_sha256': sha256(bank), 'prior_cache_sha256': sha256(file),
        'inputs': [{'file': key, 'truth': label, 'seed': cache_seed(key),
                    'resized_pixels_sha256': hashlib.sha256(image.tobytes()).hexdigest()}
                   for key, image, label in items],
    }
    there = args.output / 'protocol.json'
    if there.exists():
        if read_json(there) != protocol:
            raise ValueError('Output folder belongs to a different experiment')
    else:
        write_json(there, protocol)

    cv2.setNumThreads(1)
    os.environ.pop('FACE_USE_DML', None)
    runner = AdaptiveAnonymizer(ROOT, bank, args.threads, 'fer')
    vit = ViTEmotion(ROOT)
    records = args.output / 'records'
    records.mkdir(exist_ok=True)
    for index in range(args.shard_index, len(items), args.shard_count):
        key, image, label = items[index]
        destination = records / f'{index:03d}.json'
        if not destination.exists():
            row = collect_candidates(runner, vit, args.output, index, image, key, label,
                                     threshold, previous[index])
            write_json(destination, row)
        print(f'Cached sample {index + 1}/140', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--prior', type=Path, default=ROOT / 'results/fer_scoring')
    parser.add_argument('--config', type=Path, default=ROOT / 'results/adaptive_m3/frozen_config.json')
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--shard-count', type=int, default=1)
    parser.add_argument('--shard-index', type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.shard_count:
        parser.error('--shard-index must be in [0, shard-count)')
    main(args)
