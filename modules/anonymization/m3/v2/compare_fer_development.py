"""Compare M3 and M4 on the same FER development images and privacy threshold."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean

from benchmark_adaptive import metrics, read_json
from vit_emotion import ViTEmotion


def read_run(root, mode):
    path = root / 'dev_fer'
    run = read_json(path / 'run.json')
    if (run['mode'], run['dataset'], run['split']) != (mode, 'fer', 'dev'):
        raise ValueError(f'Expected a {mode} FER development run at {path}')
    rows = [json.loads(line) for line in (path / 'per_image.jsonl').read_text().splitlines()]
    by_file = {row['file']: row for row in rows}
    counts = Counter(row['truth'] for row in rows)
    if len(by_file) != len(rows) or any(
        label not in ViTEmotion.names or count > 10 for label, count in counts.items()
    ):
        raise ValueError(f'Invalid FER development checkpoint at {path}')
    return run, by_file


def paired_transitions(pairs, success):
    counts = Counter((success(a), success(b)) for a, b in pairs)
    return {'gained': counts[False, True], 'lost': counts[True, False]}


def compare(reference, candidate, per_class=10):
    threshold = read_json(reference / 'frozen_config.json')['identity_thresholds']['fer']
    method = f'{threshold:.2f}'
    runs = {mode: read_run(path, mode) for mode, path in (('m3', reference), ('m4', candidate))}
    reference_run, reference_rows = runs['m3']
    candidate_run, candidate_rows = runs['m4']
    if reference_run['source'] != candidate_run['source'] or not candidate_rows.keys() <= reference_rows.keys():
        raise ValueError('Development inputs differ between runs')
    if any(threshold not in run['thresholds'] for run, _ in runs.values()):
        raise ValueError('Both runs must include the frozen FER threshold')

    selected = {}
    counts = Counter()
    for file, row in candidate_rows.items():
        label = row['truth']
        if counts[label] < per_class:
            selected[file] = row
            counts[label] += 1
    if counts != dict.fromkeys(ViTEmotion.names, per_class):
        raise ValueError(f'Comparison requires {per_class} processed images in each class')
    pairs = [(reference_rows[file], row) for file, row in selected.items()]
    improved_distance = 0
    for a, b in pairs:
        if a['truth'] != b['truth'] or a['original'] != b['original']:
            raise ValueError(f'Source labels or predictions differ for {a["file"]}')
        before, after = a['methods'][method], b['methods'][method]
        if before['status'] == 'ok':
            if after['status'] != 'ok' or after['distance'] > before['distance'] + 1e-7:
                raise ValueError(f'M4 must retain the feasible M3 candidates for {a["file"]}')
            improved_distance += after['distance'] < before['distance'] - 1e-7

    def consistent(row):
        anon = row['methods'][method]
        return anon['status'] == 'ok' and anon['vit'] == row['original']['vit']

    def correct(row):
        anon = row['methods'][method]
        return anon['status'] == 'ok' and anon['vit'] == ViTEmotion.names.index(row['truth'])

    result = {'threshold': threshold, 'data_split': 'fer_development', 'per_class': per_class,
              'lower_ferplus_distance': improved_distance}
    for mode, records in (('m3', [a for a, _ in pairs]), ('m4', [b for _, b in pairs])):
        result[mode] = metrics(records, 'fer', method)
        result[mode]['mean_seconds'] = mean(row.get('seconds', 0) for row in records)
        result[mode]['selected_mixtures'] = dict(Counter(
            row['methods'][method]['mixture'] for row in records
            if row['methods'][method]['status'] == 'ok'))
    result['vit_consistency_transitions'] = paired_transitions(pairs, consistent)
    result['label_correctness_transitions'] = paired_transitions(pairs, correct)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--per-class', type=int, choices=range(1, 11), default=10)
    options = parser.parse_args()
    result = compare(options.reference, options.candidate, options.per_class)
    filename = 'paired_fer_development' if options.per_class == 10 else f'paired_fer_dev_{options.per_class}_per_class'
    destination = options.candidate / f'{filename}.json'
    destination.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(destination)
