"""Evaluate fixed candidate records without loading models or running InSwapper."""

import argparse
import csv
from collections import Counter
from pathlib import Path
from statistics import mean, median

from benchmark_adaptive import metrics, read_json
from fer_oracle_candidates import load_jsonl, sha256, write_json
from swap_core import ROOT
from vit_emotion import ViTEmotion

POLICIES = {
    'M3_FERPlus': (1.0, 0.0),
    'RAF_only': (0.0, 1.0),
    'joint_75_25': (0.75, 0.25),
    'joint_50_50': (0.50, 0.50),
    'joint_25_75': (0.25, 0.75),
}
LABELS = {
    'M3_FERPlus': 'M3（FERPlus）', 'RAF_only': '纯 RAF',
    'joint_75_25': 'FERPlus:RAF 0.75:0.25',
    'joint_50_50': 'FERPlus:RAF 0.50:0.50',
    'joint_25_75': 'FERPlus:RAF 0.25:0.75',
    'oracle': 'Oracle 两项独立上限',
}
CLASSES = ViTEmotion.names


def write_csv(path, rows):
    fields = list(dict.fromkeys(field for row in rows for field in row))
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def rank_candidates(candidates):
    feasible = [c for c in candidates if c['status'] == 'feasible']
    if not feasible:
        return dict.fromkeys(POLICIES)
    for field in ('ferplus_distance', 'raf_distance'):
        low = min(c[field] for c in feasible)
        high = max(c[field] for c in feasible)
        for c in feasible:
            c[f'{field}_normalized'] = (c[field] - low) / (high - low) if high > low else 0.0
    for c in feasible:
        c['M3_FERPlus_score'] = c['ferplus_distance']
        c['RAF_only_score'] = c['raf_distance']
        for policy in ('joint_75_25', 'joint_50_50', 'joint_25_75'):
            a, b = POLICIES[policy]
            c[f'{policy}_score'] = a * c['ferplus_distance_normalized'] + b * c['raf_distance_normalized']
    return {policy: min(feasible, key=lambda c: (
        c[f'{policy}_score'], c['arcface_cosine'], c['eyes'] + c['mouth'], c['candidate_id']
    )) for policy in POLICIES}


def output_status(row, candidate):
    if candidate is not None:
        return 'ok'
    return 'source_failed' if row['source_status'] != 'ok' else 'no_feasible_candidate'


def validate_reference(prior, selections, row):
    if (prior['original'] or {}).get('vit') != row['original_vit']:
        raise ValueError(f'Original prediction differs for {row["file"]}')
    for name, method in (('M3_FERPlus', '0.00'), ('RAF_only', '1.00')):
        picked = selections[name]
        previous = prior['methods'][method]
        if output_status(row, picked) != previous['status']:
            raise ValueError(f'{name} status differs from prior results for {row["file"]}')
        if picked is not None and any(picked[k] != previous[k] for k in ('vit', 'eyes', 'mouth')):
            raise ValueError(f'{name} choice differs from prior results for {row["file"]}')


def classify_row(row, selections, threshold):
    candidates = row['candidates']
    feasible = [c for c in candidates if c['status'] == 'feasible']
    scored = [c for c in candidates if c.get('arcface_cosine') is not None]
    passed = [c for c in scored if c['arcface_cosine'] <= threshold]
    if len(passed) != len(feasible):
        raise ValueError(f'Feasibility and ArcFace scores disagree for {row["file"]}')
    truth = CLASSES.index(row['truth'])
    identity = ['index', 'file', 'truth', 'source_status', 'seed']
    sample = {k: row[k] for k in identity}
    sample.update(original_vit=CLASSES[row['original_vit']], generated=len(candidates),
                  identity_scored=len(scored), privacy_passed=len(passed), feasible=len(feasible))
    for key, expected in (('consistency', row['original_vit']), ('accuracy', truth)):
        witnesses = [c['candidate_id'] for c in feasible if c['vit'] == expected]
        sample[f'oracle_{key}_hit'] = int(bool(witnesses))
        sample[f'oracle_{key}_witnesses'] = '|'.join(map(str, witnesses))

    detail = []
    result = {'file': row['file'], 'truth': row['truth'], 'original': {'vit': row['original_vit']}, 'methods': {}}
    for c in candidates:
        entry = {**{k: row[k] for k in identity}, **c}
        if 'vit' in c:
            entry.update(vit_label=CLASSES[c['vit']], consistent=int(c['vit'] == row['original_vit']),
                         correct=int(c['vit'] == truth))
        detail.append(entry)
    for policy, candidate in selections.items():
        status = output_status(row, candidate)
        sample[f'{policy}_status'] = status
        result['methods'][policy] = {'status': status}
        if candidate is None:
            continue
        result['methods'][policy].update(candidate)
        result['methods'][policy]['status'] = status
        sample.update({
            f'{policy}_candidate': candidate['candidate_id'],
            f'{policy}_image': candidate['image'],
            f'{policy}_eyes': candidate['eyes'],
            f'{policy}_mouth': candidate['mouth'],
            f'{policy}_vit': CLASSES[candidate['vit']],
            f'{policy}_consistent': int(candidate['vit'] == row['original_vit']),
            f'{policy}_correct': int(candidate['vit'] == truth),
            f'{policy}_ranking_score': candidate[f'{policy}_score'],
            f'{policy}_arcface_cosine': candidate['arcface_cosine'],
            f'{policy}_sface_cosine': candidate['sface_cosine'],
        })
    return sample, detail, result


def summaries(samples, details, predicted, threshold):
    counts = [r['feasible'] for r in samples]
    total = len(samples)
    statuses = Counter(r['status'] for r in details)
    scored = sum(r['identity_scored'] for r in samples)
    passed = sum(counts)
    privacy = {
        'generated_candidates': len(details), 'identity_scored_candidates': scored,
        'feasible_candidates': passed, 'pass_rate_of_generated_candidates': passed / len(details),
        'pass_rate_of_identity_scored_candidates': passed / scored,
        'samples_with_feasible_candidate': sum(n > 0 for n in counts),
        'samples_without_feasible_candidate': sum(n == 0 for n in counts),
        'source_failed_samples': sum(r['source_status'] != 'ok' for r in samples),
        'detected_sources_without_feasible_candidate': sum(r['source_status'] == 'ok' and r['feasible'] == 0 for r in samples),
        'feasible_candidate_counts_by_sample': dict(sorted(Counter(counts).items())),
        'minimum_feasible_candidates': min(counts), 'median_feasible_candidates': median(counts),
        'maximum_feasible_candidates': max(counts), 'mean_feasible_candidates': mean(counts),
        'status_counts': dict(statuses),
        'feasible_evaluations_reused': sum(r.get('evaluation') == 'prior_validation' for r in details),
        'feasible_evaluations_fresh': sum(r.get('evaluation') == 'fresh' for r in details),
    }
    comparison = []
    per_class = []
    confusion = []
    for policy, (ferplus_weight, raf_weight) in POLICIES.items():
        stats = metrics(predicted, 'fer', policy)
        chosen = [r['methods'][policy] for r in predicted if r['methods'][policy]['status'] == 'ok']
        chosen_pass = sum(c['arcface_cosine'] <= threshold for c in chosen)
        if chosen_pass != len(chosen):
            raise ValueError(f'{policy} selected a candidate above the ArcFace cap')
        comparison.append({
            'method': policy, 'method_label': LABELS[policy], 'ferplus_weight': ferplus_weight,
            'raf_weight': raf_weight, 'inputs': total, 'successful_outputs': len(chosen),
            'coverage': len(chosen) / total, 'vit_ecr': stats['vit_ecr'], 'accuracy': stats['accuracy'],
            'macro_f1': stats['macro_f1'], 'mean_arcface_cosine': mean(c['arcface_cosine'] for c in chosen),
            'mean_sface_cosine': mean(c['sface_cosine'] for c in chosen),
            'candidate_privacy_pass_rate': privacy['pass_rate_of_generated_candidates'],
            'selected_privacy_pass_rate': chosen_pass / len(chosen),
        })
        for label in CLASSES:
            subset = [r for r in samples if r['truth'] == label]
            result = stats['per_class'][label]
            consistent = sum(r.get(f'{policy}_consistent', 0) for r in subset)
            actual_predicted = sum(c['vit'] == CLASSES.index(label) for c in chosen)
            per_class.append({'method': policy, 'label': label, 'inputs': len(subset),
                              'successful_outputs': sum(r[f'{policy}_status'] == 'ok' for r in subset),
                              'consistent': consistent, 'vit_ecr': consistent / len(subset),
                              'correct': result['correct'], 'accuracy': result['accuracy'],
                              'precision': result['correct'] / actual_predicted if actual_predicted else 0.0,
                              'recall': result['accuracy'], 'f1': result['f1']})
            counts_by_prediction = Counter(r.get(f'{policy}_vit', 'no_output') for r in subset)
            confusion.extend({'method': policy, 'truth': label, 'prediction': c,
                              'count': counts_by_prediction[c]} for c in (*CLASSES, 'no_output'))

    oracle = {'method': 'oracle', 'method_label': LABELS['oracle'], 'inputs': total,
              'samples_with_feasible_candidate': privacy['samples_with_feasible_candidate'],
              'vit_ecr': mean(r['oracle_consistency_hit'] for r in samples),
              'accuracy': mean(r['oracle_accuracy_hit'] for r in samples),
              'candidate_privacy_pass_rate': privacy['pass_rate_of_generated_candidates']}
    comparison.append(oracle)
    for label in CLASSES:
        subset = [r for r in samples if r['truth'] == label]
        per_class.append({'method': 'oracle', 'label': label, 'inputs': len(subset),
                          'samples_with_feasible_candidate': sum(r['feasible'] > 0 for r in subset),
                          'consistent': sum(r['oracle_consistency_hit'] for r in subset),
                          'vit_ecr': mean(r['oracle_consistency_hit'] for r in subset),
                          'correct': sum(r['oracle_accuracy_hit'] for r in subset),
                          'accuracy': mean(r['oracle_accuracy_hit'] for r in subset)})
    return comparison, per_class, confusion, privacy


def markdown(comparison, privacy, per_class):
    lines = [
        '# FER-2013 Oracle 与联合排序', '',
        '使用原 140 张验证图，每类 20 张。固定 M3 身份生成、九组眼口融合、文件种子及 ArcFace 余弦阈值 0.25。',
        '在每张原图的同一批可行候选内，对 FERPlus 和 RAF 的概率平方距离分别做 min-max 归一化，距离越小越优。零极差的指标记为 0。',
        '单模型对照使用原始距离。联合排序以归一化距离加权，平分时按 ArcFace 相似度、回融系数之和、候选编号依次比较。ViT 独立评价。',
        '', '| 方法 | ViT 一致率 | 真实标签准确率 | Macro-F1 | ArcFace 均值 | SFace 均值 | 所选隐私通过率 | 成功输出 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ]

    def pct(v):
        return f'{v:.2%}' if v is not None else '—'

    def value(v):
        return f'{v:.4f}' if v is not None else '—'

    for row in comparison:
        cells = [row['method_label'], pct(row['vit_ecr']), pct(row['accuracy']), value(row.get('macro_f1')),
                 value(row.get('mean_arcface_cosine')), value(row.get('mean_sface_cosine')),
                 pct(row.get('selected_privacy_pass_rate')),
                 f'{row["successful_outputs"]}/{row["inputs"]}' if 'successful_outputs' in row else '—']
        lines.append('| ' + ' | '.join(cells) + ' |')
    lines.extend(['', 'Oracle 的一致率及准确率按各自目标独立取上限。无可行候选的原图计入两项目标分母。', '',
                  f'共生成 {privacy["generated_candidates"]} 张候选，其中 {privacy["feasible_candidates"]} 张通过 ArcFace 阈值。'
                  f'通过率按全部已生成候选计为 {pct(privacy["pass_rate_of_generated_candidates"])}，'
                  f'按具备有效身份分数的候选计为 {pct(privacy["pass_rate_of_identity_scored_candidates"])}。'
                  f'{privacy["samples_without_feasible_candidate"]} 张原图无可行候选，其中 '
                  f'{privacy["source_failed_samples"]} 张源图检测失败。', '',
                  '| 方法 | angry | disgust | fear | happy | neutral | sad | surprise |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|'])
    for row in comparison:
        cells = [row['method_label']] + [f'{c["correct"]}/{c["inputs"]}' for c in per_class if c['method'] == row['method']]
        lines.append('| ' + ' | '.join(cells) + ' |')
    base, oracle = comparison[0], comparison[-1]
    lines.extend(['', f'相对 M3，候选池的 Oracle 一致率和准确率空间分别为 '
                  f'{100 * (oracle["vit_ecr"] - base["vit_ecr"]):.2f} 和 '
                  f'{100 * (oracle["accuracy"] - base["accuracy"]):.2f} 个百分点。'])
    for row in comparison[2:5]:
        lines.append(f'{row["method_label"]} 相对 M3 的一致率变化为 '
                     f'{100 * (row["vit_ecr"] - base["vit_ecr"]):+.2f} 个百分点，准确率变化为 '
                     f'{100 * (row["accuracy"] - base["accuracy"]):+.2f} 个百分点。')
    return '\n'.join(lines) + '\n'


def main(args):
    protocol = read_json(args.output / 'protocol.json')
    prior_file = args.prior / 'validation_per_image.jsonl'
    if sha256(prior_file) != protocol['prior_cache_sha256']:
        raise ValueError('Prior scoring cache changed after candidate generation')
    prior = load_jsonl(prior_file)
    if len(prior) != 140 or len(protocol['inputs']) != 140:
        raise ValueError('Expected 140 validation images')
    threshold = protocol['threshold']
    samples, details, predicted = [], [], []
    for i, reference in enumerate(prior):
        row = read_json(args.output / 'records' / f'{i:03d}.json')
        expected = protocol['inputs'][i]
        if row['index'] != i or any(row[key] != expected[key] for key in ('file', 'truth', 'seed')):
            raise ValueError(f'Candidate cache differs from manifest at index {i}')
        expected_count = len(protocol['blend_strengths']) if row['source_status'] == 'ok' else 0
        if len(row['candidates']) != expected_count:
            raise ValueError(f'Missing candidates for {row["file"]}')
        for index, item in enumerate(row['candidates']):
            assert item['candidate_id'] == index and [item['eyes'], item['mouth']] == protocol['blend_strengths'][index]
            if not (args.output / item['image']).is_file():
                raise ValueError(f'Missing cached candidate image {item["image"]}')
        selected = rank_candidates(row['candidates'])
        validate_reference(reference, selected, row)
        sample, detail, predictions = classify_row(row, selected, threshold)
        samples.append(sample)
        details.extend(detail)
        predicted.append(predictions)

    comparison, per_class, confusion, privacy = summaries(samples, details, predicted, threshold)
    write_csv(args.output / 'comparison.csv', comparison)
    write_csv(args.output / 'per_sample.csv', samples)
    write_csv(args.output / 'per_candidate.csv', details)
    write_csv(args.output / 'per_class.csv', per_class)
    write_csv(args.output / 'confusion.csv', confusion)
    write_json(args.output / 'summary.json', {'comparison': comparison, 'candidate_statistics': privacy})
    (args.output / 'report.md').write_text(markdown(comparison, privacy, per_class), encoding='utf-8')
    print(args.output / 'report.md')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--prior', type=Path, default=ROOT / 'results/fer_scoring')
    main(parser.parse_args())
