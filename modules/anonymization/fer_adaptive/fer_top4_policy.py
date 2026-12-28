"""按 FERPlus 分布距离排序，保留满足身份上限的前四个候选。"""

import numpy as np


def shortlist(runner, image, face, key, identity_limit, count=4):
    """先按表情距离排序，再以 ArcFace 相似度筛选并保留可行候选。"""
    source = runner.swapper.embedding(image, face)
    generated = runner.proposals(image, face, source, key, mode="m3", mix_count=4)
    ranked = sorted(generated, key=lambda candidate: candidate.expression_distance)
    feasible = []
    for candidate in ranked:
        if (
            len(feasible) >= count
            and candidate.expression_distance > feasible[-1].expression_distance
        ):
            break
        similarity = float(source @ runner.swapper.embedding(candidate.image, candidate.face))
        if np.isfinite(similarity) and similarity <= identity_limit:
            candidate.identity_cosine = similarity
            feasible.append(candidate)
            feasible.sort(
                key=lambda c: (
                    c.expression_distance,
                    c.identity_cosine,
                    c.eyes + c.mouth,
                    c.mixture,
                )
            )
            if len(feasible) > count:
                feasible.pop()
    return feasible


def choose_with_vit(vit, candidates, original_label):
    """冻结 ViT 只用于比较预测类别；找不到匹配时使用首位候选。"""
    if not candidates:
        return None, None, None
    baseline_prediction = vit.predict(candidates[0].image)[0]
    if baseline_prediction == original_label:
        return candidates[0], baseline_prediction, baseline_prediction
    for candidate in candidates[1:]:
        predicted = vit.predict(candidate.image)[0]
        if predicted == original_label:
            return candidate, predicted, baseline_prediction
    return candidates[0], baseline_prediction, baseline_prediction
