"""低分辨率难例的增强眼口融合、备用混合身份及二次约束搜索。"""

import numpy as np


STRONG_BLENDS = (
    (0.2, 0.85),
    (0.35, 0.85),
    (0.5, 0.85),
    (0.65, 0.85),
    (0.75, 0.65),
    (0.75, 0.85),
    (0.35, 1.0),
)
ALTERNATE_BLENDS = ((0.0, 0.0), (0.35, 0.35), (0.35, 0.65), (0.5, 0.65), (0.5, 0.85), (0.75, 0.85))
SFACE_REPLACEMENT_LIMIT = 0.363


def expanded_search(runner, vit, image, face, key, expected, limit, protected=False):
    """追加可行候选；protected 模式多使用一个备用身份并扩大复核窗口。"""
    from adaptive import Candidate, usable_face

    original_embedding = runner.swapper.embedding(image, face)
    _, original_probs = runner.auxiliary.predict(image, face)
    feasible = []
    mixtures = [(key, STRONG_BLENDS), (key + "|reserve-m3", ALTERNATE_BLENDS)]
    if protected:
        mixtures.append((key + "|reserve-m3-2", ALTERNATE_BLENDS))
    for index, (tag, blends) in enumerate(mixtures):
        identity, _ = runner.swapper.pseudonym(
            original_embedding, runner.bank, tag, k=4, repel=0.25
        )
        prepared = runner.swapper.prepare_swap(image, face, identity)
        for eyes, mouth in blends:
            output = prepared.render(eyes, mouth)
            detected = runner.evaluator.face(output)
            if not usable_face(detected):
                continue
            cos = float(original_embedding @ runner.swapper.embedding(output, detected))
            # 身份相似度上限优先于表达目标，拒绝非有限数值。
            if not np.isfinite(cos) or cos > limit:
                continue
            _, probs = runner.auxiliary.predict(output, detected)
            distance = float(np.square(original_probs - probs).sum())
            if np.isfinite(distance):
                feasible.append(
                    Candidate(
                        output, detected, eyes, mouth, index, 0.0, distance, identity_cosine=cos
                    )
                )
    ranked = sorted(
        feasible,
        key=lambda c: (c.expression_distance, c.identity_cosine, c.eyes + c.mouth, c.mixture),
    )
    source_sface = runner.evaluator.identity(image, face) if protected else None
    for candidate in ranked[: 12 if protected else 8]:
        if protected:
            output_sface = runner.evaluator.identity(candidate.image, candidate.face)
            if not can_use_expansion(float(source_sface @ output_sface)):
                continue
        if vit.predict(candidate.image)[0] == expected:
            return candidate
    return None


def can_use_expansion(source_sface_cosine):
    """新增替换候选的第二重身份约束。"""
    return np.isfinite(source_sface_cosine) and source_sface_cosine < SFACE_REPLACEMENT_LIMIT
