"""局部结构保留与扩展身份搜索：在双相似度约束下改进表情难例。"""

import numpy as np

from fer_fallback_policy import can_use_expansion


def render_expression_shading(prepared, strength):
    """在对齐空间保留眼鼻口局部低频明暗差，避免直接复制高频纹理。"""
    import cv2

    emitted = prepared.generated.astype(np.float32)
    original = prepared.crop.astype(np.float32)
    original_luma = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    emitted_luma = cv2.cvtColor(emitted, cv2.COLOR_BGR2GRAY)
    variation = cv2.GaussianBlur(original_luma - emitted_luma, (9, 9), 2.2)
    variation -= cv2.GaussianBlur(variation, (31, 31), 8.0)
    center = np.rint((prepared.points[2] + prepared.points[3:5].mean(axis=0)) / 2).astype(int)
    envelope = np.zeros((128, 128), np.float32)
    cv2.ellipse(envelope, tuple(center), (31, 26), 0, 0, 360, 1, -1)
    mask = np.maximum(cv2.GaussianBlur(envelope, (15, 15), 3), 0.65 * prepared.eyes)
    shifted = np.uint8(np.clip(emitted + (strength * mask * variation)[:, :, None], 0, 255))
    height, width = prepared.image.shape[:2]
    warped = cv2.warpAffine(shifted, prepared.inverse, (width, height))
    return np.uint8(np.clip(warped * prepared.mask + prepared.underlay, 0, 255))


def structure_search(runner, vit, image, face, key, expected, identity_limit, extended=False):
    """按候选规模分两级搜索，并维持同一身份阈值与表情目标。"""
    from adaptive import Candidate, usable_face

    arc = runner.swapper.embedding(image, face)
    sface = runner.evaluator.identity(image, face)
    _, original_distribution = runner.auxiliary.predict(image, face)
    blend_levels = ((0.35, 0.65), (0.5, 0.85), (0.75, 0.85), (0.9, 1.0))
    mixtures = range(3, 7)
    if extended:
        blend_levels = ((0.2, 0.95), (0.5, 0.75), (0.75, 0.4), (0.95, 0.9))
        mixtures = range(7, 13)
    window = []
    for index in mixtures:
        seed = f"{key}|expression-structure-{index}"
        pseudonym, _ = runner.swapper.pseudonym(arc, runner.bank, seed, k=4, repel=0.25)
        prepared = runner.swapper.prepare_swap(image, face, pseudonym)
        blends = [(eyes, mouth, prepared.render(eyes, mouth, 0.35)) for eyes, mouth in blend_levels]
        blends.append((0.0, 0.0, render_expression_shading(prepared, 0.9)))
        for eyes, mouth, candidate in blends:
            located = runner.evaluator.face(candidate)
            if not usable_face(located):
                continue
            similarity = float(arc @ runner.swapper.embedding(candidate, located))
            if not np.isfinite(similarity) or similarity > identity_limit:
                continue
            checked = float(sface @ runner.evaluator.identity(candidate, located))
            if not can_use_expansion(checked):
                continue
            _, candidate_distribution = runner.auxiliary.predict(candidate, located)
            score = float(np.square(original_distribution - candidate_distribution).sum())
            if np.isfinite(score):
                window.append(
                    Candidate(
                        candidate,
                        located,
                        eyes,
                        mouth,
                        index,
                        0.0,
                        score,
                        identity_cosine=similarity,
                    )
                )
    ranked = sorted(window, key=lambda c: (c.expression_distance, c.identity_cosine, c.mixture))
    for candidate in ranked[: 18 if extended else 12]:
        if vit.predict(candidate.image)[0] == expected:
            return candidate
    return None
