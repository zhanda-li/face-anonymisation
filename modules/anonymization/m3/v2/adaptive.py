"""Constrained inference-time search over identity mixtures and local blends."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from evaluation_v2 import Evaluator
from swap_core import ROOT, FERPlus, IdentitySwapper

BLENDS = (
    (0.0, 0.0),
    (0.35, 0.35),
    (0.0, 0.35),
    (0.0, 0.65),
    (0.2, 0.0),
    (0.2, 0.35),
    (0.2, 0.65),
    (0.5, 0.35),
    (0.5, 0.65),
)
BALANCED = (0.35, 0.35)


class Rejected(ValueError):
    pass


@dataclass
class Candidate:
    image: np.ndarray
    face: np.ndarray
    eyes: float
    mouth: float
    mixture: int
    beta: float
    expression_distance: float
    raf_distance: float | None = None
    identity_cosine: float | None = None


def usable_face(face):
    return (
        face is not None
        and np.isfinite(face).all()
        and min(face[2:4]) > 0
        and np.linalg.norm(face[4:6] - face[6:8]) > 1
        and np.linalg.norm(face[10:12] - face[12:14]) > 1
    )


def expression_score(candidate, raf_weight):
    if raf_weight == 0:
        return candidate.expression_distance
    return (1 - raf_weight) * candidate.expression_distance + raf_weight * candidate.raf_distance


def load_threshold(path, domain):
    settings = json.loads(Path(path).read_text(encoding="utf-8"))
    threshold = float(settings["identity_thresholds"][domain])
    if not 0 <= threshold <= 1:
        raise ValueError("Identity threshold must be in [0, 1]")
    return threshold


class AdaptiveAnonymizer:
    """按输入分辨率选择检测阈值，生成并筛选身份与表情候选。"""
    def __init__(self, root=ROOT, bank_path=None, threads=2, domain="standard"):
        self.swapper = IdentitySwapper(root, threads)
        self.evaluator = Evaluator(root, threshold=0.3 if domain == "fer" else 0.7)
        self.auxiliary = FERPlus(root)
        with np.load(bank_path or root / "results/v2_pilot20/identity_bank.npz") as bank_file:
            self.bank = bank_file["embeddings"]
        if (
            self.bank.ndim != 2
            or self.bank.shape[1] != 512
            or len(self.bank) < 4
            or not np.isfinite(self.bank).all()
        ):
            raise ValueError("Invalid identity bank")

    def proposals(self, image, face, source, key, mode, mix_count, include_raf=False):
        """复用同一生成脸，枚举眼口融合参数并计算表情分布距离。"""
        if mode not in ("m3", "m4"):
            raise ValueError("Unrecognized adaptive search mode")
        _, original_probs = self.auxiliary.predict(image, face)
        original_raf = self.evaluator.expression_probabilities(image, face) if include_raf else None
        mixtures = [(key, 0.0)]
        if mode == "m4":
            mixtures.extend((f"{key}|identity:{i}", beta) for i, beta in enumerate((1.0, 2.0), 1))
        for mixture, (mixture_key, beta) in enumerate(mixtures):
            identity, _ = self.swapper.pseudonym(
                source, self.bank, mixture_key, k=mix_count, repel=0.25, beta=beta
            )
            prepared = self.swapper.prepare_swap(image, face, identity)
            for eyes, mouth in BLENDS:
                result = prepared.render(eyes, mouth)
                detected = self.evaluator.face(result)
                if not usable_face(detected):
                    continue
                _, probs = self.auxiliary.predict(result, detected)
                distance = float(np.square(original_probs - probs).sum())
                if np.isfinite(distance):
                    raf_distance = None
                    if include_raf:
                        raf = self.evaluator.expression_probabilities(result, detected)
                        raf_distance = float(np.square(original_raf - raf).sum())
                    yield Candidate(
                        result, detected, eyes, mouth, mixture, beta, distance, raf_distance
                    )

    def select_policies(
        self, image, key, policies, mode="m3", mix_count=4, include_baseline=False, face=None
    ):
        """先按表情距离排序，随后依据身份相似度预算选择可行候选。"""
        policies = tuple(policies)
        if face is None:
            face = self.evaluator.face(image)
        if not usable_face(face):
            raise Rejected("source_failed")
        if any(not 0 <= weight <= 1 for _, weight in policies):
            raise ValueError("RAF weight must be in [0, 1]")

        source = self.swapper.embedding(image, face)
        score_raf = any(weight for _, weight in policies)
        options = list(self.proposals(image, face, source, key, mode, mix_count, score_raf))

        def identity_cosine(candidate):
            # 候选可能同时服务多个阈值配置，缓存已经计算的身份特征距离。
            if candidate.identity_cosine is None:
                candidate.identity_cosine = float(
                    source @ self.swapper.embedding(candidate.image, candidate.face)
                )
            return candidate.identity_cosine

        baseline = None
        if include_baseline:
            baseline = next(
                (
                    item
                    for item in options
                    if item.mixture == 0 and (item.eyes, item.mouth) == BALANCED
                ),
                None,
            )
            if baseline is not None and not np.isfinite(identity_cosine(baseline)):
                baseline = None

        selected = {}
        for limit, weight in policies:
            ordered = sorted(
                (score, index)
                for index, item in enumerate(options)
                if np.isfinite(score := expression_score(item, weight))
            )
            best = best_rank = None
            for score, index in ordered:
                if best_rank is not None and score > best_rank[0]:
                    break
                candidate = options[index]
                similarity = identity_cosine(candidate)
                if not np.isfinite(similarity) or similarity > limit:
                    continue
                ranking = (score, similarity, candidate.eyes + candidate.mouth, candidate.mixture)
                if best_rank is None or ranking < best_rank:
                    best, best_rank = candidate, ranking
            selected[limit, weight] = best
        return baseline, selected

    def select(
        self,
        image,
        key,
        thresholds,
        mode="m3",
        mix_count=4,
        include_baseline=False,
        face=None,
        raf_weight=0.0,
    ):
        policies = [(threshold, raf_weight) for threshold in thresholds]
        baseline, selected = self.select_policies(
            image, key, policies, mode, mix_count, include_baseline, face
        )
        return baseline, {threshold: selected[threshold, raf_weight] for threshold, _ in policies}

    def anonymize(self, image, key, threshold, mode="m3", mix_count=4, raf_weight=0.0):
        _, selected = self.select_policies(image, key, [(threshold, raf_weight)], mode, mix_count)
        best = selected[threshold, raf_weight]
        if best is None:
            raise Rejected("no_feasible_candidate")
        info = {
            field: getattr(best, field)
            for field in (
                "eyes",
                "mouth",
                "mixture",
                "beta",
                "identity_cosine",
                "expression_distance",
            )
        }
        if raf_weight:
            info.update(
                raf_weight=raf_weight,
                raf_distance=best.raf_distance,
                selection_distance=expression_score(best, raf_weight),
            )
        return best.image, info
