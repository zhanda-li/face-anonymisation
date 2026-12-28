"""低分辨率人脸匿名化：单图、图像目录或 FER-2013 ZIP 的推理入口。"""

import argparse
import csv
import json
from pathlib import Path, PurePosixPath
import sys
from zipfile import ZipFile


POLICIES = ("m3", "shortlist4", "guarded", "protected", "structure", "extended")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def select_candidate(runner, vit, image, key, limit, policy):
    """按固定策略搜索，确保选图阶段只读原图预测和身份特征。"""
    from adaptive import usable_face
    from fer_top4_policy import shortlist, choose_with_vit
    from fer_fallback_policy import expanded_search, can_use_expansion
    from fer_structure_policy import structure_search

    if policy == "m3":
        return runner.anonymize(image, key, limit, "m3")

    face = runner.evaluator.face(image)
    if not usable_face(face):
        raise ValueError("Input face could not be detected")
    original_label = vit.predict(image)[0]
    candidates = shortlist(runner, image, face, key, limit, 4)
    best, selected_label, _ = choose_with_vit(vit, candidates, original_label)
    if best is None:
        raise ValueError("No candidate satisfied the ArcFace threshold")

    # 只在当前候选的 ViT 表情与原图不一致时才追加搜索。
    # 新生成的替换候选同时接受 ArcFace 与 SFace 相似度检查。
    accepted = False
    if (
        policy in ("guarded", "protected", "structure", "extended")
        and selected_label != original_label
    ):
        extra = expanded_search(runner, vit, image, face, key, original_label, limit)
        if extra is not None:
            source_vector = runner.evaluator.identity(image, face)
            output_vector = runner.evaluator.identity(extra.image, extra.face)
            accepted = can_use_expansion(float(source_vector @ output_vector))
        if not accepted and policy in ("protected", "structure", "extended"):
            extra = expanded_search(
                runner, vit, image, face, key, original_label, limit, protected=True
            )
            accepted = extra is not None
        if not accepted and policy in ("structure", "extended"):
            extra = structure_search(runner, vit, image, face, key, original_label, limit)
            accepted = extra is not None
        if not accepted and policy == "extended":
            extra = structure_search(
                runner, vit, image, face, key, original_label, limit, extended=True
            )
            accepted = extra is not None
        if accepted:
            best, selected_label = extra, original_label

    return best.image, {
        "eyes": best.eyes,
        "mouth": best.mouth,
        "identity_cosine": best.identity_cosine,
        "expression_distance": best.expression_distance,
        "candidates_checked_in_shortlist": len(candidates),
        "original_vit": original_label,
        "anonymous_vit": selected_label,
        "expanded_candidate_accepted": accepted,
    }


def relative_output(name):
    """拒绝 ZIP 中可能脱离输出目录的路径。"""
    parts = PurePosixPath(name.replace("\\", "/")).parts
    if not parts or any(part in (".", "..", "/") or ":" in part for part in parts):
        raise ValueError(f"Invalid relative input path: {name}")
    return Path(*parts).with_suffix(".png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1] / "m3")
    parser.add_argument("--sdk", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--seed-key", help="For a single archived image, pass its frozen archive path"
    )
    parser.add_argument("--policy", choices=POLICIES, default="extended")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.threads < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--threads and --limit must be positive")

    import onnxruntime  # Initialize the native DLL before importing OpenCV on Windows.
    import cv2
    import numpy as np

    sys.path.insert(0, str(args.project.resolve() / "v2"))
    from adaptive import AdaptiveAnonymizer, load_threshold
    from evaluation_v2 import save
    from vit_emotion import ViTEmotion

    cv2.setNumThreads(1)
    source, destination, sdk = args.input.resolve(), args.output.resolve(), args.sdk.resolve()
    is_archive = source.suffix.lower() == ".zip"
    batch = source.is_dir() or is_archive
    if not source.exists():
        parser.error(f"Input does not exist: {source}")
    if not batch and (destination == source or destination.suffix.lower() != ".png"):
        parser.error("Single-image --output must be a distinct PNG path")
    if batch and args.seed_key:
        parser.error("--seed-key applies to a single image")
    if source.is_dir() and destination.is_relative_to(source):
        parser.error("Batch output directory must be outside the input directory")

    bank = sdk / "results/v2_pilot20/identity_bank.npz"
    limit = load_threshold(args.project / "results/adaptive_m3/frozen_config.json", "fer")
    runner = AdaptiveAnonymizer(sdk, bank, args.threads, "fer")
    vit = ViTEmotion(sdk) if args.policy != "m3" else None
    archive = ZipFile(source) if is_archive else None
    rows = []
    try:
        if archive:
            names = sorted(
                name for name in archive.namelist() if Path(name).suffix.lower() in IMAGE_SUFFIXES
            )
        elif source.is_dir():
            names = [
                file.relative_to(source).as_posix()
                for file in sorted(source.rglob("*"))
                if file.is_file() and file.suffix.lower() in IMAGE_SUFFIXES
            ]
        else:
            names = [source.name]
        names = names[: args.limit]
        if not names:
            raise ValueError("No input images were found")
        if batch:
            targets = [destination / relative_output(name) for name in names]
            if len(set(targets)) != len(targets):
                raise ValueError("Two input images resolve to the same output PNG")
        else:
            targets = [destination]

        for name, output in zip(names, targets, strict=True):
            key = args.seed_key or name
            record = {
                "input": name,
                "policy": args.policy,
                "arcface_limit": limit,
                "status": "failed",
            }
            try:
                raw = (
                    archive.read(name)
                    if archive
                    else ((source / name).read_bytes() if source.is_dir() else source.read_bytes())
                )
                decoded = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                if decoded is None:
                    raise ValueError("Input could not be decoded")
                image = cv2.resize(decoded, (256, 256), interpolation=cv2.INTER_CUBIC)
                result, details = select_candidate(runner, vit, image, key, limit, args.policy)
                if (
                    not np.isfinite(details["identity_cosine"])
                    or details["identity_cosine"] > limit
                ):
                    raise ValueError("Selected candidate exceeded the identity threshold")
                save(output, result)
                record.update(status="ok", output=str(output), **details)
            except Exception as error:
                record["reason"] = str(error)
            rows.append(record)
    finally:
        if archive:
            archive.close()

    log = (destination if batch else destination.parent) / "run_log.csv"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, sorted(set().union(*(row.keys() for row in rows))))
        writer.writeheader()
        writer.writerows(rows)
    success = sum(row["status"] == "ok" for row in rows)
    print(
        json.dumps(
            {"requested": len(rows), "succeeded": success, "log": str(log)}, ensure_ascii=False
        )
    )
    if not success:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
