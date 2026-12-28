"""标准人脸匿名化：图片、目录与 ZIP 批量推理，输出 PNG 和任务清单。"""

import onnxruntime  # Windows: initialize ONNX Runtime before OpenCV.
import argparse
import csv
import json
import pathlib
import time
import zipfile

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
from evaluation_v2 import Evaluator, save
from swap_core import IdentitySwapper
from adaptive import AdaptiveAnonymizer, load_threshold


def main(a):
    source = pathlib.Path(a.input).resolve()
    destination = pathlib.Path(a.output).resolve()
    cv2.setNumThreads(1)
    model_root = pathlib.Path(a.model_root).resolve() if getattr(a, "model_root", None) else ROOT
    bank_path = (
        pathlib.Path(a.bank).resolve()
        if a.bank
        else model_root / "results/v2_pilot20/identity_bank.npz"
    )
    if not bank_path.exists():
        raise FileNotFoundError(
            f"Identity bank not found: {bank_path}. Prepare the asset described in the project README."
        )
    adaptive = None
    if a.profile == "adaptive":
        if not a.adaptive_config:
            raise ValueError("--profile adaptive requires --adaptive-config")
        config = json.loads(pathlib.Path(a.adaptive_config).read_text(encoding="utf-8"))
        threshold = load_threshold(a.adaptive_config, a.domain)
        raf_weight = float(config.get("fer_raf_weight", 0.0)) if a.domain == "fer" else 0.0
        if not 0 <= raf_weight <= 1:
            raise ValueError("fer_raf_weight must be in [0, 1]")
        adaptive = AdaptiveAnonymizer(model_root, bank_path, a.threads, a.domain)
    else:
        ev = Evaluator(model_root)
        sw = IdentitySwapper(model_root, a.threads)
        with np.load(bank_path) as bank_file:
            bank = bank_file["embeddings"]
    iszip = source.suffix.lower() == ".zip"
    z = zipfile.ZipFile(source) if iszip else None
    if iszip:
        items = sorted(
            n
            for n in z.namelist()
            if pathlib.Path(n).suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]
        )
    elif source.is_dir():
        items = [
            str(p)
            for p in sorted(source.rglob("*"))
            if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]
        ]
    else:
        items = [str(source)]
    if a.limit:
        items = items[: a.limit]
    seed_keys = None
    seed_map = getattr(a, "seed_map", None)
    if seed_map:
        seed_keys = json.loads(pathlib.Path(seed_map).read_text(encoding="utf-8"))
        if (
            not isinstance(seed_keys, dict)
            or set(seed_keys) != set(items)
            or any(not isinstance(key, str) or not key for key in seed_keys.values())
        ):
            raise ValueError("Seed map must contain one nonempty string for each requested input")
    directory = iszip or source.is_dir()
    rows = []
    if directory:
        destination.mkdir(parents=True, exist_ok=True)
    for i, name in enumerate(items):
        seed_key = seed_keys[name] if seed_keys is not None else name
        started = time.perf_counter()
        row = {"input": name, "status": "failed"}
        try:
            raw = np.frombuffer(z.read(name), np.uint8) if iszip else np.fromfile(name, np.uint8)
            img = cv2.imdecode(raw, 1)
            if img is None:
                raise ValueError("decode_failed")
            if adaptive:
                if a.domain == "fer":
                    img = cv2.resize(img, (256, 256), interpolation=cv2.INTER_CUBIC)
                anon, meta = adaptive.anonymize(
                    img, seed_key, threshold, config["mode"], a.mix_count, raf_weight=raf_weight
                )
            else:
                face = ev.face(img)
                if face is None:
                    raise ValueError("face_detection_failed")
                emb = sw.embedding(img, face)
                pseudo, meta = sw.pseudonym(emb, bank, seed_key, a.mix_count, repel=0.25)
                anon = sw.swap(
                    img,
                    face,
                    pseudo,
                    local_expression_alpha=0.35 if a.profile == "balanced" else 0.0,
                )
            meta["profile"] = a.profile
            if directory:
                rel = (
                    pathlib.PurePosixPath(name) if iszip else pathlib.Path(name).relative_to(source)
                )
                # ZIP paths are reduced to safe components within the output directory.
                parts = [p for p in rel.parts if p not in ["..", ".", "/", "\\"] and ":" not in p]
                out = destination.joinpath(*parts).with_suffix(".png")
                if not out.resolve().is_relative_to(destination.resolve()):
                    raise ValueError("unsafe_output_path")
            else:
                out = destination
            save(out, anon)
            row.update(status="ok", output=str(out), **meta)
        except Exception as e:
            row["reason"] = str(e)
        row["seconds"] = time.perf_counter() - started
        rows.append(row)
        if i % 10 == 0:
            print(i + 1, "/", len(items), row["status"], flush=True)
    log = destination / "run_log.csv" if directory else destination.parent / "run_log.csv"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, sorted(set().union(*(r.keys() for r in rows))))
        w.writeheader()
        w.writerows(rows)
    success = sum(r["status"] == "ok" for r in rows)
    print(
        json.dumps(
            {
                "requested": len(rows),
                "succeeded": success,
                "failed": len(rows) - success,
                "log": str(log),
            },
            indent=2,
        )
    )
    if not success:
        raise SystemExit(2)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--bank")
    p.add_argument("--model-root", help="External face_project model directory")
    p.add_argument("--mix-count", type=int, default=4)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--limit", type=int)
    p.add_argument("--profile", choices=["balanced", "privacy", "adaptive"], default="balanced")
    p.add_argument("--adaptive-config")
    p.add_argument("--domain", choices=["standard", "fer"], default="standard")
    p.add_argument("--seed-map", help="JSON mapping of input paths to deterministic seed keys")
    main(p.parse_args())
