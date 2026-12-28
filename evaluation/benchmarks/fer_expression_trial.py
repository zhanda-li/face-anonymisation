"""Pre-register and test the FERPlus/ViT shortlist on a fresh FER cohort."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import csv
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from zipfile import ZipFile

from prepare_m3 import PROJECT, CODE, FER, SOURCE, WORK


STAGE = os.environ.get("FER_M3_STAGE", "utility")
CONFIRM = STAGE == "confirmation"
HISTORICAL = STAGE == "historical"
EXPAND = CONFIRM or HISTORICAL
OUTPUT = (
    WORK
    / {
        "utility": "fer_utility",
        "confirmation": "fer_confirmation",
        "historical": "fer_historical",
    }[STAGE]
)
LABELS = ("angry", "disgust", "fear", "happy", "neutral", "sad", "surprise")
SEED = "fer-confirmation-next-block" if CONFIRM else "frozen-fer-benchmark-20261219"
PER_CLASS = 20
SHARDS = int(os.environ.get("FER_M3_SHARDS", "3"))
CAP = 0.25


def read_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def prepare():
    import numpy as np
    from PIL import Image
    from fer_similarity import POPCOUNT, features

    OUTPUT.mkdir(exist_ok=True)
    plan = {
        "cohort": "FER-2013 PublicTest and PrivateTest JPEGs",
        "target_per_class": PER_CLASS,
        "short_class_policy": "Use every clean sample up to that limit",
        "seed": SEED,
        "arcface_cap": CAP,
        "candidate_count": 4,
        "method": "M3 FERPlus distance, ViT match within top four",
        "selection_seen_prior_cohort": "Archived FER Oracle 140 development records",
        "external_reference_metrics": ["FER label accuracy", "RAF consistency", "SFace cosine"],
        "prior_exclusions": "Both previously used 350-entry manifests, official train duplicates and strict near duplicates",
    }
    if CONFIRM:
        plan.update(
            candidate_count="M3 four-candidate shortlist followed by expanded search for unmatched inputs",
            prior_exclusions=plan["prior_exclusions"] + "; initial 125-image trial",
        )
    target = OUTPUT / "holdout.json"
    if target.exists():
        previous = json.loads(target.read_text(encoding="utf-8"))
        if previous["protocol"] != plan:
            raise ValueError("An existing cohort uses a different frozen protocol")
        print("Frozen holdout is already prepared", flush=True)
        return
    previous = {
        row["archive_path"]
        for name in ("fer2013_test_manifest.json", "fer2013_holdout_manifest.json")
        for row in json.loads((SOURCE / "data" / name).read_text(encoding="utf-8"))
    }
    if CONFIRM:
        initial = json.loads((WORK / "fer_utility/holdout.json").read_text(encoding="utf-8"))
        previous.update(row["file"] for row in initial["samples"])
    chosen = []
    sizes = Counter()
    exact = set()
    masks, vectors = [], []
    with ZipFile(FER) as archive:

        def pixel_digest(image):
            return hashlib.sha256(image.convert("L").tobytes()).digest()

        references = set(archive.namelist())
        candidates = defaultdict(list)
        for name in sorted(references):
            if name.endswith(".jpg") and (name.startswith("train/") or name in previous):
                with Image.open(BytesIO(archive.read(name))) as image:
                    exact.add(pixel_digest(image))
                    mask, vec = features(image)
                    masks.append(mask)
                    vectors.append(vec)
            elif name.endswith(".jpg") and name.startswith("test/"):
                candidates[name.split("/")[1]].append(name)
        masks = np.stack(masks)
        vectors = np.stack(vectors)
        selected_features = []

        def near(im):
            for probe in (im, im.transpose(getattr(Image, "Transpose", Image).FLIP_LEFT_RIGHT)):
                mask, vec = features(probe)
                possible = np.flatnonzero(POPCOUNT[mask ^ masks].sum(axis=1) <= 8)
                if np.any(vectors[possible] @ vec >= 0.97):
                    return True
                for prior_mask, prior_vec in selected_features:
                    if POPCOUNT[mask ^ prior_mask].sum() <= 8 and prior_vec @ vec >= 0.97:
                        return True
            return False

        for label in LABELS:
            ranked = sorted(
                candidates[label],
                key=lambda name: hashlib.sha256((SEED + name).encode()).hexdigest(),
            )
            for name in ranked:
                raw = archive.read(name)
                with Image.open(BytesIO(raw)) as image:
                    pixel_hash = pixel_digest(image)
                    if pixel_hash in exact or near(image):
                        continue
                    exact.add(pixel_hash)
                    selected_features.append(features(image))
                sizes[label] += 1
                chosen.append(
                    {"file": name, "label": label, "sha256": hashlib.sha256(raw).hexdigest()}
                )
                if sizes[label] == PER_CLASS:
                    break
    if not CONFIRM and any(sizes[k] == 0 for k in LABELS):
        raise ValueError(f"No clean held-out sample for a class: {sizes}")
    if CONFIRM and sum(sizes.values()) < 100:
        raise ValueError(f"Too few confirmation samples: {sizes}")
    target.write_text(
        json.dumps({"protocol": plan, "samples": chosen}, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Frozen {len(chosen)} unseen-by-tuning samples {dict(sizes)}, SHA-256 {hashlib.sha256(target.read_bytes()).hexdigest()}",
        flush=True,
    )


def prepare_historical():
    OUTPUT.mkdir(exist_ok=True)
    archived = json.loads(
        (SOURCE / "data/fer2013_holdout_manifest.json").read_text(encoding="utf-8")
    )
    with ZipFile(FER) as source:
        rows = [
            {
                "file": x["archive_path"],
                "label": x["label"],
                "sha256": hashlib.sha256(source.read(x["archive_path"])).hexdigest(),
            }
            for x in archived
        ]
    protocol = {
        "cohort": "Previously reported 350-image frozen FER holdout",
        "arcface_cap": CAP,
        "method": "M3 FERPlus shortlist with frozen ViT and fixed fallback search",
    }
    (OUTPUT / "holdout.json").write_text(
        json.dumps({"protocol": protocol, "samples": rows}, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Frozen historical set: {len(rows)} images", flush=True)


def worker(shard):
    lock = OUTPUT / f"shard_{shard}.lock"
    deadline = time.monotonic() + 1200
    while True:
        try:
            with lock.open("x", encoding="ascii") as handle:
                handle.write(str(os.getpid()))
            break
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for trial shard {shard}")
            time.sleep(2)
    try:
        worker_body(shard)
    finally:
        lock.unlink()


def worker_body(shard):
    rows = json.loads((OUTPUT / "holdout.json").read_text(encoding="utf-8"))["samples"]
    rows = rows[len(rows) * shard // SHARDS : len(rows) * (shard + 1) // SHARDS]
    checkpoint = OUTPUT / f"shard_{shard}.jsonl"
    previous = read_lines(checkpoint) if checkpoint.is_file() else []
    if [x["file"] for x in previous] != [x["file"] for x in rows[: len(previous)]]:
        raise ValueError("The trial checkpoint has different sample IDs")
    if len(previous) == len(rows):
        return

    import onnxruntime
    import cv2
    import numpy as np

    sys.path.insert(0, str(PROJECT / "v2"))
    from adaptive import AdaptiveAnonymizer, usable_face
    from vit_emotion import ViTEmotion
    from fer_top4_policy import shortlist, choose_with_vit

    if EXPAND:
        from fer_fallback_policy import expanded_search

    cv2.setNumThreads(1)
    runner = AdaptiveAnonymizer(CODE, SOURCE / "results/v2_pilot20/identity_bank.npz", 2, "fer")
    vit = ViTEmotion(CODE)
    with ZipFile(FER) as archive, checkpoint.open("a", encoding="utf-8", buffering=1) as stream:
        for index, sample in enumerate(rows[len(previous) :], start=len(previous) + 1):
            raw = archive.read(sample["file"])
            if hashlib.sha256(raw).hexdigest() != sample["sha256"]:
                raise ValueError("Input SHA-256 does not match the frozen sample")
            decoded = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            original = cv2.resize(decoded, (256, 256), interpolation=cv2.INTER_CUBIC)
            face = runner.evaluator.face(original)
            original_vit = vit.predict(original)[0]
            row = {
                **sample,
                "original_vit": original_vit,
                "original_raf": None,
                "baseline": None,
                "shortlist": None,
            }
            if usable_face(face):
                row["original_raf"] = runner.evaluator.expression(original, face)
                candidates = shortlist(runner, original, face, sample["file"], CAP)
                choice, prediction, baseline_prediction = choose_with_vit(
                    vit, candidates, original_vit
                )
                if choice is not None:
                    reference = runner.evaluator.identity(original, face)

                    def measure(candidate, label):
                        return {
                            "arcface": candidate.identity_cosine,
                            "vit": label,
                            "raf": runner.evaluator.expression(candidate.image, candidate.face),
                            "sface": float(
                                reference
                                @ runner.evaluator.identity(candidate.image, candidate.face)
                            ),
                        }

                    row["baseline"] = measure(candidates[0], baseline_prediction)
                    row["shortlist"] = (
                        row["baseline"] if choice is candidates[0] else measure(choice, prediction)
                    )
                    if EXPAND:
                        row["fallback"] = row["shortlist"]
                        if prediction != original_vit:
                            expansion = expanded_search(
                                runner, vit, original, face, sample["file"], original_vit, CAP
                            )
                            if expansion is not None:
                                row["fallback"] = measure(expansion, original_vit)
            stream.write(json.dumps(row) + "\n")
            if index == len(rows) or index % 10 == 0:
                print(f"{shard}: {index}/{len(rows)}", flush=True)


def launch_one(shard, env):
    cmd = [sys.executable, "-B", str(Path(__file__).resolve()), "worker", str(shard)]
    with (OUTPUT / f"shard_{shard}.log").open("a", encoding="utf-8") as log:
        subprocess.run(
            cmd,
            check=True,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    print(f"Trial shard {shard} finished", flush=True)


def report():
    rows = [r for shard in range(SHARDS) for r in read_lines(OUTPUT / f"shard_{shard}.jsonl")]
    n = len(rows)
    plan = json.loads((OUTPUT / "holdout.json").read_text(encoding="utf-8"))
    assert n == len(plan["samples"]) and {r["file"] for r in rows} == {
        r["file"] for r in plan["samples"]
    }
    results = []
    methods = ("baseline", "shortlist", "fallback") if EXPAND else ("baseline", "shortlist")
    for name in methods:
        active = [row for row in rows if row.get(name) is not None]
        assert all(row[name]["arcface"] <= CAP for row in active)
        ecr = sum(row[name]["vit"] == row["original_vit"] for row in active)
        independent = sum(row[name]["raf"] == row["original_raf"] for row in active)
        correct = sum(LABELS[row[name]["vit"]] == row["label"] for row in active)
        both_correct = sum(
            LABELS[row[name]["vit"]] == LABELS[row["original_vit"]] == row["label"]
            for row in active
        )
        support = Counter(r["label"] for r in rows)
        correct_classes = Counter(
            r["label"] for r in active if LABELS[r[name]["vit"]] == r["label"]
        )
        consistent_classes = Counter(
            r["label"] for r in active if r[name]["vit"] == r["original_vit"]
        )
        results.append(
            {
                "method": name,
                "inputs": n,
                "successful": len(active),
                "vit_ecr_matches": ecr,
                "vit_ecr": ecr / n,
                "macro_vit_ecr": sum(consistent_classes[k] / support[k] for k in support)
                / len(support),
                "raf_ecr_matches": independent,
                "raf_ecr": independent / n,
                "anonymous_correct": correct,
                "anonymous_accuracy": correct / n,
                "macro_label_accuracy": sum(correct_classes[k] / support[k] for k in support)
                / len(support),
                "both_correct": both_correct,
                "mean_sface_cosine": sum(r[name]["sface"] for r in active) / len(active),
                "mean_arcface_cosine": sum(r[name]["arcface"] for r in active) / len(active),
            }
        )
    assert results[0]["successful"] == results[1]["successful"]
    with (OUTPUT / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    print(json.dumps(results, indent=2), flush=True)


def launch(n_workers):
    env = os.environ.copy()
    env.setdefault("PYTHONUTF8", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        list(pool.map(partial(launch_one, env=env), range(SHARDS)))
    report()


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["prepare"]:
            prepare_historical() if HISTORICAL else prepare()
        case ["launch", workers]:
            launch(int(workers))
        case ["worker", index]:
            worker(int(index))
        case ["report"]:
            report()
        case _:
            raise SystemExit("prepare | launch WORKERS | worker INDEX | report")
