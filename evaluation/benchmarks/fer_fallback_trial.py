"""Evaluate an M3 expansion on the development cohort before a new holdout."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

from prepare_m3 import PROJECT, CODE, FER, SOURCE, WORK


PROTECTED = os.environ.get("FER_M3_PROTECTED") == "1"
STRUCTURE = os.environ.get("FER_M3_STRUCTURE") == "1"
EXTENDED = os.environ.get("FER_M3_EXTENDED") == "1"
RUN = WORK / os.environ.get("FER_M3_FALLBACK_DIR", "fer_fallback_v2")
PARTS = 3
CAP = 0.25


def read(path):
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def source_records(parent):
    merged = parent / "merged.jsonl"
    if (PROTECTED or STRUCTURE or EXTENDED) and merged.is_file():
        return read(merged)
    return [row for file in sorted(parent.glob("shard_*.jsonl")) for row in read(file)]


def guarded(row):
    from fer_fallback_policy import can_use_expansion

    previous = row.get("fallback")
    if previous and previous != row["shortlist"] and can_use_expansion(previous["sface"]):
        return previous
    return row["shortlist"]


def needs_search(row):
    choice = starting_choice(row)
    return choice is not None and choice["vit"] != row["original_vit"]


def starting_choice(row):
    if EXTENDED:
        return row["structure"]
    if STRUCTURE:
        return row["protected"]
    return guarded(row) if PROTECTED else row["shortlist"]


def worker(part, parent):
    import onnxruntime
    import cv2
    import numpy as np

    sys.path.insert(0, str(PROJECT / "v2"))
    from adaptive import AdaptiveAnonymizer, usable_face
    from vit_emotion import ViTEmotion
    from fer_fallback_policy import expanded_search

    if STRUCTURE or EXTENDED:
        from fer_structure_policy import structure_search

    cv2.setNumThreads(1)
    misses = [r for r in source_records(parent) if needs_search(r)]
    batch = misses[len(misses) * part // PARTS : len(misses) * (part + 1) // PARTS]
    output = RUN / f"part{part}.jsonl"
    existing = read(output)
    if [r["file"] for r in existing] != [r["file"] for r in batch[: len(existing)]]:
        raise ValueError("The fallback run uses a different shortlist result set")
    runner = AdaptiveAnonymizer(CODE, SOURCE / "results/v2_pilot20/identity_bank.npz", 2, "fer")
    vit = ViTEmotion(CODE)
    with ZipFile(FER) as archive, output.open("a", encoding="utf-8", buffering=1) as stream:
        for index, item in enumerate(batch[len(existing) :], start=len(existing) + 1):
            raw = archive.read(item["file"])
            if hashlib.sha256(raw).hexdigest() != item["sha256"]:
                raise ValueError("Unexpected held-out sample hash")
            decoded = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            image = cv2.resize(decoded, (256, 256), interpolation=cv2.INTER_CUBIC)
            face = runner.evaluator.face(image)
            result = dict(file=item["file"], replacement=None)
            if usable_face(face):
                if STRUCTURE or EXTENDED:
                    candidate = structure_search(
                        runner,
                        vit,
                        image,
                        face,
                        item["file"],
                        item["original_vit"],
                        CAP,
                        extended=EXTENDED,
                    )
                else:
                    candidate = expanded_search(
                        runner,
                        vit,
                        image,
                        face,
                        item["file"],
                        item["original_vit"],
                        CAP,
                        protected=PROTECTED,
                    )
                if candidate is not None:
                    source = runner.evaluator.identity(image, face)
                    result["replacement"] = {
                        "vit": item["original_vit"],
                        "arcface": candidate.identity_cosine,
                        "raf": runner.evaluator.expression(candidate.image, candidate.face),
                        "sface": float(
                            source @ runner.evaluator.identity(candidate.image, candidate.face)
                        ),
                        "eyes": candidate.eyes,
                        "mouth": candidate.mouth,
                        "donor": candidate.mixture,
                    }
            stream.write(json.dumps(result) + "\n")
            if index % 5 == 0 or index == len(batch):
                print(f"Expanded M3 part {part}: {index}/{len(batch)}", flush=True)


def run_part(part, env, parent):
    args = [
        sys.executable,
        "-B",
        str(Path(__file__).resolve()),
        "worker",
        str(part),
        "--parent",
        str(parent),
    ]
    with (RUN / f"part{part}.log").open("a", encoding="utf-8") as log:
        subprocess.run(
            args,
            env=env,
            check=True,
            stdout=log,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )


def report(parent):
    original = source_records(parent)
    replacements = {
        row["file"]: row["replacement"] for i in range(3) for row in read(RUN / f"part{i}.jsonl")
    }
    missed = {r["file"] for r in original if needs_search(r)}
    assert replacements.keys() == missed
    strategy = (
        "extended"
        if EXTENDED
        else "structure" if STRUCTURE else "protected" if PROTECTED else "fallback"
    )
    combined = [
        {**r, strategy: replacements.get(r["file"]) or starting_choice(r)} for r in original
    ]
    with (RUN / "merged.jsonl").open("w", encoding="utf-8") as log:
        for row in combined:
            log.write(json.dumps(row) + "\n")
    print(
        f"Inputs {len(combined)}, additional searches {len(missed)}, replacements {sum(bool(x) for x in replacements.values())}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("launch", "worker", "report"))
    parser.add_argument("index", type=int, nargs="?", default=0)
    parser.add_argument("--parent", type=Path, default=WORK / "fer_utility")
    args = parser.parse_args()
    if args.mode == "worker":
        worker(args.index, args.parent)
    elif args.mode == "launch":
        RUN.mkdir(exist_ok=True)
        env = os.environ.copy()
        env.setdefault("PYTHONUTF8", "1")
        env.setdefault("OPENBLAS_NUM_THREADS", "1")
        workers = int(env.get("FER_M3_WORKERS", str(PARTS)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(partial(run_part, env=env, parent=args.parent), range(PARTS)))
        report(args.parent)
    else:
        report(args.parent)


if __name__ == "__main__":
    main()
