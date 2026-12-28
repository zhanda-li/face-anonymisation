"""Check source-identity retention of the FER branch on one Pins probe per class."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
import os
from pathlib import Path
import subprocess
import sys

from pins105_protocol import RUN
from prepare_m3 import PROJECT, CODE, SOURCE, WORK


POLICY = os.environ.get("FER_M3_LOWRES_POLICY", "guarded")
OUTPUT = WORK / ("pins105_lowres" if POLICY == "guarded" else f"pins105_lowres_{POLICY}")
PARTS = 3


def read(path):
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def probe_ids():
    first = {}
    for row in read(RUN / "original_probes.jsonl"):
        first.setdefault(int(row["class_id"]), row)
    assert len(first) == 105
    return list(first.values())


def worker(part):
    import onnxruntime
    import cv2
    import numpy as np

    sys.path.insert(0, str(PROJECT / "v2"))
    from adaptive import AdaptiveAnonymizer, usable_face
    from vit_emotion import ViTEmotion
    from fer_top4_policy import shortlist, choose_with_vit
    from fer_fallback_policy import expanded_search, can_use_expansion
    from fer_structure_policy import structure_search

    cv2.setNumThreads(1)
    search = AdaptiveAnonymizer(CODE, SOURCE / "results/v2_pilot20/identity_bank.npz", 2, "fer")
    vit = ViTEmotion(CODE)
    with np.load(RUN / "sface105_gallery.npz") as gallery:
        names, reference = gallery["labels"], gallery["centroids"]
    samples = probe_ids()
    subset = samples[len(samples) * part // PARTS : len(samples) * (part + 1) // PARTS]
    outfile = OUTPUT / f"shard{part}.jsonl"
    existing = read(outfile)
    assert [x["id"] for x in existing] == [x["sample_id"] for x in subset[: len(existing)]]
    with outfile.open("a", encoding="utf-8", buffering=1) as output:
        for row in subset[len(existing) :]:
            sample_id = row["sample_id"]
            record = {
                "id": sample_id,
                "truth": int(row["class_id"]),
                "m3": None,
                POLICY: None,
                "original_prediction": None,
                "status": row["status"],
            }
            if row["status"] == "ok":
                canonical = cv2.imdecode(
                    np.fromfile(RUN / "canonical" / f"{sample_id}.png", np.uint8), cv2.IMREAD_COLOR
                )
                pixels = cv2.resize(canonical, (48, 48), interpolation=cv2.INTER_AREA)
                image = cv2.resize(pixels, (256, 256), interpolation=cv2.INTER_CUBIC)
                face = search.evaluator.face(image)
                record["status"] = "lowres_detection_failed"
                if usable_face(face):
                    source = search.evaluator.identity(image, face)
                    record["original_prediction"] = int(names[np.argmax(reference @ source)])
                    label = vit.predict(image)[0]
                    candidates = shortlist(search, image, face, sample_id, 0.25)
                    changed, prediction, _ = choose_with_vit(vit, candidates, label)
                    record["status"] = "no_feasible_candidate"
                    if changed is not None:
                        if prediction != label:
                            candidate = expanded_search(
                                search, vit, image, face, sample_id, label, 0.25
                            )
                            if candidate is not None and can_use_expansion(
                                float(
                                    source
                                    @ search.evaluator.identity(candidate.image, candidate.face)
                                )
                            ):
                                changed = candidate
                            elif POLICY in ("protected", "structure", "extended"):
                                protected = expanded_search(
                                    search, vit, image, face, sample_id, label, 0.25, protected=True
                                )
                                if protected is not None:
                                    changed = protected
                                elif POLICY in ("structure", "extended"):
                                    structured = structure_search(
                                        search, vit, image, face, sample_id, label, 0.25
                                    )
                                    if structured is not None:
                                        changed = structured
                                    elif POLICY == "extended":
                                        extra = structure_search(
                                            search,
                                            vit,
                                            image,
                                            face,
                                            sample_id,
                                            label,
                                            0.25,
                                            extended=True,
                                        )
                                        if extra is not None:
                                            changed = extra
                        for key, selected in (("m3", candidates[0]), (POLICY, changed)):
                            vector = search.evaluator.identity(selected.image, selected.face)
                            record[key] = {
                                "prediction": int(names[np.argmax(reference @ vector)]),
                                "arcface": selected.identity_cosine,
                                "sface_pair": float(source @ vector),
                            }
                        record["status"] = "ok"
            output.write(json.dumps(record) + "\n")


def launch_one(part, env):
    command = [sys.executable, "-B", str(Path(__file__).resolve()), "worker", str(part)]
    with (OUTPUT / f"shard{part}.log").open("a", encoding="utf-8") as log:
        subprocess.run(
            command,
            env=env,
            check=True,
            stdout=log,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )


def launch(n_workers):
    OUTPUT.mkdir(exist_ok=True)
    env = os.environ.copy()
    env.setdefault("PYTHONUTF8", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        list(pool.map(partial(launch_one, env=env), range(PARTS)))
    samples = [r for i in range(PARTS) for r in read(OUTPUT / f"shard{i}.jsonl")]
    n = len(samples)
    assert n == len({r["id"] for r in samples}) == 105
    valid = [r for r in samples if r["status"] == "ok"]
    results = {
        "inputs": n,
        "valid": len(valid),
        "arcface_cap": 0.25,
        "original": sum(r["original_prediction"] == r["truth"] for r in samples),
        "status": dict(Counter(r["status"] for r in samples)),
    }
    for method in ("m3", POLICY):
        assert all(r[method]["arcface"] <= 0.25 for r in valid)
        results[method] = {
            "identity_hits": sum(r[method]["prediction"] == r["truth"] for r in valid),
            "mean_sface": sum(r[method]["sface_pair"] for r in valid) / len(valid),
        }
    (OUTPUT / "metrics.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["worker", number]:
            worker(int(number))
        case ["launch", number]:
            launch(int(number))
        case _:
            raise SystemExit("launch WORKERS")
