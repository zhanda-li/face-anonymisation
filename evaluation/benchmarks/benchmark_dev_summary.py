"""Summarize fixed classifier and privacy checks for the M3 development variants."""

from collections import Counter
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

from prepare_m3 import RECORDS, WORK


LABELS = ("angry", "disgust", "fear", "happy", "neutral", "sad", "surprise")
DELIVERY = WORK


def can_use_expansion(similarity):
    """与匿名化补搜约束一致，使用标量运算便于离线复算。"""
    return math.isfinite(similarity) and similarity < 0.363


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def report(rows, cohort):
    if len(rows) != len({r["file"] for r in rows}):
        raise ValueError("Duplicate FER inputs in result")
    counts = Counter(r["label"] for r in rows)
    n = len(rows)
    output = []
    methods = ["baseline", "shortlist", "fallback", "guarded"]
    if any("protected" in row for row in rows):
        methods.append("protected")
    if any("structure" in row for row in rows):
        methods.append("structure")
    if any("extended" in row for row in rows):
        methods.append("extended")
    for method in methods:
        selection = []
        for r in rows:
            if method == "guarded":
                replacement = r.get("fallback")
                accepted = (
                    replacement
                    and replacement != r["shortlist"]
                    and can_use_expansion(replacement["sface"])
                )
                predicted = replacement if accepted else r.get("shortlist")
            else:
                predicted = r.get(method)
            if predicted:
                selection.append((r, predicted))
        assert all(x["arcface"] <= 0.25 for r, x in selection)
        vit = sum(x["vit"] == r["original_vit"] for r, x in selection)
        raf = sum(x["raf"] == r["original_raf"] for r, x in selection)
        agreed_wrong = sum(
            x["vit"] == r["original_vit"] and LABELS[x["vit"]] != r["label"] for r, x in selection
        )
        correctness = Counter(r["label"] for r, x in selection if LABELS[x["vit"]] == r["label"])
        before = sum(r["original_vit"] == LABELS.index(r["label"]) for r in rows)
        after = sum(correctness.values())
        output.append(
            {
                "cohort": cohort,
                "policy": method,
                "inputs": n,
                "valid": len(selection),
                "vit_matches": vit,
                "vit_ecr": vit / n,
                "raf_matches": raf,
                "raf_ecr": raf / n,
                "vit_agreed_but_wrong": agreed_wrong,
                "original_true": before,
                "original_accuracy": before / n,
                "anonymous_true": after,
                "anonymous_accuracy": after / n,
                "anonymous_balanced_accuracy": mean(correctness[k] / counts[k] for k in counts),
                "mean_sface": mean(x["sface"] for _, x in selection),
                "sface_above_lfw_reference": sum(
                    not can_use_expansion(x["sface"]) for _, x in selection
                ),
                "arcface_above_cap": sum(x["arcface"] > 0.25 for _, x in selection),
                "class_counts": dict(counts),
            }
        )
    return output


def remove_historical_overlaps(rows, path):
    flags = json.loads(path.read_text(encoding="utf-8"))
    excluded = set(flags["official_train_exact_or_near"]) | set(flags["project_dev_exact_or_near"])
    kept, result = set(), []
    for row in rows:
        name = row["file"]
        duplicate = any(
            name in pair and any(other in kept for other in pair)
            for pair in flags["internal_pairs"]
        )
        if name not in excluded and not duplicate:
            kept.add(name)
            result.append(row)
    if len(result) != 308:
        raise ValueError("Historical clean cohort changed")
    return result


def read_live_runs(selected=None):
    required = {
        "Prior125": (WORK / "fer_fallback_v2/merged.jsonl", 125),
        "Confirmation": (WORK / "fer_confirmation", 120),
        "Historical350": (WORK / "fer_historical", 350),
    }
    for label, (path, n) in required.items():
        if selected and label != selected:
            continue
        addition = (
            WORK
            / {
                "Prior125": "fer_protected_development",
                "Confirmation": "fer_protected_confirmation",
                "Historical350": "fer_protected_historical",
            }[label]
            / "merged.jsonl"
        )
        if path.is_dir():
            plan = json.loads((path / "holdout.json").read_text(encoding="utf-8"))
            n = len(plan["samples"])
            rows = [r for file in sorted(path.glob("shard_*.jsonl")) for r in read(file)]
            if {x["file"] for x in plan["samples"]} != {r["file"] for r in rows}:
                raise ValueError(f"{label} has not finished")
        else:
            rows = read(path)
        if addition.exists():
            rows = read(addition)
        structural = (
            WORK
            / {
                "Prior125": "fer_structure_development",
                "Confirmation": "fer_structure_confirmation",
                "Historical350": "fer_structure_historical",
            }[label]
            / "merged.jsonl"
        )
        if structural.exists():
            rows = read(structural)
        extended = (
            WORK
            / {
                "Prior125": "fer_extended_development",
                "Confirmation": "fer_extended_confirmation",
                "Historical350": "fer_extended_historical",
            }[label]
            / "merged.jsonl"
        )
        if extended.exists():
            rows = read(extended)
        if len(rows) != n or any("fallback" not in r and r["shortlist"] is not None for r in rows):
            raise ValueError(f"{label}: run incomplete")
        yield label, rows


EVIDENCE = {
    "Prior125": ("FER125逐图.jsonl", 125),
    "Confirmation": ("FER120逐图.jsonl", 120),
    "Historical350": ("FER350逐图.jsonl", 350),
}


def read_evidence(directory, selected=None):
    for label, (name, n) in EVIDENCE.items():
        if selected and label != selected:
            continue
        rows = read(directory / name)
        if len(rows) != n:
            raise ValueError(f"{name}: expected {n} evaluated inputs")
        yield label, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--records", type=Path, help="directory with the delivered per-image records"
    )
    parser.add_argument(
        "--cohort", choices=tuple(EVIDENCE), help="only summarize one frozen cohort"
    )
    parser.add_argument("--output", type=Path, default=DELIVERY / "FER匿名化对照.csv")
    args = parser.parse_args()
    all_results = []
    cohorts = (
        read_evidence(args.records, args.cohort) if args.records else read_live_runs(args.cohort)
    )
    flags = (args.records or RECORDS) / "fer2013_overlap_flags.json"
    for label, rows in cohorts:
        all_results.extend(report(rows, label))
        if label == "Historical350":
            all_results.extend(
                report(remove_historical_overlaps(rows, flags), "Historical308Clean")
            )
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, all_results[0].keys())
        writer.writeheader()
        writer.writerows(all_results)
    print(json.dumps(all_results, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
