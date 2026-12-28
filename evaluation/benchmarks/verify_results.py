"""仅使用项目逐图预测记录复算报告结果，无需模型、照片或 GPU。"""

from collections import Counter
import csv
import json
import math
from statistics import mean

from prepare_m3 import RECORDS, WORK
from benchmark_dev_summary import read_evidence, remove_historical_overlaps, report, read


def read_json(name):
    return json.loads((RECORDS / name).read_text(encoding="utf-8"))


def csv_rows(name):
    with (RECORDS / name).open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def assert_same(actual, expected):
    if not math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError(f"Metric discrepancy: {actual} != {expected}")


def verify_fer_classifier():
    rows = csv_rows("FER_PrivateTest_predictions.csv")
    assert len(rows) == len({row["file"] for row in rows}) == 3589
    truth = Counter(row["label"] for row in rows)
    predictions = Counter(row["prediction"] for row in rows)
    correct = Counter(row["label"] for row in rows if row["label"] == row["prediction"])
    accuracy = sum(correct.values()) / len(rows)
    macro_f1 = mean(2 * correct[label] / (n + predictions[label]) for label, n in truth.items())
    expected = read_json("FER官方PrivateTest.json")
    assert_same(accuracy, expected["accuracy"])
    assert_same(macro_f1, expected["macro_f1"])
    return {"inputs": len(rows), "accuracy": accuracy, "macro_f1": macro_f1}


def verify_fer_pairs():
    results = []
    for cohort, rows in read_evidence(RECORDS):
        results.extend(report(rows, cohort))
        if cohort == "Historical350":
            clean = remove_historical_overlaps(rows, RECORDS / "fer2013_overlap_flags.json")
            results.extend(report(clean, "Historical308Clean"))
    expected = csv_rows("FER匿名化对照.csv")
    lookup = {(row["cohort"], row["policy"]): row for row in expected}
    assert len(results) == len(expected)
    for row in results:
        target = lookup[row["cohort"], row["policy"]]
        for column in (
            "inputs",
            "valid",
            "vit_matches",
            "raf_matches",
            "original_true",
            "anonymous_true",
            "vit_ecr",
            "raf_ecr",
            "anonymous_accuracy",
            "mean_sface",
            "arcface_above_cap",
        ):
            assert_same(row[column], float(target[column]))
    return results


def verify_pins():
    rows = read(RECORDS / "Pins105_predictions.jsonl")
    assert len(rows) == len({row["sample_id"] for row in rows}) == 210
    valid = [row for row in rows if row["status"] == "ok"]
    expected = read_json("Pins105联调.json")
    result = {
        "inputs": len(rows),
        "valid": len(valid),
        "original_correct": sum(row["original_top1"] == int(row["class_id"]) for row in rows),
        "residual_correct": sum(row["anonymous_top1"] == int(row["class_id"]) for row in valid),
    }
    assert result["valid"] == expected["paired_successful"]
    assert result["original_correct"] == expected["original_correct"]
    assert result["residual_correct"] == expected["residual_correct"]
    assert all(row["arcface"] <= 0.05 for row in valid)
    return result


def verify_lowres():
    outputs = {}
    for method, metric_file in (
        ("guarded", "Pins105低分辨率对照.json"),
        ("protected", "Pins105低分辨率继续补搜.json"),
        ("structure", "Pins105低分辨率结构保留.json"),
        ("extended", "Pins105低分辨率扩展身份搜索.json"),
    ):
        rows = read(RECORDS / f"Pins105_48x48_{method}.jsonl")
        valid = [row for row in rows if row["status"] == "ok"]
        expected = read_json(metric_file)
        assert len(rows) == len({row["id"] for row in rows}) == 105
        assert len(valid) == expected["valid"]
        assert (
            sum(row["original_prediction"] == row["truth"] for row in rows) == expected["original"]
        )
        for policy in ("m3", method):
            assert all(row[policy]["arcface"] <= 0.25 for row in valid)
            hits = sum(row[policy]["prediction"] == row["truth"] for row in valid)
            similarity = mean(row[policy]["sface_pair"] for row in valid)
            assert hits == expected[policy]["identity_hits"]
            assert_same(similarity, expected[policy]["mean_sface"])
        outputs[method] = expected
    return outputs


def verify_hq():
    rows = read(RECORDS / "CelebAHQ_predictions.jsonl")
    assert len(rows) == len({row["file"] for row in rows}) == 300
    matches = sum(row["m3"]["raf"] == row["original"]["raf"] for row in rows)
    happy_neutral = [row for row in rows if row["original"]["raf"] in (3, 4)]
    others = [row for row in rows if row["original"]["raf"] not in (3, 4)]
    assert (matches, len(happy_neutral), len(others)) == (263, 281, 19)
    assert sum(row["m3"]["raf"] == row["original"]["raf"] for row in others) == 3
    return {
        "inputs": len(rows),
        "raf_matches": matches,
        "raf_ecr": matches / len(rows),
        "happy_neutral_n": len(happy_neutral),
        "other_n": len(others),
        "other_matches": 3,
    }


def main():
    output = {
        "FER_classifier": verify_fer_classifier(),
        "Pins105": verify_pins(),
        "Pins48x48": verify_lowres(),
        "CelebAHQ": verify_hq(),
        "FER_pairs": verify_fer_pairs(),
    }
    path = WORK / "verified_metrics.json"
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print("已复算全部报告指标：", path)
    print("FER 原图分类", output["FER_classifier"])
    print("Pins 身份识别", output["Pins105"])
    print("CelebA-HQ 表情一致率", output["CelebAHQ"]["raf_ecr"])


if __name__ == "__main__":
    main()
