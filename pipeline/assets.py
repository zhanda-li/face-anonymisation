"""Check external assets before staging a local M3 runtime."""

import hashlib
import json
from pathlib import Path
import shutil


PACKAGE = Path(__file__).resolve().parents[1]
M3 = PACKAGE / "modules/anonymization/m3"
IDENTITY = PACKAGE / "modules/identity/design/face_recognition_codex_plan"


def matches(path, expected):
    if not path.is_file() or path.stat().st_size != expected["size"]:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest() == expected["sha256"]


def stage_runtime(sdk, work, scope):
    manifest = json.loads((M3 / "manifests/assets.json").read_text(encoding="utf-8"))
    targets = {
        relative: spec
        for relative, spec in manifest["files"].items()
        if (scope == "evaluation" or spec["scope"] == "inference")
        and not relative.startswith("data/pins_subset/")
    }
    invalid = [relative for relative, spec in targets.items() if not matches(sdk / relative, spec)]
    if scope == "evaluation":
        invalid.extend(
            relative
            for relative in manifest["intentionally_missing_for_evaluation"]
            if (sdk / relative).exists()
        )
    if invalid:
        sample = "\n".join(invalid[:12])
        raise ValueError(
            f"{len(invalid)} SDK assets are missing, unexpected or have a different hash:\n{sample}"
        )
    runtime = work / "runtime"
    for folder in ("v2", "third_party"):
        shutil.copytree(M3 / folder, runtime / folder, dirs_exist_ok=True)
    for relative, spec in targets.items():
        if relative.startswith("models/"):
            dest = runtime / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not matches(dest, spec):
                shutil.copyfile(sdk / relative, dest)
    print(f"{len(targets)} {scope} assets verified", flush=True)
    return runtime


def validate_models(sdk, expression=False, classifier_only=False):
    """核验实际推理所需的模型参数和身份库，不读取无关数据集。"""
    manifest = json.loads((M3 / "manifests/assets.json").read_text(encoding="utf-8"))["files"]
    targets = (
        {}
        if classifier_only
        else {name: record for name, record in manifest.items() if record["scope"] == "inference"}
    )
    if expression or classifier_only:
        targets.update(
            {name: record for name, record in manifest.items() if name.startswith("models/vit_")}
        )
    missing = [name for name, record in targets.items() if not matches(sdk / name, record)]
    if missing:
        raise ValueError("模型或身份库文件缺失/指纹不一致：\n" + "\n".join(missing))
    print(f"已校验 {len(targets)} 项推理资产", flush=True)
