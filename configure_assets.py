"""Create a local inference manifest from user-supplied, trusted assets."""

import argparse
import hashlib
import json
from pathlib import Path


MANIFEST = Path(__file__).resolve().parent / "modules/anonymization/m3/manifests/assets.json"
INFERENCE = (
    "models/arcface_w600k_r50.onnx",
    "models/inswapper_128.onnx",
    "models/inswapper_128.emap.npy",
    "models/yunet.onnx",
    "models/sface.onnx",
    "models/expression.onnx",
    "models/emotion_ferplus.onnx",
    "results/v2_pilot20/identity_bank.npz",
)
EXPRESSION = (
    "models/vit_fer2013.onnx",
    "models/vit_config.json",
    "models/vit_preprocessor_config.json",
)


def fingerprint(path, scope):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"size": path.stat().st_size, "sha256": digest.hexdigest(), "scope": scope}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk", required=True, type=Path, help="Local face_project directory")
    sdk = parser.parse_args().sdk.resolve()
    if MANIFEST.exists():
        parser.error("Manifest already exists. Review and back it up before reconfiguration.")
    missing = [name for name in INFERENCE + EXPRESSION if not (sdk / name).is_file()]
    if missing:
        parser.error("Missing SDK files:\n" + "\n".join(missing))
    files = {
        name: fingerprint(sdk / name, "inference" if name in INFERENCE else "evaluation")
        for name in INFERENCE + EXPRESSION
    }
    manifest = {"source_layout": "face_project", "files": files,
                "intentionally_missing_for_evaluation": []}
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2)
        stream.write("\n")
    print("Local inference manifest created:", MANIFEST)


if __name__ == "__main__":
    main()
