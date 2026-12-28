"""使用交付的固定表情 checkpoint 对单张或多张图片推理。"""

from __future__ import annotations

import argparse
from pathlib import Path

from expression.predict import ExpressionPredictor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--image", type=Path, action="append", required=True)
    parser.add_argument(
        "--tta-mode",
        choices=("none", "flip", "flip_shift", "flip_rotate"),
        default="flip_shift",
    )
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    predictor = ExpressionPredictor(
        args.checkpoint,
        device=args.device,
    )
    results = predictor.predict_paths(
        args.image,
        tta_mode=args.tta_mode,
    )
    for result in results:
        print(
            f"{result.path}: {result.label} "
            f"confidence={result.confidence:.4f} "
            f"probabilities={result.probabilities}"
        )


if __name__ == "__main__":
    main()
