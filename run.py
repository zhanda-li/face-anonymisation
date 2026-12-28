"""第15组课程项目统一入口：匿名化、身份/表情评价和结果复算。"""

import argparse
import os
from pathlib import Path
import subprocess
import sys

from pipeline.assets import PACKAGE, M3, stage_runtime, validate_models


BENCH = PACKAGE / "evaluation/benchmarks"
RECORDS = PACKAGE / "evaluation/records"
FER = PACKAGE / "modules/anonymization/fer_adaptive"
PINS = PACKAGE / "modules/identity"
EXPRESSION = PACKAGE / "modules/expression"
COHORTS = {
    "development": ("Prior125", "fer_utility", "FER125开发协议.json", "development"),
    "confirmation": ("Confirmation", "fer_confirmation", "FER120确认协议.json", "confirmation"),
    "historical": ("Historical350", "fer_historical", "FER350复测协议.json", "historical"),
}


def call(script, arguments=(), env=None):
    subprocess.run([sys.executable, "-B", str(script), *map(str, arguments)], check=True, env=env)


def environment(work, sdk=None, archive=None):
    """传递共享路径，实验脚本可在任意当前目录启动。"""
    env = os.environ.copy()
    paths = [BENCH, FER, PINS, EXPRESSION]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(map(str, paths))
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("PYTHONUTF8", "1")
    env.pop("FACE_USE_DML", None)
    env.update(M3_BENCH_PROJECT=str(M3), M3_BENCH_WORK=str(work))
    if sdk is not None:
        env["M3_BENCH_SDK"] = str(sdk)
    if archive is not None:
        env["M3_FER_ARCHIVE"] = str(archive)
    return env


def fer_study(args, work, env):
    """按冻结划分依次复算五种策略，检查点支持中断续跑。"""
    label, directory, filename, suffix = COHORTS[args.cohort]
    target = work / directory / "holdout.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    frozen = (RECORDS / filename).read_bytes()
    if target.exists() and target.read_bytes() != frozen:
        raise ValueError("Existing frozen FER protocol differs; use another --work-dir")
    target.write_bytes(frozen)
    env.update(
        FER_M3_STAGE="utility" if args.cohort == "development" else args.cohort,
        FER_M3_SHARDS="3",
        FER_M3_WORKERS=str(args.workers),
    )
    for flag in ("FER_M3_PROTECTED", "FER_M3_STRUCTURE", "FER_M3_EXTENDED"):
        env.pop(flag, None)
    call(BENCH / "fer_expression_trial.py", ["launch", args.workers], env)
    parent = work / directory
    if args.cohort == "development":
        env["FER_M3_FALLBACK_DIR"] = "fer_fallback_v2"
        call(BENCH / "fer_fallback_trial.py", ["launch", "--parent", parent], env)
        parent = work / env["FER_M3_FALLBACK_DIR"]
    for flag, stage in (
        ("FER_M3_PROTECTED", "protected"),
        ("FER_M3_STRUCTURE", "structure"),
        ("FER_M3_EXTENDED", "extended"),
    ):
        env[flag] = "1"
        env["FER_M3_FALLBACK_DIR"] = f"fer_{stage}_{suffix}"
        call(BENCH / "fer_fallback_trial.py", ["launch", "--parent", parent], env)
        parent = work / env["FER_M3_FALLBACK_DIR"]
    call(
        BENCH / "benchmark_dev_summary.py",
        ["--cohort", label, "--output", work / directory / "final_metrics.csv"],
        env,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    verify = commands.add_parser("verify", help="从逐样本预测记录复算实验指标")
    commands.add_parser("verify-original-archive", help="核验算法归档与实验记录")
    infer = commands.add_parser("infer", help="生成匿名 PNG（单图、目录或 ZIP）")
    raw = commands.add_parser("classifier-test", help="FER-2013 PrivateTest 原图分类")
    fer = commands.add_parser("evaluate-fer", help="低分辨率匿名图的表情评价与策略对比")
    pins = commands.add_parser("evaluate-pins", help="105 类身份注册、匿名身份复核和 48×48 对照")
    hq = commands.add_parser("evaluate-hq", help="CelebA-HQ 匿名 PNG 与独立表情评价")
    joint = commands.add_parser("joint", help="课程冻结770张配对流程（独立读盘复算）")
    for command in (verify, infer, raw, fer, pins, hq, joint):
        command.add_argument("--work-dir", type=Path, default=Path("runs"))
    for command in (infer, raw, fer, pins, hq, joint):
        command.add_argument("--sdk", type=Path, required=True, help="face_project 资产目录")
    infer.add_argument("--input", type=Path, required=True)
    infer.add_argument("--output", type=Path, required=True)
    infer.add_argument("--domain", choices=("standard", "fer"), default="standard")
    infer.add_argument(
        "--policy", choices=("m3", "shortlist4", "guarded", "protected", "structure", "extended")
    )
    infer.add_argument("--seed-key", help="复现单张 FER 图像时指定归档中的原始路径")
    infer.add_argument("--threads", type=int, default=2)
    infer.add_argument("--limit", type=int)
    for command in (raw, fer, hq):
        command.add_argument("--archive", type=Path, required=True)
    pins.add_argument("--archive", type=Path, help="本地 Pins ZIP；省略时从数据集服务读取")
    fer.add_argument("--cohort", choices=tuple(COHORTS), default="confirmation")
    for command in (fer, pins, joint):
        command.add_argument("--workers", type=int, default=3)
    hq.add_argument("--limit", type=int)
    joint.add_argument("--stage", choices=("smoke", "full"), default="smoke")
    args = parser.parse_args()

    if args.command == "verify-original-archive":
        call(M3 / "reproduce.py", ["verify"])
        return
    work = args.work_dir.resolve()
    work.mkdir(exist_ok=True, parents=True)
    if args.command == "verify":
        call(BENCH / "verify_results.py", env=environment(work))
        return

    sdk = args.sdk.resolve()
    archive = getattr(args, "archive", None)
    if archive is not None:
        archive = archive.resolve()
        if not archive.is_file():
            parser.error(f"Archive does not exist: {archive}")
    if getattr(args, "workers", 1) < 1:
        parser.error("--workers must be positive")
    env = environment(work, sdk, archive)

    if args.command == "joint":
        stage_runtime(sdk, work, "evaluation")
        env.update(COURSE_M3_SDK=str(sdk), COURSE_M3_RUNS=str(work))
        call(PACKAGE / "pipeline/linked_m3.py", ["prepare"], env)
        call(PACKAGE / "pipeline/linked_m3.py", ["run", args.stage, args.workers], env)
        call(PACKAGE / "pipeline/linked_m3.py", ["report", args.stage], env)
        return

    # 所有推理和评价入口均核验模型版本。
    validate_models(
        sdk,
        expression=args.command != "infer" or args.domain == "fer",
        classifier_only=args.command == "classifier-test",
    )
    if args.command == "infer":
        if args.threads < 1 or (args.limit is not None and args.limit < 1):
            parser.error("--threads and --limit must be positive")
        source = args.input.resolve()
        destination = args.output.resolve()
        if not source.exists():
            parser.error(f"Input does not exist: {source}")
        if source == destination:
            parser.error("Input and output must be different")
        if source.is_dir() and destination.is_relative_to(source):
            parser.error("Output directory must be outside the input directory")
        if (
            source.is_file()
            and source.suffix.lower() != ".zip"
            and destination.suffix.lower() != ".png"
        ):
            parser.error("Single-image output must use the .png extension")
        extra = ["--limit", args.limit] if args.limit is not None else []
        if args.domain == "fer":
            if args.seed_key:
                extra += ["--seed-key", args.seed_key]
            call(
                FER / "run_fer.py",
                [
                    "--project",
                    M3,
                    "--sdk",
                    sdk,
                    "--policy",
                    args.policy or "extended",
                    "--input",
                    args.input,
                    "--output",
                    args.output,
                    "--threads",
                    args.threads,
                    *extra,
                ],
                env,
            )
        else:
            if args.policy not in (None, "m3") or args.seed_key:
                parser.error("--policy and --seed-key apply to --domain fer")
            call(
                M3 / "v2/anonymize_v2.py",
                [
                    "--input",
                    args.input,
                    "--output",
                    args.output,
                    "--model-root",
                    sdk,
                    "--profile",
                    "adaptive",
                    "--domain",
                    "standard",
                    "--threads",
                    args.threads,
                    "--adaptive-config",
                    M3 / "results/adaptive_m3/frozen_config.json",
                    "--bank",
                    sdk / "results/v2_pilot20/identity_bank.npz",
                    *extra,
                ],
                env,
            )
    elif args.command == "classifier-test":
        call(EXPRESSION / "fer_classifier_test.py", ["launch", "PrivateTest"], env)
    elif args.command == "evaluate-fer":
        fer_study(args, work, env)
    elif args.command == "evaluate-pins":
        if archive:
            env["M3_PINS_ARCHIVE"] = str(archive)
        call(PINS / "pins105_protocol.py", env=env)
        call(PINS / "pins105_evaluate.py", ["launch", args.workers], env)
        for policy in ("guarded", "protected", "structure", "extended"):
            env["FER_M3_LOWRES_POLICY"] = policy
            call(BENCH / "lowres_pins_check.py", ["launch", args.workers], env)
    elif args.command == "evaluate-hq":
        extra = ["--limit", args.limit] if args.limit is not None else []
        call(BENCH / "hq_evaluate.py", ["--archive", archive, *extra], env)


if __name__ == "__main__":
    main()

