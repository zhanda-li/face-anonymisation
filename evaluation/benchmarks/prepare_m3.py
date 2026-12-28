"""课程联合评价的路径配置，数据、权重和运行缓存均可独立指定。"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PACKAGE = ROOT.parents[1]
PROJECT = Path(os.environ.get("M3_BENCH_PROJECT", PACKAGE / "modules/anonymization/m3")).resolve()
SOURCE = Path(os.environ.get("M3_BENCH_SDK", PROJECT / "face_project")).resolve()
WORK = Path(os.environ.get("M3_BENCH_WORK", PACKAGE / "runs")).resolve()
FER = Path(os.environ.get("M3_FER_ARCHIVE", SOURCE.parent / "fer2013_upstream.zip")).resolve()
RECORDS = PACKAGE / "evaluation/records"
CODE = SOURCE
# 两个识别模块与匿名化候选策略共用冻结的权重接口。
for directory in (PACKAGE / "modules/anonymization/fer_adaptive", PACKAGE / "modules/identity"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
WORK.mkdir(exist_ok=True, parents=True)
