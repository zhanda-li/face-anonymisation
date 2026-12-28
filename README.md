# 面向智能座舱的隐私保护人脸表情识别

Privacy-Preserving Facial Expression Recognition for Intelligent Cockpits

本项目实现人脸身份识别、人脸匿名化和人脸表情识别。原始图像经身份重构与局部表情保留后生成匿名图像，身份模型与表情模型分别对配对图像开展识别，联合评价个人身份信息隐藏程度和表情保留能力。

## 1. 系统与目录

~~~mermaid
flowchart LR
    X["原始图像"] --> G["人脸匿名化"]
    G --> Y["匿名图像"]
    X --> I["SFace 身份检索"]
    Y --> I
    X --> E["ViT / RAF 表情识别"]
    Y --> E
    I --> P["原图与匿名图的身份准确率"]
    E --> U["表情一致率与分类准确率"]
    classDef priv fill:#e5effb,stroke:#3468a0,color:#173059
    classDef util fill:#e1f5ec,stroke:#278164,color:#154537
    classDef gen fill:#fff1dc,stroke:#bb7739,color:#693d13
    class I,P priv
    class E,U util
    class G,Y gen
~~~

| 任务 | 方法与功能 |
| --- | --- |
| 人脸身份识别 | SFace 归一化特征、固定注册图库与 Top-1 原型检索 |
| 人脸匿名化 | ArcFace 替代身份、InSwapper 人脸生成、眼口融合和扩展身份搜索 |
| 人脸表情识别 | ViT 七类分类、RAF 表情一致率、模型训练与分类比较 |

[系统架构与评价方法](docs/系统架构与评价.md) · [身份识别](modules/identity/README.md) · [人脸匿名化](modules/anonymization/README.md) · [表情分类](modules/expression/README.md)

## 2. 安装与快速检查

CPU 推理依赖按 Python 3.10 配置。表情训练使用独立虚拟环境，避免 NumPy 和 Pillow 版本冲突。

~~~bash
git clone https://github.com/zhanda-li/face-anonymisation.git
cd face-anonymisation
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# Linux / macOS 使用 source .venv/bin/activate
python -m pip install -r requirements-cpu.txt
python run.py --help
~~~

Python 3.10 及以上版本可查看命令帮助。`modules/` 包含算法实现，`pipeline/` 负责资产检查和推理集成，`evaluation/benchmarks/` 提供评价脚本。

## 3. 本地模型与数据

仓库提供源码、配置和运行说明。使用者在本地准备获授权的模型、身份库与图像。`--sdk` 指向下列目录。

```text
face_project/
├── models/
│   ├── arcface_w600k_r50.onnx
│   ├── inswapper_128.onnx
│   ├── inswapper_128.emap.npy
│   ├── yunet.onnx
│   ├── sface.onnx
│   ├── expression.onnx
│   ├── emotion_ferplus.onnx
│   ├── vit_fer2013.onnx
│   ├── vit_config.json
│   └── vit_preprocessor_config.json
└── results/v2_pilot20/identity_bank.npz
```

`identity_bank.npz` 需包含名为 `embeddings` 的二维数组，每行是一个 512 维单位身份向量。对每个输入至少需要四个余弦相似度低于 0.2 的候选。确认本地资产来源和版本后运行下列命令，记录文件大小和 SHA-256，供后续推理检查本地文件是否变化。

~~~bash
python configure_assets.py --sdk "path/to/face_project"
~~~

数据集按各自的授权条件获取，具体模型与数据来源见[第三方资源](modules/anonymization/m3/THIRD_PARTY.md)。

| 数据集 | 实验用途 | 数据格式 |
| --- | --- | --- |
| Pins | 105 类注册图库、标准查询和 48×48 身份评价 | [身份图像归档](https://www.kaggle.com/datasets/hereisburak/pins-face-recognition) |
| FER-2013 | 七类原图分类和低分辨率匿名化 | [表情图像归档](https://www.kaggle.com/datasets/msambare/fer2013)，按 train/test 与类别组织 |
| CelebA-HQ | 300 张标准分辨率匿名化配对 | 本地图像归档 `archive(1).zip` |

## 4. 系统运行

### 4.1 人脸匿名化

在源码根目录执行以下命令，将 SDK 与图像路径替换为本地路径。

```bash
# 标准分辨率：自适应眼口融合
python run.py infer --sdk "path/to/face_project" --input face.jpg --output runs/standard/face.png --domain standard

# 低分辨率：扩展身份搜索
python run.py infer --sdk "path/to/face_project" --input face48.jpg --output runs/fer/face.png --domain fer --policy extended

# 目录或 ZIP 批量生成
python run.py infer --sdk "path/to/face_project" --input faces/ --output runs/batch/ --domain fer --policy extended --threads 2
```

输出为匿名 PNG 及 `run_log.csv`，日志记录生成状态、身份相似度和融合参数。支持 `--limit N` 限制批量大小，`--seed-key` 指定实验样本标识。

| 策略参数 | 算法 |
| --- | --- |
| `m3` | 自适应眼口融合 |
| `shortlist4` | FERPlus 前四候选 ViT 复核 |
| `guarded` | ViT 复核与补搜 |
| `protected` | 二次约束搜索 |
| `structure` | 局部结构保留 |
| `extended` | 扩展身份搜索 |

标准分辨率使用自适应融合，FER 低分辨率默认使用扩展身份搜索。

### 4.2 表情模型训练与测试

[表情训练说明](modules/expression/source/README.md)包括 CNN 训练命令和单元测试。ViT 七类分类可直接对本地 FER-2013 归档运行。

~~~bash
python run.py classifier-test --sdk "path/to/face_project" --archive "path/to/fer2013.zip" --work-dir runs/classification
~~~

### 4.3 需要实验协议的评价

下列入口配合本地实验文件使用。逐图预测、身份清单、测试集划分、实验归档和模型权重均不随源码发布。

| 入口 | 本地依赖 |
| --- | --- |
| `evaluate-pins` | Pins 图像、模型及 `evaluation/records/Pins105测试协议.csv` |
| `evaluate-fer` | FER-2013、模型及 `evaluation/records/` 下对应的样本划分协议 |
| `evaluate-hq` | CelebA-HQ、模型及 `evaluation/records/CelebAHQ_protocol.csv` |
| `verify` | `evaluation/records/` 下的完整预测记录和核验文件 |
| `verify-original-archive` | 匿名化实验归档及配套校验清单 |
| `joint` | 完整实验 SDK、审计文件及原始评测清单 |

~~~bash
python run.py evaluate-pins --sdk "path/to/face_project" --archive "path/to/pins.zip" --work-dir runs/identity
python run.py evaluate-fer --sdk "path/to/face_project" --archive "path/to/fer2013.zip" --cohort confirmation --work-dir runs/fer
python run.py evaluate-hq --sdk "path/to/face_project" --archive "path/to/archive(1).zip" --work-dir runs/hq
~~~

[评价脚本](evaluation/benchmarks)还支持高斯模糊、马赛克、眼部遮挡等方法对比。对原图与匿名图使用相同的识别器和测试设置，分别计算原图身份准确率、匿名图身份准确率及表情一致率。
