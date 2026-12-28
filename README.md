<h1 align="center">面向智能座舱的隐私保护人脸表情识别</h1>

<p align="center"><em>Privacy-Preserving Facial Expression Recognition for Intelligent Cockpits</em></p>

<p align="center">
  <a href="#实验结果">实验结果</a> &nbsp;·&nbsp;
  <a href="#匿名化方法对比">方法对比</a> &nbsp;·&nbsp;
  <a href="#系统架构">系统架构</a> &nbsp;·&nbsp;
  <a href="#运行指南">运行指南</a> &nbsp;·&nbsp;
  <a href="modules/anonymization/m3/THIRD_PARTY.md">模型与数据来源</a>
</p>

系统替换人脸的身份特征，同时保留眼睑、嘴角等区域的表情线索。我们将原图与匿名图逐一配对，分别测量原身份被识别的比例和表情预测保持一致的比例。

![三组原图与匿名图。CelebA-HQ 样例前后均预测为高兴，Pins 样例与原身份的余弦相似度从 0.736 降到 0.058，FER-2013 样例仍预测为愤怒。](docs/figures/pairs.png)

在 Pins 标准分辨率测试中，原身份识别率从 **99.05% 降至 1.90%**。在 CelebA-HQ 的 300 对图像上，独立表情识别器测得的表情一致率为 **87.67%**。

## 实验结果

| 评价指标 | 标准分辨率 · 自适应眼口融合 | 48 × 48 · 扩展身份搜索 |
| :--- | ---: | ---: |
| 身份测试集 | Pins · 210 张 | Pins · 105 张 |
| 原图身份识别率 ↑ | 99.05%（208/210） | 99.05%（104/105） |
| **匿名图原身份识别率 ↓** | **1.90%（4/210）** | **6.67%（7/105）** |
| 表情测试集 | CelebA-HQ · 300 对 | FER-2013 · 120 对 |
| **独立表情一致率 ↑** | **87.67%（263/300）** | **64.17%（77/120）** |
| 表情有效配对率 ↑ | 100%（300/300） | 98.33%（118/120） |

**表情一致率（ECR）** 统计原图和匿名图被独立 RAF 模型预测为同一表情的比例。**分类准确率** 则比较模型预测与人工标签。两项指标均以全部输入为分母，未能形成有效配对的样本不计为命中。

在 FER-2013 六类均衡留出集上，ViT 对原图和匿名图的分类准确率分别为 **76.67%**（92/120）和 **74.17%**（89/120）。ViT 也参与匿名化候选筛选，因此表情保留效果以独立 RAF 的结果为准。

<details>
<summary><strong>样本构成</strong> · 如何理解两组表情一致率的差异</summary>

在 CelebA-HQ 上，RAF 将 300 张原图中的 281 张预测为高兴或中性，其中 260 张在匿名后保持相同预测。其余 19 张中有 3 张保持一致。

FER-2013 留出集按人工标签均衡抽取愤怒、恐惧、高兴、中性、悲伤和惊讶各 20 张。两组实验的表情分布、分辨率和匿名化策略均有差异，单凭总一致率无法判断分辨率的独立影响。

</details>

<details>
<summary><strong>低分辨率策略对比</strong> · 为什么选择扩展身份搜索</summary>

在固定的 120 张 FER-2013 图像与 105 张 Pins 低分辨率查询图像上比较两种策略。

| 匿名化策略 | ViT 匿名图分类准确率 ↑ | RAF 表情一致率 ↑ | SFace 原身份识别率 ↓ |
| :--- | ---: | ---: | ---: |
| 局部结构保留 | 72.50%（87/120） | 64.17%（77/120） | 6.67%（7/105） |
| **扩展身份搜索** | **74.17%（89/120）** | 64.17%（77/120） | 6.67%（7/105） |

扩展搜索使 ViT 多判对 2 张图像，独立表情一致率和原身份识别率均持平。低分辨率推理因此默认使用 `extended`。

</details>

<details>
<summary><strong>识别器对比</strong> · Pins 身份检索与 FER-2013 七类表情分类</summary>

**身份检索**使用同一组 105 个身份，每人 6 张注册图、2 张查询图。ArcFace 参与生成，SFace 在独立的特征空间中检索原身份。

| 特征与检索方法 | 正确数 | 原图 Top-1 ↑ |
| :--- | ---: | ---: |
| Eigenfaces / PCA | 18/210 | 8.57% |
| HOG + 余弦原型 | 32/210 | 15.24% |
| LBPH | 35/210 | 16.67% |
| ArcFace | 210/210 | 100.00% |
| **SFace 独立评价** | **208/210** | **99.05%** |

**七类表情分类**使用 FER-2013 PrivateTest 的 3,589 张原图，与上方 120 对匿名化留出样本分开统计。

| 分类器 | 准确率 ↑ | Macro-F1 ↑ |
| :--- | ---: | ---: |
| HOG + 线性 SVM | 40.74% | 0.3399 |
| FERPlus CNN | 57.31% | 0.4840 |
| **ViT** | **71.75%** | **0.7146** |

</details>

## 匿名化方法对比

![同一张 CelebA-HQ 人脸依次采用高斯模糊、马赛克、眼部遮挡和自适应眼口融合。](docs/figures/methods.png)

在同一套测试设置下，Pins 的 210 张查询图用于身份检索，CelebA-HQ 的 300 对图像用于表情评价。高斯模糊的标准差按人脸框短边的比例设置。

| 处理方法 | 原身份识别率 ↓ | 身份有效率 ↑ | RAF 表情一致率 ↑ | 表情有效率 ↑ |
| :--- | ---: | ---: | ---: | ---: |
| 高斯模糊 2% | 99.52% | 100% | 88.00% | 100% |
| 高斯模糊 4% | 79.05% | 98.10% | 65.00% | 100% |
| 高斯模糊 10% | 0.48% | 19.05% | 6.67% | 27.33% |
| 马赛克 24 格 | 12.38% | 18.57% | 60.67% | 91.00% |
| 眼部遮挡 | 51.43% | 95.24% | 84.67% | 99.00% |
| **自适应眼口融合** | **1.90%** | **100%** | **87.67%** | **100%** |

高斯模糊强度提高到 10% 后，210 张查询图中仅 40 张能够完成身份检索。自适应眼口融合保留了全部 210 张有效查询，其中 4 张匹配到原身份。

## 系统架构

系统按样本 ID 配对原图与匿名图，再将同一对图像分别送入身份检索和表情分类两条支路。两条支路各自固定模型和预处理设置。

![系统总览。原始人脸经检测、对齐和身份重构后，原图与匿名图按样本编号配对，再进入 SFace 和 ViT、RAF 两条评价支路。](docs/figures/overview.png)

### 人脸身份识别

SFace 将对齐后的人脸编码为 128 维单位向量。每个身份的 6 张注册图共同构成一个类别原型。原图和匿名图分别与同一组 105 个原型计算余弦相似度，得分最高的类别作为 Top-1 预测。

![共享 SFace 编码器、注册图库及原图与匿名图的双查询路径。](docs/figures/identity.png)

[图库构建](modules/identity/pins105_protocol.py) · [身份检索](modules/identity/pins105_evaluate.py) · [低分辨率复核](evaluation/benchmarks/lowres_pins_check.py)

### 人脸匿名化

ArcFace 提取源身份特征，系统混合四个与源身份相似度较低的候选向量，再由 InSwapper 生成人脸。眼口软掩模与局部明暗补偿保留表情细节。低分辨率图像经 ViT 复核后，若表情预测发生变化，系统会搜索更多替代身份。

![匿名化流程。身份混合、正交投影与身份排斥生成候选向量，眼口融合和结构补偿后进行双重身份筛选、表情复核与补搜。](docs/figures/anonymisation.png)

[身份重构](modules/anonymization/m3/v2/swap_core.py) · [自适应眼口融合](modules/anonymization/m3/v2/adaptive.py) · [扩展身份搜索](modules/anonymization/fer_adaptive/fer_structure_policy.py)

### 人脸表情识别

ViT 将 224 × 224 的图像切分为 196 个图像块，加入分类标记后送入 12 层 Transformer，输出七类表情概率。独立 RAF 支路接收 112 × 112 的对齐人脸，单独计算匿名化前后的表情一致率。

![ViT 图像分块、多头注意力、残差连接、七类分类头及独立 RAF 一致率计算支路。](docs/figures/expression.png)

[ViT 推理](modules/anonymization/m3/v2/vit_emotion.py) · [七类分类测试](modules/expression/fer_classifier_test.py) · [表情模型训练](modules/expression/source/README.md)

## 运行指南

CPU 推理环境使用 **Python 3.10** 和 **ONNX Runtime**。在独立虚拟环境中安装表情训练依赖，可避免 NumPy 和 Pillow 版本冲突。

```bash
git clone https://github.com/zhanda-li/face-anonymisation.git
cd face-anonymisation
python -m venv .venv

# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# Linux / macOS
# source .venv/bin/activate

python -m pip install -r requirements-cpu.txt
python run.py --help
```

### 准备本地模型

仓库包含推理、训练和评价代码。模型权重、身份采样库及测试图像需按[第三方资源说明](modules/anonymization/m3/THIRD_PARTY.md)另行准备。下文用 `path/to/face_project` 代表本地资产目录。

<details>
<summary><strong>模型目录、身份库格式与数据集</strong></summary>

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

`identity_bank.npz` 需包含名为 `embeddings` 的二维数组，每行是一个 512 维单位身份向量。对每个输入至少需要四个余弦相似度低于 0.2 的候选。

| 数据集 | 实验用途 | 数据格式 |
| --- | --- | --- |
| Pins | 105 类注册图库、标准查询和 48×48 身份评价 | [身份图像归档](https://www.kaggle.com/datasets/hereisburak/pins-face-recognition) |
| FER-2013 | 七类原图分类和低分辨率匿名化 | [表情图像归档](https://www.kaggle.com/datasets/msambare/fer2013)，按 train/test 与类别组织 |
| CelebA-HQ | 300 张标准分辨率匿名化配对 | 本地图像归档 `archive(1).zip` |

</details>

首次运行前，用本地资产生成校验清单。后续推理会检查文件大小与 SHA-256。

```bash
python configure_assets.py --sdk "path/to/face_project"
```

### 生成匿名图像

```bash
# 标准分辨率 · 自适应眼口融合
python run.py infer --sdk "path/to/face_project" --input face.jpg --output runs/standard/face.png --domain standard

# 低分辨率 · 扩展身份搜索
python run.py infer --sdk "path/to/face_project" --input face48.jpg --output runs/fer/face.png --domain fer --policy extended
```

输出包括匿名 PNG 图像及 `run_log.csv`。日志记录生成状态、身份相似度和融合参数。

<details>
<summary><strong>批量推理与策略参数</strong></summary>

```bash
python run.py infer --sdk "path/to/face_project" --input faces/ --output runs/batch/ --domain fer --policy extended --threads 2
```

`--input` 支持目录或 ZIP。用 `--limit N` 限制批量大小，用 `--seed-key` 指定可复现的样本标识。

| 策略参数 | 算法 |
| --- | --- |
| `m3` | 自适应眼口融合 |
| `shortlist4` | FERPlus 前四候选 ViT 复核 |
| `guarded` | ViT 复核与补搜 |
| `protected` | 二次约束搜索 |
| `structure` | 局部结构保留 |
| `extended` | 扩展身份搜索 |

</details>

<details>
<summary><strong>表情分类、配对评价与指标复算</strong></summary>

在 FER-2013 PrivateTest 上运行七类原图分类。

```bash
python run.py classifier-test --sdk "path/to/face_project" --archive "path/to/fer2013.zip" --work-dir runs/classification
```

下列命令还需要对应的本地协议文件。逐图预测记录、身份清单、测试集划分和实验归档由使用者在本地管理。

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

</details>

[评价脚本](evaluation/benchmarks) · [指标定义](docs/系统架构与评价.md) · [第三方资源](modules/anonymization/m3/THIRD_PARTY.md) · [返回顶部](#top)
