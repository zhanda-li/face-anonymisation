# 人脸匿名化

标准路径通过 YuNet 检测、ArcFace 编码、四身份混合、InSwapper 生成与自适应眼口融合选择满足身份约束的匿名图。低分辨率路径加入 ViT 复核、双相似度约束及局部结构补偿。

- `m3/v2/swap_core.py`：人脸对齐、替代身份计算、生成及软掩模融合。
- `m3/v2/adaptive.py`：生成候选、身份约束、FERPlus 概率距离排序。
- `m3/v2/evaluation_v2.py`：YuNet、SFace、独立 RAF 推理和图像读写。
- `fer_adaptive/run_fer.py`：低分辨率推理入口与策略调度。
- `fer_adaptive/fer_top4_policy.py`：候选短名单与 ViT 复核。
- `fer_adaptive/fer_fallback_policy.py`：二次搜索与身份约束。
- `fer_adaptive/fer_structure_policy.py`：局部明暗补偿和扩展身份搜索。

根目录使用 `python run.py infer --sdk ... --input ... --output ... --domain fer --policy extended` 生成低分辨率匿名图，标准图使用 `--domain standard`。

标准与低分辨率 ArcFace 配对余弦上限分别为 0.05 和 0.25。追加搜索采用 SFace 相似度约束，随机种子由样本标识推导。各模块按 PNG 与样本标识交接。


