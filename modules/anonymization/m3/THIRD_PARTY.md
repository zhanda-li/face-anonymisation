# 第三方来源

| 组件 | 来源和用途 |
|---|---|
| ArcFace | [Deng 等，CVPR 2019](https://openaccess.thecvf.com/content_CVPR_2019/html/Deng_ArcFace_Additive_Angular_Margin_Loss_for_Deep_Face_Recognition_CVPR_2019_paper.html)。身份特征提取和候选约束。 |
| InSwapper | [InsightFace](https://github.com/deepinsight/insightface)。冻结 ONNX 权重用于身份替换；权重的授权条件见上游说明。原档案中 ArcFace 和 InSwapper 的文件来源为 FaceFusion assets 镜像，采用文件哈希识别版本。 |
| YuNet、SFace、RAF 表情模型 | [OpenCV Zoo](https://github.com/opencv/opencv_zoo)。分别用于检测、独立身份验证和表情对照。仓库中的 `third_party/expression_reference.py` 保留原版权声明，配套许可证在 `third_party/OpenCV_LICENSE`。 |
| FERPlus | [Microsoft FERPlus](https://github.com/microsoft/FERPlus)、[ONNX Model Zoo](https://github.com/onnx/models/tree/main/validated/vision/body_analysis/emotion_ferplus)。用于 M3 的表情一致性排序。 |
| ViT 表情模型 | [trpakov/vit-face-expression](https://huggingface.co/trpakov/vit-face-expression)。主要表情评测； |
| FER-2013 | [FER-2013 数据归档](https://www.kaggle.com/datasets/msambare/fer2013)。低分辨率表情验证。 |
| Pins | [Pins Face Recognition](https://www.kaggle.com/datasets/hereisburak/pins-face-recognition)。冻结 SFace 类中心和身份验证。 |
| CelebA-HQ | [Karras 等，Progressive Growing of GANs](https://openreview.net/forum?id=Hk99zCeAb)。课程提供的 256×256 压缩档用于自然人脸评估和候选库。 |

请按各组件的原始许可使用代码和外置资产。
