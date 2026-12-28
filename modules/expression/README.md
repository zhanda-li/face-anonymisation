# 人脸表情识别

统一标签顺序为 angry、disgust、fear、happy、neutral、sad、surprise。ViT 用于七类表情分类和候选复核，RAF 用对齐人脸提供独立 ECR，FERPlus 八类概率用于候选排序。

- `fer_classifier_test.py`：FER-2013 PrivateTest 分类、逐类统计及 Macro-F1。
- `source/`：七类训练、数据加载、推理、评估及模型配置。
- `../anonymization/m3/v2/vit_emotion.py`：冻结 ViT 推理。
- `../../evaluation/benchmarks/`：匿名前后配对评价及策略对比。

根目录执行 `python run.py classifier-test --sdk ... --archive ...` 或 `python run.py evaluate-fer --sdk ... --archive ...`。训练示例见 `source/README.md`。


