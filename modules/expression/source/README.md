# 表情分类训练与测试

从本目录安装依赖并运行测试。

~~~bash
python -m pip install -e ".[ml,dev]"
python -m pytest -q tests/test_labels.py tests/test_expression_config.py tests/test_expression_data.py tests/test_expression_ferplus.py tests/test_expression_group_ensemble.py
~~~

以上测试覆盖标签、配置、数据处理、FERPlus 软标签与模型集成。推荐使用 NumPy 2.x 运行测试，旧版 NumPy 下的浮点数精确比较可能导致软标签测试失败。模型测试还需要 timm。历史鲁棒性实验依赖单独的 anonymization.transforms 接口，该接口未包含在源码包内。

将 FER-2013 按 `train/<类别>` 和 `test/<类别>` 组织。训练脚本根据 YAML 配置选择模型、优化器及数据增强。配置示例位于 [configs/expression](configs/expression)。

~~~bash
python -m expression.train --config configs/expression/baseline_cnn.yaml --data-root "path/to/fer2013" --output-dir outputs/expression/cnn
~~~

[返回项目文档](../../../README.md)
