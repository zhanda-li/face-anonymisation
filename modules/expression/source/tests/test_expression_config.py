from pathlib import Path

import yaml


def test_baseline_expression_config_is_valid() -> None:
    config_paths = (
        Path("configs/expression/baseline_cnn.yaml"),
        Path("configs/expression/improved_seresnet.yaml"),
    )

    for config_path in config_paths:
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        assert config["training"]["epochs"] > 0
        assert config["training"]["batch_size"] > 0
        assert 0 < config["data"]["validation_fraction"] < 1
        assert config["training"]["monitor_metric"] in {
            "val_accuracy",
            "val_macro_f1",
            "val_loss",
        }
