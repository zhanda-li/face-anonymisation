import pytest

torch = pytest.importorskip("torch")

import numpy as np

from expression.data import sample_weights


def test_class_weights_are_normalized_and_favor_rare_classes() -> None:
    weights = sample_weights(np.array([4000, 400, 4000, 4000, 4000, 4000, 4000]), 0.5)
    assert float(weights.mean()) == pytest.approx(1.0)
    assert float(weights[1]) > float(weights[0])
