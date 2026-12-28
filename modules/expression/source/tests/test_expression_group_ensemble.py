import numpy as np
import pytest

pytest.importorskip("torch")

from expression.group_ensemble import average_members, parse_groups


def test_group_average_uses_equal_weights() -> None:
    """家族内平均必须保持等权，避免手工偏向某个 checkpoint。"""
    first = np.array([[1.0, 0.0], [0.2, 0.8]])
    second = np.array([[0.0, 1.0], [0.8, 0.2]])
    averaged = average_members([first, second])
    np.testing.assert_allclose(averaged, np.array([[0.5, 0.5], [0.5, 0.5]]))


def test_group_parser_requires_two_to_four_families() -> None:
    """家族数量过少时应立即报错，避免无意义的单模型选权。"""
    with pytest.raises(ValueError, match="2 到 4"):
        parse_groups(["family=a"])
