import pytest

pytest.importorskip("torch")

from expression.robustness_eval import parse_models


def test_parse_robustness_models() -> None:
    models = parse_models(["clean=a.pt", "blur=b.pt"])
    assert set(models) == {"clean", "blur"}
