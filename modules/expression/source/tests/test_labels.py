from common import LABEL_TO_INDEX, LABELS


def test_expression_label_set() -> None:
    assert len(LABELS) == 7
    assert len(set(LABELS)) == 7
    assert set(LABEL_TO_INDEX) == set(LABELS)
