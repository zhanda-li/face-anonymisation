import numpy as np

from expression.ferplus import attach_soft_targets


def test_ferplus_soft_targets_fallback_and_duplicate_average() -> None:
    probabilities = np.asarray(
        [
            [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            [0.2, 0.0, 0.0, 0.0, 0.8, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    fallback = np.asarray([False, False, True])
    rows = [
        {
            "hard_label": "disgust",
            "ferplus_row_id": 2,
            "ferplus_row_ids": "2",
        },
        {
            "hard_label": "neutral",
            "ferplus_row_id": 0,
            "ferplus_row_ids": "0|1",
        },
    ]
    targets, fallback_count = attach_soft_targets(rows, probabilities, fallback)
    assert fallback_count == 1
    assert targets[0, 1] == 1.0
    assert targets[1, 4] == 0.9
    assert np.allclose(targets.sum(axis=1), 1.0)
