"""Canonical facial-expression labels used across the project."""

LABELS = (
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise",
)

LABEL_TO_INDEX = {label: index for index, label in enumerate(LABELS)}
INDEX_TO_LABEL = {index: label for label, index in LABEL_TO_INDEX.items()}

if len(LABELS) != 7 or set(LABELS) != set(LABEL_TO_INDEX):
    raise RuntimeError("Invalid canonical label definition.")
