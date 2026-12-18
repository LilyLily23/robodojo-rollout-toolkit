"""A/B cue targets with explicit recovery, censoring, and legacy label weights."""

from pathlib import Path
import sys

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))
from metrics import targets as original_targets
from features import HEADS


def build_targets(row, weak_empty=0.):
    label, mask = original_targets(row)
    n = len(label)
    values = np.zeros((n, len(HEADS)), dtype=np.float32)
    weights = np.zeros_like(values)
    values[:, :5], weights[:, :5] = label, mask
    clock = np.asarray(row["clocks"])
    if row["events"] or row["status"] == "labeled":
        future = np.array([event["a"] for event in row["events"]], dtype=int)[None, :] - clock[:, None]
        settled = ~label[:, 3].astype(bool)
        confidence = mask[:, 3]
        for column, minimum, maximum in ((5, 11, 25), (6, 26, 50), (7, 1, 100)):
            positive = ((future >= minimum) & (future <= maximum)).any(axis=1)
            observed = positive | (settled & (clock + maximum <= row["steps"]))
            values[:, column] = positive
            weights[:, column] = observed * confidence
    elif weak_empty and row["success"] and row["status"] == "automatic":
        for head, horizon in ((0, 10), (1, 25), (2, 50), (3, 0), (5, 25), (6, 50), (7, 100)):
            weights[:, head] = (clock + horizon <= row["steps"]) * weak_empty
    return values, weights
