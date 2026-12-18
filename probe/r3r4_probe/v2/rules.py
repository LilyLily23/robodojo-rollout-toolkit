"""Streaming decision rule shared by q50 replay and live execution."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Rule:
    trigger: str
    short: int
    medium: int
    near_scale: float
    budget: float


def decision_signals(risk, trigger):
    a50 = risk["a50"]
    near = risk["a25"]
    if trigger == "timing":
        a50 = .55 * a50 + .45 * np.maximum(risk["a11_25"], risk["a26_50"])
        near = .65 * near + .35 * risk["a11_25"]
    elif trigger == "active_discount":
        a50 = a50 * (1 - .55 * risk["active"])
    elif trigger == "onset_contrast":
        a50 = a50 - .45 * risk["active"]
    elif trigger != "a50":
        raise ValueError(f"Unrecognized risk trigger {trigger}")
    return a50, near


def prefixes(rule, cutoff, risk):
    signal, near = decision_signals(risk, rule.trigger)
    sufficiently_near = near > rule.near_scale * np.maximum(risk["a50"], .001)
    return np.where(signal > cutoff, np.where(sufficiently_near, rule.short, rule.medium), 50)
