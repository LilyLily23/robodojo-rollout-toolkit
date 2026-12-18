"""Stream SAFE/ActProbe scores and turn them into execution-prefix decisions."""

from time import monotonic_ns

import numpy as np
import torch

from data import HEADS, PLAN_LENGTH, bf16_float
from model import TASKS, action_features, load_weights, normalize


class OnlineProbe:
    def __init__(self, weights, task):
        checkpoint, self.models = load_weights(weights)
        self.config = checkpoint["config"]
        if self.config["baseline"] or tuple(checkpoint["heads"]) != HEADS or tuple(checkpoint["tasks"]) != TASKS:
            raise ValueError("Expected compatible event-probe weights")
        self.scales = {name: tuple(t.numpy() for t in pair) for name, pair in checkpoint["scaling"].items()}
        self.task = torch.tensor([TASKS.index(task)])
        self.states = [None] * len(self.models)
        self.step = None
        self.plan = None

    @torch.inference_mode()
    def score(self, path, step):
        if (self.step is None and step != 0) or (self.step is not None and not 0 < step - self.step <= PLAN_LENGTH):
            raise ValueError(f"Unexpected query step {step} after {self.step}")
        start = monotonic_ns()
        with np.load(path, allow_pickle=False) as packet:
            plan = packet["predicted_actions"].astype(np.float32)
            hidden = None if self.config["route"] == "ActProbe" else bf16_float(packet["ae_pooled"][-1])
        if plan.shape != (PLAN_LENGTH, 14) or not np.isfinite(plan).all():
            raise ValueError(f"Invalid action packet {path}")
        action = None
        if self.config["route"] != "SAFE-LSTM":
            enhanced = self.config["enhanced_action"]
            key = "dynamics" if enhanced else "acm"
            action = torch.from_numpy(normalize(action_features(plan, step, enhanced), *self.scales[key]))[None, None]
        hidden_tensor = None
        if hidden is not None:
            if hidden.shape != (10, 1024) or not np.isfinite(hidden).all():
                raise ValueError(f"Invalid hidden packet {path}")
            key = self.config["hidden"]
            pooled = hidden[-1] if key == "ae_last" else hidden.mean(axis=0)
            hidden_tensor = torch.from_numpy(normalize(pooled, *self.scales[key]))[None, None]
        total = np.zeros(len(HEADS))
        states = []
        for model, state in zip(self.models, self.states, strict=True):
            output, current = model(action, hidden_tensor, self.task, state)
            total += output.sigmoid()[0, 0].numpy()
            states.append(current)
        average = total / len(self.models)
        if not np.isfinite(average).all():
            raise ValueError(f"Nonfinite probe scores for {path}")
        overlap = 0 if self.step is None else PLAN_LENGTH - (step - self.step)
        # Log native plan overlap in the original action units. An adaptive-cadence
        # calibration is required before it can participate in a decision.
        tce = float(np.mean((plan[:overlap] - self.plan[-overlap:]) ** 2)) if overlap else None
        self.step, self.plan, self.states = step, plan, states
        return {"risk": {head: float(value) for head, value in zip(HEADS, average, strict=True)
                         if head != "terminal" or self.config["terminal_weight"]},
                "score_start_monotonic_ns": start, "score_ready_monotonic_ns": monotonic_ns(),
                "tce_overlap_steps": overlap, "tce_raw_mse": tce}


class Cadence:
    def __init__(self, cutoff_25, cutoff_50, *, hysteresis=True, fixed_prefix=None):
        if not all(0 <= value <= 1 for value in (cutoff_25, cutoff_50)):
            raise ValueError("Invalid risk thresholds")
        if fixed_prefix is not None and not 1 <= fixed_prefix <= PLAN_LENGTH:
            raise ValueError("Fixed prefix must be in [1, 50]")
        self.cutoff_25 = cutoff_25
        self.cutoff_50 = cutoff_50
        self.hysteresis = hysteresis
        self.fixed_prefix = fixed_prefix
        self.previously_high = False

    def choose(self, risk):
        if self.fixed_prefix is not None:
            return self.fixed_prefix, "fixed"
        high = risk["a50"] > self.cutoff_50
        hold = self.hysteresis and self.previously_high
        self.previously_high = high
        if high:
            return (10, "a25_and_a50") if risk["a25"] > self.cutoff_25 else (25, "a50")
        return (25, "hysteresis") if hold else (50, "low_risk")
