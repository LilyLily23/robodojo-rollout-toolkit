"""Feature transforms shared by the training and streaming paths."""

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

sys.path.append(str(Path(__file__).resolve().parents[1]))
from model import TASKS, action_features

HEADS = ("a10", "a25", "a50", "active", "terminal", "a11_25", "a26_50", "pre100")
BLOCKS = {
    "plan": (("plan", 0),),
    "history": (("history", 0),),
    "safe": (("ae", 0),),
    "safe_mean": (("ae_mean", 0),),
    "safe_slots": (("ae", 64), ("ae_slots", 32)),
    "vlm": (("vlm_combined", 48),),
    "vlm_dual": (("vlm_last", 48),),
    "vlm_mid": (("vlm_mid", 48),),
    "vlm_both": (("vlm_last", 32), ("vlm_mid", 32)),
    "fusion": (("ae", 64), ("vlm_last", 40), ("plan", 0)),
    "fusion_slots": (("ae_slots", 32), ("vlm_last", 40), ("plan", 0)),
}


def plan_signal(plan, clock):
    return action_features(plan, clock, True)[..., :-1]


def history_signal(plan, clock):
    previous = plan_signal(plan, clock)
    drift = plan[..., -1, :] - plan[..., 0, :]
    last = plan[..., -1, :]
    present = (np.asarray(clock) > 0).astype(np.float32)[..., None]
    return np.concatenate([previous, drift, last, present], axis=-1)


def vlm_combined(value):
    return np.stack((value[..., 0, :], (value[..., 1, :] + value[..., 2, :]) / 2, value[..., 3, :]), axis=-2)


def phase_signal(clock):
    t = np.asarray(clock, dtype=np.float32) / 1200.
    return np.stack((t, t * t, np.sqrt(t), np.log1p(12 * t)), axis=-1).astype(np.float32, copy=False)


@dataclass(frozen=True)
class Setting:
    bank: str
    arch: str = "lstm"
    width: int = 48
    dropout: float = .16
    lr: float = .0015
    pre: float = .25
    state: float = .20
    focal: float = 0.
    legacy: float = 0.
    legacy_reviewed: bool = False
    legacy_pretrain: int = 0
    weak_empty: float = 0.
    temporal_delta: bool = True

    @property
    def name(self):
        parts = [self.bank, self.arch, str(self.width)]
        if (self.dropout, self.lr) != (.16, .0015):
            parts.extend([f"d{self.dropout:g}", f"lr{self.lr:g}"])
        for key, default in (("pre", .25), ("state", .20), ("focal", 0.), ("legacy", 0.), ("weak_empty", 0.)):
            value = getattr(self, key)
            if value != default:
                parts.append(f"{key}{value:g}")
        if not self.temporal_delta:
            parts.append("absolute")
        if self.legacy_reviewed:
            parts.append("legacy_visual")
        if self.legacy_pretrain:
            parts.append(f"legacy_warm{self.legacy_pretrain}")
        return "-".join(parts)


class RiskNetwork(nn.Module):
    def __init__(self, config, width_in):
        super().__init__()
        self.config = config
        self.task = nn.Embedding(len(TASKS), 8)
        self.encode = nn.Sequential(nn.Linear(width_in, config.width), nn.LayerNorm(config.width), nn.GELU())
        width = config.width * (2 if config.temporal_delta else 1) + 12
        self.memory = nn.LSTM(width, config.width, batch_first=True) if config.arch == "lstm" else (
            nn.GRU(width, config.width, batch_first=True) if config.arch == "gru" else None)
        self.readout = nn.Sequential(nn.Linear(width + (config.width if self.memory else 0), config.width),
                                     nn.GELU(), nn.Dropout(config.dropout), nn.Linear(config.width, len(HEADS)))

    def forward(self, value, phase, task, carry=None):
        encoded = self.encode(value)
        parts = [encoded, phase, self.task(task)[:, None].expand(-1, phase.shape[1], -1)]
        if self.config.temporal_delta:
            initial = encoded[:, :1] if carry is None else carry[0]
            prior = torch.cat([initial, encoded[:, :-1]], dim=1)
            parts.append(encoded - prior)
        observed = torch.cat(parts, dim=-1)
        tape = None
        inputs = [observed]
        if self.memory:
            state, tape = self.memory(observed, None if carry is None else carry[1])
            inputs.append(state)
        return self.readout(torch.cat(inputs, dim=-1)), (encoded[:, -1:], tape)


def transform(value, projector):
    centered = np.clip((np.asarray(value, dtype=np.float32) - projector["center"]) / projector["scale"], -7, 7)
    basis = projector.get("basis")
    if basis is None:
        return centered
    return np.clip((centered @ basis) / projector["basis_scale"], -7, 7)


def flatten_blocks(record, config, transforms):
    parts = []
    for name, _ in BLOCKS[config.bank]:
        value = vlm_combined(record["vlm_last"]) if name == "vlm_combined" else record[name]
        projectors = transforms[name]
        if len(projectors) == 1:
            parts.append(transform(value, projectors[0]))
        else:
            parts.extend(transform(value[..., i, :], p) for i, p in enumerate(projectors))
    return np.concatenate(parts, axis=-1)
