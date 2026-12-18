"""Causal per-query readouts with recurrent state that can be carried online."""

import numpy as np
import torch
from torch import nn

from data import HEADS

TASKS = ("build_tower", "fold_clothes", "make_kong", "pour_liquid_into_cup",
         "put_bottles_into_dustbin", "stack_bowls")


def action_features(plan, step, enhanced):
    """Use fixed predicted prefixes, independent of how many actions were later executed."""
    plan = np.asarray(plan, dtype=np.float32)
    parts = [np.sqrt(np.mean(plan ** 2, axis=(-2, -1)))[..., None]]
    if enhanced:
        for length in (10, 25, 50):
            prefix = plan[..., :length, :]
            delta = np.diff(prefix, axis=-2)
            for axes in (slice(0, 6), slice(6, 7), slice(7, 13), slice(13, 14)):
                position, velocity = prefix[..., axes], delta[..., axes]
                parts.extend([np.sqrt(np.mean(velocity ** 2, axis=(-2, -1)))[..., None],
                              np.sqrt(np.mean((position[..., -1, :] - position[..., 0, :]) ** 2,
                                              axis=-1))[..., None]])
    parts.append(np.asarray(step, dtype=np.float32)[..., None] / 1000)
    return np.concatenate(parts, axis=-1)


class Probe(nn.Module):
    def __init__(self, route, action_dim, ae_dim=1024, dropout=.15):
        super().__init__()
        self.route = route
        self.act = self.safe = None
        if route in ("ActProbe", "Fusion"):
            self.task_prior = nn.Embedding(len(TASKS), 64)
            self.act = nn.LSTM(action_dim, 32, batch_first=True)
            self.act_bridge = nn.Sequential(nn.Linear(action_dim + 32, 32), nn.ReLU())
        if route in ("SAFE-LSTM", "Fusion"):
            self.safe = nn.LSTM(ae_dim, 48, batch_first=True)
        width = {"ActProbe": 32, "SAFE-LSTM": 48, "Fusion": 24}[route]
        self.fusion = nn.Sequential(nn.Linear(80, 24), nn.GELU()) if route == "Fusion" else None
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(width, len(HEADS))

    def forward(self, action, hidden, task, state=None):
        act_state, safe_state = state if state is not None else (None, None)
        parts = []
        if self.act is not None:
            if act_state is None:
                h, c = self.task_prior(task).chunk(2, dim=-1)
                act_state = (h.unsqueeze(0).contiguous(), c.unsqueeze(0).contiguous())
            encoded, act_state = self.act(action, act_state)
            parts.append(self.act_bridge(torch.cat((encoded, action), dim=-1)))
        if self.safe is not None:
            encoded, safe_state = self.safe(hidden, safe_state)
            parts.append(encoded)
        representation = self.fusion(torch.cat(parts, dim=-1)) if self.fusion is not None else parts[0]
        return self.head(self.dropout(representation)), (act_state, safe_state)


def normalize(value, center, scale):
    return np.clip((value - center) / scale, -8, 8)


def load_weights(path, device="cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    config = checkpoint["config"]
    key = "dynamics" if config["enhanced_action"] else "acm"
    models = []
    for member in checkpoint["members"]:
        model = Probe(config["route"], len(checkpoint["scaling"][key][0])).to(device)
        model.load_state_dict(member)
        models.append(model.eval())
    return checkpoint, models
