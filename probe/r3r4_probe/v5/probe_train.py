"""Train causal VLA-only readouts at the low trajectory false-alarm operating point."""

import argparse
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v4"))
from onset_train import HEADS, TASKS, ActiveData, ActiveNet, BANKS, Config, clock_features, infer, save_scores, stable_prob, targets
from onset_metric import Windows
from prepare import write_json
from token_views import VIEWS


BANKS.update({
    "visual_late": ("clock_features", "v12", "v14", "v16", "v18", "plan", "history"),
    "visual_middle": ("clock_features", "v7", "v9", "v12", "plan", "history"),
    "visual_dense": ("clock_features", "vf8", "vf11", "vf14", "plan", "history"),
    "visual_core": ("clock_features", "v12", "plan", "history"),
    "visual_early": ("clock_features", "v3", "v6", "v9", "plan", "history"),
    "visual_expert": ("clock_features", "v9", "v12", "a5", "a9", "a13", "a17", "plan", "history"),
    "noise": ("clock_features", "tok_stats", "plan", "history"),
    "noise_visual": ("clock_features", "tok_stats", "v9", "v12", "plan", "history"),
    "tokens_only": ("clock_features", "tok_final", "tok_stats", "plan", "history"),
    "tokens_last": ("clock_features", "tok_final", "tok_stats", "v12", "plan", "history"),
    "tokens_layers": ("clock_features", "tok_stage", "tok_stats", "v9", "plan", "history"),
    "tokens_all": ("clock_features", "tok_final", "tok_stage", "tok_stats", "v9", "v12", "plan", "history"),
    "visual_cube": ("v3", "v6", "v9", "v11", "v14", "v17", "clock_features", "plan", "history"),
    "visual_cube_small": ("v5", "v8", "v11", "v14", "clock_features", "plan", "history"),
    "token_timeline": ("tok_timeline", "v9", "v12", "clock_features", "plan", "history"),
    "token_timeline_light": ("tok_timeline", "v12", "clock_features", "plan", "history"),
    "dense_middle": ("full_v12", "clock_features", "plan", "history"),
    "dense_early": ("full_v5", "clock_features", "plan", "history"),
    "dense_late": ("full_v14", "clock_features", "plan", "history"),
    "dense_mid_mix": ("full_v11", "v12", "clock_features", "plan", "history"),
})
for slot in range(4):
    BANKS[f"view_{slot}"] = ("clock_features", *(f"slot{slot}_v{layer}" for layer in (3, 6, 9, 11, 14)), "plan", "history")
BANKS["view_images"] = ("clock_features", *(f"image_v{layer}" for layer in (3, 6, 9, 11, 14)), "plan", "history")


@dataclass(frozen=True)
class Trial:
    bank: str
    architecture: str = "gru"
    width: int = 64
    learn: float = .0012
    drop: float = .22
    weak: float = .20
    bag: float = .60
    rank: float = .22
    early: float = 1.
    smooth: float = .15
    terminal: float = .0
    hazard: float = .0
    expert: float = .0
    modes: float = .0
    timeline: float = .0
    bridge: float = .0
    predict: float = .0
    stage: float = .0

    @property
    def name(self):
        base = f"{self.bank}-{self.architecture}-{self.width}"
        default = Trial(self.bank)
        for key, value in asdict(self).items():
            if key not in {"bank", "architecture", "width"} and value != getattr(default, key):
                base += f"-{key}{value:g}"
        return base


def portfolio(group):
    if group == "views":
        return [Trial(f"view_{slot}", "gru", 64, weak=.27, bag=.73, stage=.56) for slot in range(4)] + [
            Trial("view_images", "gru", 80, weak=.30, bag=.78, expert=.52),
            Trial("view_images", "lstm", 80, weak=.25, bag=.72, hazard=.46),
            Trial("view_0", "lstm", 72, weak=.29, bag=.75, modes=.45),
            Trial("view_3", "gru", 64, weak=.36, bridge=.32),
        ]
    if group == "stage":
        return [Trial("visual_early", "gru", 80, weak=.34, bag=.78, expert=.55, stage=.72),
                Trial("visual_early", "gru", 72, weak=.36, drop=.3, bag=.82, stage=.60, hazard=.40),
                Trial("visual_middle", "lstm", 80, weak=.29, bag=.70, stage=.87),
                Trial("visual_middle", "gru", 96, weak=.27, bag=.71, stage=.66, modes=.45),
                Trial("visual_core", "lstm", 80, weak=.31, bag=.72, stage=.54, bridge=.30),
                Trial("visual_dense", "tcn", 64, drop=.30, stage=.73),
                Trial("token_timeline", "gru", 72, drop=.30, bag=.74, stage=.77, timeline=.52),
                Trial("visual_late", "lstm", 72, weak=.25, expert=.60, stage=.66)]
    if group == "predictive":
        return [Trial("visual_early", "gru", 80, weak=.29, bag=.82, expert=.64, predict=.40),
                Trial("visual_middle", "lstm", 80, weak=.30, bag=.76, modes=.35, predict=.55),
                Trial("visual_middle", "gru", 96, weak=.22, bag=.73, hazard=.32, predict=.85),
                Trial("visual_core", "lstm", 96, weak=.20, bag=.70, predict=.64),
                Trial("visual_early", "gru", 72, weak=.27, bridge=.22, predict=.68),
                Trial("visual_dense", "gru", 80, drop=.34, weak=.28, predict=.69),
                Trial("visual_late", "tcn", 80, weak=.28, expert=.54, predict=.44)]
    if group == "sweep":
        fixed = [Trial("visual_early", "gru", 80, bag=.82, expert=.68, hazard=.34),
                 Trial("visual_middle", "gru", 80, weak=.25, smooth=.31, modes=.45),
                 Trial("visual_middle", "lstm", 96, weak=.25, bag=.77, bridge=.24),
                 Trial("token_timeline", "gru", 72, drop=.31, bag=.72, timeline=.57)]
        rng = np.random.default_rng(20261202)
        choices = []
        banks = ("visual_early", "visual_middle", "visual_core", "visual_dense", "visual_late", "noise_visual", "token_timeline")
        for i in range(35):
            bank = banks[i % len(banks)]
            architecture = str(rng.choice(["gru", "gru", "gru", "lstm", "tcn"]))
            choices.append(Trial(bank, architecture, int(rng.choice([56, 64, 72, 80, 96, 112])),
                                 learn=float(rng.choice([.00065, .00085, .001, .00125, .00155, .0018])),
                                 drop=float(rng.choice([.19, .24, .30, .36, .42])),
                                 weak=float(rng.choice([.10, .18, .26, .35, .45, .56])),
                                 bag=float(rng.choice([.28, .43, .62, .82, 1.05, 1.24])),
                                 rank=float(rng.choice([.18, .35, .60, .82])),
                                 early=float(rng.choice([.68, .96, 1.2, 1.43, 1.68])),
                                 smooth=float(rng.choice([.06, .14, .24, .34, .44])),
                                 hazard=float(rng.choice([0., 0., .28, .45, .64])),
                                 expert=float(rng.choice([0., 0., .48, .74])),
                                 modes=float(rng.choice([0., 0., .28, .43, .58])),
                                 timeline=float(rng.choice([.44, .59, .83])) if bank == "token_timeline" else 0.,
                                 bridge=float(rng.choice([0., 0., 0., .18, .27, .40]))))
        return fixed + choices
    if group == "bridge":
        return [Trial("visual_early", "gru", 96, weak=.25, bag=.71, bridge=.22),
                Trial("visual_early", "gru", 80, weak=.30, hazard=.50, bridge=.38, expert=.58),
                Trial("visual_middle", "lstm", 80, weak=.31, bag=.78, bridge=.36),
                Trial("visual_middle", "gru", 96, weak=.26, bag=.75, bridge=.52, modes=.40),
                Trial("visual_core", "lstm", 80, weak=.25, bag=.67, bridge=.29),
                Trial("token_timeline", "gru", 72, drop=.29, bag=.73, timeline=.52, bridge=.37),
                Trial("noise_visual", "lstm", 80, weak=.30, rank=.50, bridge=.42)]
    if group == "dense":
        return [Trial("dense_middle", "lstm", 64, learn=.0006, drop=.51, bag=.74, expert=.65),
                Trial("dense_middle", "gru", 80, learn=.00055, drop=.62, weak=.34, hazard=.40),
                Trial("dense_middle", "mlp", 64, learn=.0007, drop=.53, weak=.31),
                Trial("dense_early", "gru", 64, learn=.0007, drop=.55, bag=.75),
                Trial("dense_late", "lstm", 64, learn=.00065, drop=.54, bag=.71, expert=.63),
                Trial("dense_mid_mix", "gru", 80, learn=.0006, drop=.52, hazard=.50)]
    if group == "timeline":
        return [Trial("token_timeline", "gru", 72, drop=.31, bag=.72, timeline=.57),
                Trial("token_timeline", "gru", 96, drop=.36, weak=.36, timeline=.86),
                Trial("token_timeline", "lstm", 80, drop=.30, early=1.45, timeline=.64),
                Trial("token_timeline_light", "gru", 80, drop=.30, bag=.68, hazard=.48, timeline=.54),
                Trial("token_timeline_light", "lstm", 64, drop=.28, weak=.25, timeline=.80),
                Trial("token_timeline_light", "tcn", 72, drop=.28, bag=.58, timeline=.50)]
    if group == "modes":
        return [Trial("visual_early", "gru", 80, weak=.27, bag=.78, expert=.62, modes=.48),
                Trial("visual_middle", "lstm", 96, weak=.30, bag=.78, modes=.70),
                Trial("visual_middle", "gru", 80, weak=.25, early=1.38, hazard=.48, modes=.50),
                Trial("visual_core", "lstm", 64, bag=.76, smooth=.30, modes=.48),
                Trial("noise_visual", "gru", 80, weak=.36, bag=.80, rank=.55, modes=.44),
                Trial("visual_late", "tcn", 96, weak=.30, expert=.60, modes=.37)]
    if group == "attention":
        return [Trial("visual_cube", "gru", 80, weak=.28, smooth=.19),
                Trial("visual_cube", "lstm", 80, weak=.30, bag=.74, hazard=.50),
                Trial("visual_cube", "gru", 96, drop=.30, learn=.0009, bag=.78, early=1.30),
                Trial("visual_cube_small", "lstm", 80, weak=.23, bag=.75, early=1.3),
                Trial("visual_cube_small", "tcn", 80, weak=.36, drop=.26),
                Trial("visual_middle", "lstm", 80, weak=.32, bag=.84, expert=.65),
                Trial("visual_early", "gru", 80, bag=.76, expert=.75, early=1.3),
                Trial("visual_core", "lstm", 80, weak=.22, expert=.90, smooth=.20),
                Trial("noise_visual", "gru", 80, weak=.25, rank=.40, expert=.65)]
    if group == "hazard":
        return [Trial("visual_middle", "lstm", 80, early=1.28, smooth=.35, hazard=.60),
                Trial("visual_early", "gru", 96, drop=.27, hazard=.68),
                Trial("visual_core", "lstm", 96, weak=.15, bag=.76, hazard=.72),
                Trial("visual_late", "gru", 64, bag=.80, rank=.42, hazard=.42),
                Trial("visual_dense", "lstm", 80, smooth=.29, hazard=.64),
                Trial("visual_middle", "gru", 112, weak=.30, bag=.52, hazard=.95),
                Trial("visual_early", "tcn", 80, drop=.27, bag=.66, hazard=.90),
                Trial("noise_visual", "gru", 96, weak=.20, bag=.70, hazard=.58)]
    if group == "tokens":
        return [Trial("tokens_only", "gru"), Trial("tokens_last", "lstm", 80), Trial("tokens_last", "gru", 80),
                Trial("tokens_last", "tcn", 64, weak=.36), Trial("tokens_layers", "gru", 80),
                Trial("tokens_all", "lstm", 96, drop=.34), Trial("noise"), Trial("noise_visual", "lstm", 64),
                Trial("noise_visual", "gru", 96, terminal=.18)]
    return [Trial("visual_core", "lstm"), Trial("visual_core", "gru", 96, weak=.4), Trial("visual_core", "mlp", 80),
            Trial("visual_middle", "gru", 96), Trial("visual_middle", "tcn", 64, weak=.4),
            Trial("visual_middle", "lstm", 80, weak=.32, smooth=.32, early=1.5),
            Trial("visual_early", "gru"), Trial("visual_late", "gru"), Trial("visual_dense", "gru", 80, drop=.3),
            Trial("visual_expert", "gru", 80), Trial("visual_expert", "lstm", 80, terminal=.22)]


HAZARD_BANDS = ((-50, -26), (-25, -11), (-10, 0), (1, 10), (11, 20), (21, 30), (31, 51), (52, 100))


def hazard_targets(data, ids, weight, weak):
    y = np.zeros((len(ids), data.T, len(HAZARD_BANDS) + 2), dtype=np.float32)
    w = weight[..., :1].expand(y.shape).clone()
    for i, row in enumerate(data.subset(ids)):
        frame = np.asarray(row["query_frames"])
        n = len(frame)
        masked = np.zeros(n, dtype=bool)
        for event in row["events"]:
            offset = event["a_frame"] - frame
            for k, (lo, hi) in enumerate(HAZARD_BANDS):
                y[i, :n, k] = np.maximum(y[i, :n, k], (offset >= lo) & (offset <= hi))
            b = event["b_frame"]
            if b is not None:
                masked |= (frame >= b) & (frame <= b + 50)
        y[i, :n, -2] = masked
        y[i, :n, -1] = not row["success"]
        w[i, :n, -1] = .7
        w[i, :n, :-1] += .12 * weak[i, :n, None]
    y = torch.from_numpy(y)
    p, n = (y * w).sum((0, 1)), ((1 - y) * w).sum((0, 1))
    positive_weight = (n / p.clamp_min(1.)).clamp(1., 25.)
    scale = ((p * positive_weight + n) / len(ids)).clamp_min(.01)
    return y, w, positive_weight, scale


def timing(main, bands):
    offset = main.new_tensor([.12, .12, .07])
    binned = torch.stack((bands[..., 2:6].amax(-1), bands[..., 3:6].amax(-1), bands[..., 2]), dim=-1)
    return torch.cat((main[..., :3] * (1 - offset) + offset * binned, main[..., 3:]), dim=-1)


def make_model(cfg, dim):
    config = Config(cfg.bank, arch=cfg.architecture, width=cfg.width, drop=cfg.drop)
    if cfg.bank.startswith("visual_cube") or cfg.expert or cfg.hazard or cfg.modes or cfg.timeline or cfg.bridge or cfg.predict or cfg.stage:
        return Readout(config, cfg, dim)
    return ActiveNet(config, dim)


class LayerAttention(torch.nn.Module):
    def __init__(self, layers):
        super().__init__()
        self.layers = layers
        self.depth = torch.nn.Parameter(torch.zeros(layers, 1, 32))
        self.modality = torch.nn.Parameter(torch.zeros(1, 4, 32))
        self.project = torch.nn.Sequential(torch.nn.Linear(96, 32), torch.nn.LayerNorm(32), torch.nn.GELU())
        self.attention = torch.nn.Linear(32, 3, bias=False)
        self.bias = torch.nn.Embedding(len(TASKS), 3 * layers * 4)
        torch.nn.init.zeros_(self.bias.weight)

    def forward(self, x, task):
        split = self.layers * 4 * 96
        features = x[..., :split].reshape(*x.shape[:2], self.layers, 4, 96)
        z = self.project(features) + self.depth + self.modality
        z = z.flatten(2, 3)
        a = self.attention(z) + self.bias(task)[:, None].reshape(len(task), 1, self.layers * 4, 3)
        pooled = torch.einsum("btsg,btsd->btgd", a.softmax(2), z).flatten(2)
        return torch.cat((pooled, x[..., split:]), -1)


class TokenTimeline(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.attend = torch.nn.Linear(32, 1)
        self.project = torch.nn.Sequential(torch.nn.Linear(64, 32), torch.nn.LayerNorm(32), torch.nn.GELU())
        self.stage = torch.nn.Parameter(torch.zeros(4, 1, 32))
        self.position = torch.nn.Parameter(torch.randn(1, 10, 32) * .025)
        self.local = torch.nn.Sequential(torch.nn.Conv1d(32, 32, 3, padding=1), torch.nn.GELU())
        self.risk = torch.nn.Linear(32, 1)

    def forward(self, raw):
        b, t, _ = raw.shape
        tokens = raw[..., :2560].reshape(b * t, 4, 10, 64)
        projected = self.project(tokens) + self.stage + self.position
        anchor = (projected * self.attend(projected).softmax(1)).sum(1)
        mix = anchor + self.local(anchor.transpose(1, 2)).transpose(1, 2)
        features = torch.cat((mix[:, :3].mean(1), mix[:, 3:6].mean(1), mix[:, 6:].mean(1)), -1).reshape(b, t, 96)
        return torch.cat((features, raw[..., 2560:]), -1), self.risk(mix).reshape(b, t, 10)


class Readout(ActiveNet):
    def __init__(self, config, options, dim):
        layers = {"visual_cube": 6, "visual_cube_small": 4}.get(options.bank, 0)
        compressed = dim - layers * 4 * 96 + (96 if layers else 0) - (2464 if options.timeline else 0)
        super().__init__(config, compressed)
        self.input_dim = dim
        self.expert = options.expert
        self.hazard = options.hazard
        self.bridge = options.bridge
        self.predict = 24 if options.predict else 0
        self.stage = options.stage
        self.mode_count = 24 if options.modes else 0
        self.attention = LayerAttention(layers) if layers else None
        self.timeline = TokenTimeline() if options.timeline else None
        size = len(HEADS) * (1 + (len(TASKS) if self.expert else 0) + (3 if self.stage else 0))
        self.out[-1] = torch.nn.Linear(config.width, size + (len(HAZARD_BANDS) + 2 if self.hazard else 0)
                                      + self.mode_count + (2 if self.bridge else 0) + self.predict)

    def features(self, raw, task):
        if self.timeline is not None:
            return self.timeline(raw)
        return self.attention(raw, task) if self.attention is not None else raw, None

    def parse(self, output, task, timeline, phase):
        base = output[..., :len(HEADS)]
        pos = len(HEADS)
        if self.expert:
            pos += len(HEADS) * len(TASKS)
            experts = output[..., len(HEADS):pos].reshape(*output.shape[:2], len(TASKS), len(HEADS))
            index = task[:, None, None, None].expand(-1, output.shape[1], 1, len(HEADS))
            base = base + self.expert * experts.gather(2, index).squeeze(2)
        if self.stage:
            next_pos = pos + 3 * len(HEADS)
            clocks = phase[..., :1]
            centers = output.new_tensor([.065, .27, .58])
            mix = (-((clocks - centers) / .13).square()).softmax(-1)
            local = output[..., pos:next_pos].reshape(*output.shape[:2], 3, len(HEADS))
            base = base + self.stage * (mix[..., None] * local).sum(-2)
            pos = next_pos
        predict = output.shape[-1] - self.predict
        bridge_end = predict - (2 if self.bridge else 0)
        end = bridge_end - self.mode_count
        hazard = output[..., pos:end]
        if self.hazard:
            base = timing(base, hazard)
        if timeline is not None:
            signal = timeline[..., :6].amax(-1, keepdim=True)
            base = torch.cat((.92 * base[..., :1] + .08 * signal, .84 * base[..., 1:2] + .16 * signal, base[..., 2:]), -1)
        return base, hazard, output[..., end:bridge_end], timeline, output[..., bridge_end:predict], output[..., predict:]

    def merge_bridge(self, logits, prior):
        return torch.cat((logits[..., :2] * (1 - self.bridge) + self.bridge * prior, logits[..., 2:]), -1)

    def training_logits(self, raw, phase, task):
        values, timeline = self.features(raw, task)
        base, hazard, modes, tokens, future, prediction = self.parse(super().forward(values, phase, task), task, timeline, phase)
        if self.bridge:
            base = torch.cat((base[:, :1], self.merge_bridge(base[:, 1:], future[:, :-1])), dim=1)
        return base, hazard, modes, tokens, future, prediction

    def forward(self, raw, phase, task):
        return self.training_logits(raw, phase, task)[0]

    def step(self, raw, phase, task, state=None):
        values, timeline = self.features(raw, task)
        prev_future = None
        if self.bridge and state is not None:
            state, prev_future = state
        output, memory = super().step(values, phase, task, state)
        base, _, _, _, future, _ = self.parse(output, task, timeline, phase)
        if self.bridge:
            base = self.merge_bridge(base, prev_future) if prev_future is not None else base
            memory = memory, future
        return base, memory


def load_modes(data, annotations):
    fit = {data.rows[i]["id"] for i in data.members["fit"]}
    rows = [row for row in json.loads(annotations.read_text())["episodes"] if row["id"] in fit]
    tables = {}
    for row in rows:
        evidence = {entry["a"]: (row["task"], entry["reason"]) for entry in row.get("evidence", []) if entry.get("reason")}
        tables[row["id"]] = [(entry["a"], evidence.get(entry["a"])) for entry in row["events"]]
    return tables


def mode_targets(data, ids, windows):
    from collections import Counter

    rows = data.subset(ids)
    names = Counter(group for row in rows for _, group in data.mode_labels[row["id"]] if group is not None)
    modes = {key: i + 1 for i, (key, _) in enumerate(names.most_common(23))}
    category = np.zeros((len(ids), data.T), dtype=np.int64)
    weight = .20 * windows.numpy()
    for i, row in enumerate(rows):
        frames = np.asarray(row["query_frames"])
        for a, group in data.mode_labels[row["id"]]:
            if group in modes:
                enabled = (frames >= a - 72) & (frames <= a + 38)
                category[i, :len(frames)] = np.where(enabled, modes[group], category[i, :len(frames)])
                weight[i, :len(frames)] = np.maximum(weight[i, :len(frames)], enabled * (.55 + .45 * (np.abs(frames - a) <= 30)))
    freq = np.bincount(category.ravel(), weights=weight.ravel(), minlength=24)
    coeff = np.clip((np.median(freq[freq > 0]) / np.maximum(freq, 1.)) ** .35, .24, 4.)
    w = weight * coeff[category]
    return torch.from_numpy(category), torch.from_numpy(w.astype(np.float32))


def token_targets(data, ids, weight):
    target = np.zeros((len(ids), data.T, 10), dtype=np.float32)
    for i, row in enumerate(data.subset(ids)):
        frames = np.asarray(row["query_frames"])
        for event in row["events"]:
            delta = event["a_frame"] - frames
            center = np.clip((delta - 1) // 5, 0, 9)
            bins = np.maximum(1. - .80 * np.abs(center[:, None] - np.arange(10)), 0.)
            target[i, :len(frames)] = np.maximum(target[i, :len(frames)], bins * ((delta > 0) & (delta <= 51))[:, None])
    target = torch.from_numpy(target)
    w = weight[..., 1:2]
    p, n = (w * target).sum((0, 1)), (w * (1 - target)).sum((0, 1))
    scale = (n / p.clamp_min(1.)).clamp(1., 25.)
    return target, w, scale, ((n + p * scale) / len(ids)).clamp_min(1.)


def bridge_targets(hard, weight):
    y = hard[:, 1:, :2]
    w = weight[:, 1:, :2]
    p, n = (y * w).sum((0, 1)), ((1 - y) * w).sum((0, 1))
    ratio = (n / p.clamp_min(1.)).clamp(1., 25.)
    return y, w, ratio, ((n + p * ratio) / len(hard)).clamp_min(1.)


def next_hidden(train, lengths):
    x = train[..., 22:-62]
    d = x.shape[-1]
    basis = np.random.default_rng(80932).choice([-1., 1.], size=(d, 24)).astype(np.float32) / np.sqrt(d)
    target = (x[:, 1:] @ torch.from_numpy(basis.astype(np.float32))).clamp(-4., 4.)
    valid = torch.arange(1, x.shape[1])[None, :] < torch.from_numpy(lengths)[:, None]
    return target, valid


def score_summary(metric, logits):
    prob = stable_prob(logits)
    summary = []
    for w in (.53, .76, 1.):
        s = w * prob[..., 0] + (1 - w) * prob[..., 1]
        neg = metric.negative_max(s)
        for alpha in (.035, .055, .075, .095):
            h = s > metric.quantile(neg, alpha, correction=False)
            x = h[metric.event_to_row]
            near = (x & metric.near).any(axis=1)
            early = (x & metric.pre).any(axis=1)
            event = metric.groups["success"] | metric.groups["confirmed"]
            hard = (h & metric.weak_empty).any(axis=1).sum() / max(1, metric.weak_empty.any(axis=1).sum())
            value = .51 * near.mean() + .43 * early.mean() + .06 * near[event].mean() - .045 * hard
            summary.append((float(value), float(near.mean()), float(early.mean())))
    return {"objective": float(np.mean([e[0] for e in summary])),
            "near_at_7.5": float(np.mean([summary[i][1] for i in (2, 6, 10)])),
            "early_at_7.5": float(np.mean([summary[i][2] for i in (2, 6, 10)]))}


def prepare(data, supervision, ids, cfg):
    hard, mass, transition, weak, shoulder = (v[ids] for v in supervision)
    soft = torch.maximum(hard, cfg.smooth * shoulder)
    weight = mass.clone() + cfg.weak * weak[..., None]
    weight[:, :, :4] *= 1. + .35 * transition[..., None]
    if cfg.terminal:
        # Terminal outcome is supervision only. Mix it into the fifth training
        # head as an auxiliary task, leaving the timing heads unchanged.
        valid = torch.arange(data.T)[None, :] < torch.from_numpy(data.lengths[ids])[:, None]
        terminal = torch.from_numpy(~data.success[ids])[:, None] & valid
        soft[..., 4] = torch.where(valid, (1 - cfg.terminal) * hard[..., 4] + cfg.terminal * terminal, 0.)
        weight[..., 4] = torch.maximum(weight[..., 4], .42 * valid)
    pos = (soft * weight).sum((0, 1))
    neg = ((1 - soft) * weight).sum((0, 1))
    ratio = (neg / pos.clamp_min(1.)).clamp(1., 30.)
    norm = ((neg + ratio * pos) / len(ids)).clamp_min(.001)
    windows = Windows(data.subset(ids), data.T)
    return hard, soft, weight, ratio, norm, torch.from_numpy(windows.clean), weak


def low_fpr_loss(logits, hard, weights, clean, weak, rank):
    result = logits.new_zeros(())
    for head, emphasis in ((0, 1.), (1, .72)):
        s = logits[..., head]
        eligible = clean.any(1)
        peaks = s.masked_fill(~clean, -30.).amax(1)
        peak_loss = F.softplus(peaks) * eligible
        tail = peak_loss.topk(max(1, len(peaks) // 5), sorted=False).values.mean()
        weak_peaks = s.masked_fill(~weak, -30.).amax(1)
        weak_score = (F.softplus(weak_peaks) * weak.any(1)).sum() / weak.any(1).sum().clamp_min(1)
        positive = hard[..., head] > .999
        w = weights[..., head] * positive
        signal = (F.softplus(-s) * w).sum() / w.sum().clamp_min(1.)
        separation = s[:, :, None] - peaks[None, None, :]
        pair_mass = w[..., None] * eligible[None, None, :]
        margin = (F.softplus(.5 - separation) * pair_mass).sum() / pair_mass.sum().clamp_min(1.)
        result += emphasis * (.57 * peak_loss.sum() / eligible.sum().clamp_min(1) + .43 * tail + signal + rank * margin + .15 * weak_score)
    return result


def fit(data, supervision, cfg, ids, dev, partition, seed, epochs):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x, specs = data.input(cfg.bank, ids, partition)
    hard, soft, weight, ratio, norm, clean, weak = prepare(data, supervision, ids, cfg)
    model = make_model(cfg, x.shape[-1])
    if cfg.hazard:
        hazard_y, hazard_w, hazard_pos, hazard_norm = hazard_targets(data, ids, weight, weak)
    if cfg.modes:
        mode_y, mode_w = mode_targets(data, ids, clean)
    if cfg.timeline:
        token_y, token_w, token_pos, token_norm = token_targets(data, ids, weight)
    if cfg.bridge:
        bridge_y, bridge_w, bridge_pos, bridge_norm = bridge_targets(hard, weight)
    if cfg.predict:
        hidden_y, hidden_mask = next_hidden(x[ids], data.lengths[ids])
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learn, weight_decay=.026)
    eval_windows = Windows(data.subset(dev), data.T) if dev is not None else None
    objective = torch.tensor([1., cfg.early, .47, .32, .40]) / norm
    best = -np.inf
    trace = []
    saved = predictions = None
    for epoch in range(1, epochs + 1):
        model.train()
        for batch in np.array_split(rng.permutation(len(ids)), (len(ids) + 63) // 64):
            index = ids[batch]
            args = x[index], data.phase[index], data.task[index]
            if cfg.hazard or cfg.modes or cfg.timeline or cfg.bridge or cfg.predict:
                logits, extra, mode, tokens, future, predicted_hidden = model.training_logits(*args)
            else:
                logits = model(*args)
            w = weight[batch]
            point = F.binary_cross_entropy_with_logits(logits, soft[batch], pos_weight=ratio, reduction="none")
            loss = ((point * w).sum((0, 1)) * objective).sum() / len(batch)
            if cfg.hazard:
                point_hazard = F.binary_cross_entropy_with_logits(extra, hazard_y[batch], pos_weight=hazard_pos, reduction="none")
                loss += cfg.hazard * ((point_hazard * hazard_w[batch]).sum((0, 1)) / hazard_norm).mean() / len(batch)
            if cfg.modes:
                point_modes = F.cross_entropy(mode.transpose(1, 2), mode_y[batch], reduction="none")
                loss += cfg.modes * (point_modes * mode_w[batch]).sum() / mode_w[batch].sum().clamp_min(1.)
            if cfg.timeline:
                point_tokens = F.binary_cross_entropy_with_logits(tokens, token_y[batch], pos_weight=token_pos, reduction="none")
                loss += cfg.timeline * ((point_tokens * token_w[batch]).sum((0, 1)) / token_norm).mean() / len(batch)
            if cfg.bridge:
                point_bridge = F.binary_cross_entropy_with_logits(future[:, :-1], bridge_y[batch], pos_weight=bridge_pos, reduction="none")
                loss += .55 * ((point_bridge * bridge_w[batch]).sum((0, 1)) / bridge_norm).mean() / len(batch)
            if cfg.predict:
                point_hidden = F.smooth_l1_loss(predicted_hidden[:, :-1], hidden_y[batch], reduction="none").mean(-1)
                loss += cfg.predict * (point_hidden * hidden_mask[batch]).sum() / hidden_mask[batch].sum().clamp_min(1.)
            if cfg.bag:
                loss += cfg.bag * low_fpr_loss(logits, hard[batch], w, clean[batch], weak[batch], cfg.rank)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 4.)
            optimizer.step()
        if dev is not None:
            score = infer(model, cfg, x, data, dev)
            entry = {"epoch": epoch, **score_summary(eval_windows, score)}
            trace.append(entry)
            if entry["objective"] > best:
                best = entry["objective"]
                predictions = score
                saved = {key: value.detach().clone() for key, value in model.state_dict().items()}
    if saved is not None:
        model.load_state_dict(saved)
    return model, specs, predictions, trace


def open_data(args):
    data = ActiveData(args.cache, args.layers, args.assignment)
    clock = data.clock[:data.n_queries]
    data.parts["clock_features"] = clock_features(clock)
    data.parts.update({f"full_v{layer}": data.raw(f"vf{layer}") for layer in (5, 11, 14)})
    data.parts["full_v12"] = data.parts["v12"]
    for layer in (3, 6, 9, 11, 14):
        values = data.raw(f"v{layer}")
        data.parts[f"image_v{layer}"] = values[:, :3]
        data.parts.update({f"slot{slot}_v{layer}": values[:, slot] for slot in range(4)})
    if args.tokens:
        if not (args.tokens / "done.json").is_file():
            raise ValueError("Incomplete action token cache")
        captured = json.loads((args.tokens / "done.json").read_text())["features"]
        for key, dims in VIEWS.items():
            if key not in captured:
                continue
            values = np.load(args.tokens / f"{key}.npy", mmap_mode="r")
            if values.shape != (data.n_queries, *dims):
                raise ValueError(f"Mismatched token features: {key}")
            data.parts[key] = values
    annotations = getattr(args, "annotations", None)
    if annotations is not None:
        data.mode_labels = load_modes(data, annotations)
    return data


def search(args, data):
    args.out.mkdir(parents=True, exist_ok=False)
    sup = targets(data)
    records, models, dev_scores = {}, {}, {}

    def one(cfg, fold):
        train_ids, dev = data.folds(fold)
        _, _, score, trace = fit(data, sup, cfg, train_ids, dev, f"fold{fold}", 781, args.epochs)
        models[cfg.name] = cfg
        dev_scores[cfg.name, fold] = score
        best = max(trace, key=lambda z: z["objective"])
        records.setdefault(cfg.name, {})[str(fold)] = {"best": best, "trace": trace}
        print(f"{cfg.name} fold {fold} {best}", flush=True)
        write_json(args.out / "search.json", records)

    def quality(name):
        return float(np.mean([fold["best"]["objective"] for fold in records[name].values()]))

    for trial in portfolio(args.group):
        one(trial, 0)
    explore = args.keep + (4 if args.group == "sweep" else 0)
    top = sorted(records, key=quality, reverse=True)[:explore]
    for name in top:
        for fold in (1, 2):
            one(models[name], fold)
    if args.refine:
        for name in sorted(top, key=quality, reverse=True)[:2]:
            profile = models[name]
            for trial in (replace(profile, bag=.84, rank=.42, weak=.31),
                          replace(profile, bag=.35, smooth=.33, drop=.31, early=1.42),
                          replace(profile, learn=.0008, bag=.46, rank=.65, weak=.4)):
                for fold in range(3):
                    one(trial, fold)
                top.append(trial.name)

    finalists = sorted(top, key=quality, reverse=True)[:args.keep]
    full = data.members["fit"]
    calibration = data.members["calibration"]
    for name in finalists:
        cfg = models[name]
        dev = np.concatenate([data.folds(fold)[1] for fold in range(3)])
        oof = np.concatenate([dev_scores[name, fold] for fold in range(3)])
        save_scores(args.out / f"oof-{name}.gz", data.subset(dev), oof)
        epochs = max(3, round(np.mean([row["best"]["epoch"] for row in records[name].values()])))
        checkpoints = []
        scores = []
        for seed in (781, 2309, 6791)[:args.seeds]:
            model, specs, _, _ = fit(data, sup, cfg, full, None, "full", seed, epochs)
            inputs, _ = data.input(cfg.bank, full, "full")
            checkpoints.append(model.state_dict())
            scores.append(infer(model, cfg, inputs, data, calibration))
        torch.save({"trial": asdict(cfg), "heads": HEADS, "epochs": epochs, "models": checkpoints, "input_dim": inputs.shape[-1],
                    "features": [{key: torch.from_numpy(v) if isinstance(v, np.ndarray) else v for key, v in spec.items()}
                                 for spec in specs]}, args.out / f"{name}.pt")
        save_scores(args.out / f"cal-{name}.gz", data.subset(calibration), np.mean(scores, axis=0))
    write_json(args.out / "frozen-models.json", {"materialized": finalists, "ranks": [[n, quality(n)] for n in finalists]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "layers", "assignment", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--tokens", type=Path)
    parser.add_argument("--group", choices=("visual", "tokens", "hazard", "attention", "modes", "timeline", "dense", "bridge", "sweep", "predictive", "stage", "views"), required=True)
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--threads", type=int, default=5)
    parser.add_argument("--keep", type=int, default=5)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--refine", action="store_true")
    options = parser.parse_args()
    torch.set_num_threads(options.threads)
    search(options, open_data(options))
