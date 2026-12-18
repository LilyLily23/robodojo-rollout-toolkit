"""Search multistate readouts by layout-fold cross-fitting on raw causal views."""
import argparse
from dataclasses import asdict, dataclass
from itertools import product

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from benchmark import ROOT, evaluate, file_sha256, first_flags, load_development, thresholds, write_json
from fit_score_fusion import best_cut
from train_first_alarm import weighted_average
from train_phase_heads import VIEWS, TASKS


BATCH = 96
EPOCHS = 25
SEEDS = (381907, 384619)
VIEW_BANKS = {
    "intermediate": ("early", "late"),
    "action_expert": ("expert", "proprio"),
    "all_views": ("early", "late", "expert", "proprio"),
}
HEADS = ("near", "active", "short_lead", "long_lead", "recovered")


@dataclass(frozen=True)
class Config:
    view: str
    architecture: str
    target: str
    explicit_phase: bool


ROSTER = [
    Config(bank, arch, target, True)
    for bank, arch, target in product(VIEW_BANKS, ("instant", "recurrent"), ("point", "multi_state", "risk_set"))
] + [
    Config("all_views", arch, target, False)
    for arch, target in product(("instant", "recurrent"), ("multi_state", "risk_set"))
]


class Readout(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.views = nn.ModuleDict({
            key: nn.Sequential(nn.Linear(VIEWS.get(key, 50), 32), nn.LayerNorm(32), nn.GELU())
            for key in VIEW_BANKS[cfg.view]
        })
        size = 32 * len(self.views)
        if cfg.explicit_phase:
            self.embedding = nn.Embedding(len(TASKS), 8)
            size += 10
        if cfg.architecture == "recurrent":
            self.encoder = nn.GRU(size, 56, batch_first=True)
        else:
            self.encoder = nn.Sequential(nn.Linear(size, 56), nn.LayerNorm(56), nn.GELU())
        self.output = nn.Linear(56, len(HEADS))
        self.drop = nn.Dropout(.14)

    def forward(self, values, steps, task):
        part = [layer(values[key]) for key, layer in self.views.items()]
        if self.cfg.explicit_phase:
            phase = (steps.clamp_min(0) / 500.).clamp(0., 2.5)
            part += [self.embedding(task)[:, None].expand(-1, steps.shape[1], -1), phase[..., None], phase.square()[..., None]]
        points = self.drop(torch.cat(part, dim=-1))
        states = self.encoder(points)
        if self.cfg.architecture == "recurrent":
            states = states[0]
        return self.output(states)


def layers_for(cohort, split, path=None):
    if path is None:
        path = ROOT / f"layers/{split}.npz"
    with np.load(path, allow_pickle=False) as data:
        if not np.array_equal(data["steps"], cohort.steps) or data["ids"].tolist() != cohort.ids:
            raise ValueError(f"Layer cache alignment failure for {split}")
        above = {name: torch.from_numpy(data[name]) for name in VIEWS}
    above["proprio"] = torch.from_numpy(cohort.features["proprio"])
    return above


def data_for(cohort, layer, indexes=None, scaling=None):
    i = indexes if indexes is not None else np.arange(len(cohort.ids))
    controls = cohort.steps[i]
    steps = torch.from_numpy(controls)
    task = torch.from_numpy(np.asarray([TASKS.index(cohort.ids[j].split("_", 1)[1].rsplit("_", 2)[0]) for j in i]))
    masks = {key: torch.from_numpy(v[i]) for key, v in cohort.masks().items()}
    target = np.zeros(controls.shape + (len(HEADS),), dtype=np.float32)
    target[..., 0] = masks["near"]
    target[..., 1] = masks["active"]
    for j, idx in enumerate(i):
        for event in cohort.events[idx]:
            a, b = event["a"], event.get("b")
            d = a - controls[j]
            target[j, :, 2] = np.maximum(target[j, :, 2], (d > 0) & (d <= 25))
            target[j, :, 3] = np.maximum(target[j, :, 3], (d > 25) & (d <= 70))
            if b is not None:
                target[j, :, 4] = np.maximum(target[j, :, 4], (controls[j] >= b) & (controls[j] < b + 80))
    target[~masks["valid"]] = 0.
    known = np.select((cohort.status[i] == "labeled", cohort.status[i] == "automatic"), (1., .72), default=.35)
    status = np.where(cohort.has_a[i] | (cohort.status[i] == "labeled"), known,
                      np.where(cohort.status[i] == "automatic", .20, 0.))

    result = {}
    fitted = {} if scaling is None else scaling
    for name, value in layer.items():
        chosen = value[i]
        available = masks["valid"] if name != "proprio" else steps > 0
        if scaling is None:
            observed = chosen[available]
            fitted[name] = (observed.mean(0), observed.std(0, unbiased=False).clamp_min(1e-4))
        mean, std = fitted[name]
        normalized = ((chosen - mean) / std).clamp(-7., 7.)
        result[name] = torch.where(available[..., None], normalized, 0.)
    result["proprio"] = torch.cat((result["proprio"], (steps > 0)[..., None].float()), dim=-1)
    return {"values": result, "step": steps, "task": task, "mask": masks,
            "target": torch.from_numpy(target), "weight": torch.from_numpy(status.astype(np.float32))}, fitted


def fit_one(learn, cfg, seed):
    torch.manual_seed(seed)
    model = Readout(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0017, weight_decay=.012)
    target, masks = learn["target"], learn["mask"]
    trust = learn["weight"]
    valid = masks["valid"]
    mass = trust[:, None] * valid.float()
    head_mass = mass[..., None].expand_as(target).clone()
    if cfg.target == "risk_set":
        # Keep near-onset labels at the boundary. Late active points provide interval evidence.
        head_mass[..., 0] *= (~masks["active"] | masks["near"]).float()
        head_mass[..., 2:4] *= (~masks["active"])[..., None].float()
    head_mass[..., 4] *= 1. - masks["combined"].float()
    head_weight = torch.tensor([1., .85, .38, .38, .20] if cfg.target != "point" else [1., .85, 0., 0., 0.])
    positive = (target * head_mass).sum((0, 1))
    balance = ((head_mass.sum((0, 1)) - positive) / positive.clamp_min(1.)).sqrt().clamp(1., 7.)
    weight = torch.where(target.bool(), balance, 1.) * head_mass * head_weight
    for _ in range(EPOCHS):
        for pos in torch.randperm(len(valid)).split(BATCH):
            parts = {k: v[pos] for k, v in learn["values"].items() if k in model.views}
            predictions = model(parts, learn["step"][pos], learn["task"][pos])
            loss = weighted_average(F.binary_cross_entropy_with_logits(predictions, target[pos], reduction="none"),
                                    weight[pos])
            signal = predictions[..., :2].amax(dim=-1)
            off = masks["outside"][pos]
            high_negative = signal.masked_fill(~off, -60.).amax(dim=-1)
            loss += .16 * weighted_average(F.softplus(high_negative), trust[pos] * off.any(-1))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.)
            optimizer.step()
    return model.eval()


@torch.inference_mode()
def read(model, data):
    chunks = []
    for part in torch.arange(len(data["step"])).split(BATCH):
        views = {k: v[part] for k, v in data["values"].items() if k in model.views}
        chunks.append(model(views, data["step"][part], data["task"][part]).sigmoid().numpy())
    return np.concatenate(chunks)


def score(base, value, config, alpha, active_boost):
    primary = value[..., :2].copy()
    if config.target != "point":
        primary[..., 0] = .78 * primary[..., 0] + .22 * value[..., 2:4].max(-1)
        primary[..., 1] = primary[..., 1] - .10 * value[..., 4]
    if alpha == 0:
        return (primary - np.array([.50, .50 + active_boost])).max(-1)
    margin = base[:, :, 2:] - thresholds()[2:]
    return (margin + alpha * (primary - np.array([.50, .50 + active_boost]))).max(-1)


def freeze():
    fit, cal = (load_development(part, features=True) for part in ("fit", "calibration"))
    fit_masks, cal_masks = fit.masks(), cal.masks()
    fit_layers, cal_layers = layers_for(fit, "fit"), layers_for(cal, "calibration")
    models = {cfg: np.zeros((*fit.steps.shape, len(HEADS)), dtype=np.float32) for cfg in ROSTER}
    traces = {}
    for fold in sorted(set(fit.fold)):
        train, val = np.flatnonzero(fit.fold != fold), np.flatnonzero(fit.fold == fold)
        train_data, fitted = data_for(fit, fit_layers, train)
        val_data, _ = data_for(fit, fit_layers, val, fitted)
        for k, config in enumerate(ROSTER):
            seeds = [read(fit_one(train_data, config, seed), val_data) for seed in SEEDS]
            models[config][val] = np.stack(seeds).mean(0)
            print(f"fold {fold}, candidate {k + 1}/{len(ROSTER)}: {config.view} {config.architecture} "
                  f"{config.target} phase={config.explicit_phase}", flush=True)
        traces[str(fold)] = len(val)
    ref_fit, ref_cal = [
        evaluate(first_flags((p.base[:, :, 2:] > thresholds()[2:] + 1e-6).any(-1), p.valid), p)
        for p in (fit, cal)
    ]
    winners = {}
    for cfg, predicted in models.items():
        for alpha, b in product((0., .16, .34, .56), (-.17, 0., .14)):
            name = "多状态折外独立读出" if not alpha else "多状态折外辅助读出"
            proposal = score(fit.base, predicted, cfg, alpha, b)
            cut, counts, rank = best_cut(proposal, fit, fit_masks, (.60, .40), ref_fit)
            if name not in winners or rank > winners[name][0]:
                winners[name] = rank, cfg, alpha, b, cut, counts.tolist()
    train, fitted = data_for(fit, fit_layers)
    dev, _ = data_for(cal, cal_layers, scaling=fitted)
    candidates, states, cal_scores = {}, {}, {}
    for name, (_, cfg, alpha, b, fit_cut, fit_counts) in winners.items():
        trained = [fit_one(train, cfg, seed) for seed in SEEDS]
        predicted = np.stack([read(model, dev) for model in trained]).mean(0)
        values = score(cal.base, predicted, cfg, alpha, b)
        cut, _, _ = best_cut(values, cal, cal_masks, (.60, .40), ref_cal)
        candidates[name] = {"config": asdict(cfg), "alpha": alpha, "active_boost": b,
                            "oof_cutoff": fit_cut, "oof_counts": fit_counts, "cutoff": cut,
                            "calibration": evaluate(first_flags(values > cut, cal.valid), cal, cal_masks)}
        states[name] = [model.state_dict() for model in trained]
        cal_scores[name] = values
        print(name, candidates[name]["calibration"], flush=True)

    path = ROOT / "multistate_weights.pt"
    tmp = path.with_suffix(".tmp")
    torch.save({"scaling": fitted, "states": states}, tmp)
    tmp.replace(path)
    np.savez_compressed(ROOT / "multistate_calibration_scores.npz", **cal_scores)
    write_json(ROOT / "frozen_multistate.json", {
        "candidates": candidates, "fit_folds": traces, "search_size": len(ROSTER),
        "epochs": EPOCHS, "seeds": SEEDS, "evaluation_seen": False,
        "weights_sha256": file_sha256(path),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    freeze()


if __name__ == "__main__":
    main()
