"""Fit bounded causal residual probes with query or differentiable first-alarm losses."""
import argparse
from dataclasses import asdict, dataclass
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from benchmark import (ROOT, PRIOR, OUTSIDE_BUDGET, evaluate, file_sha256, first_flags,
                       load_development, thresholds, write_json)
from fit_score_fusion import best_cut


@dataclass(frozen=True)
class Variant:
    no_a_automatic: float
    no_a_pending: float
    first_weight: float
    near_first: float = 1.
    combined_first: float = .75
    use_hidden: bool = True


VARIANTS = {
    "逐查询残差": Variant(1., 1., 0.),
    "弱负样本残差": Variant(.20, 0., 0.),
    "首次报警残差": Variant(.20, 0., .65),
    "首次报警近端加权残差": Variant(.20, 0., .85, 1.55, .55),
    "首次报警分数残差": Variant(.20, 0., .65, use_hidden=False),
}
SEEDS = (81031, 81047, 81059)
EPOCHS = 18
BATCH = 96
INPUTS = ("vision", "ae", "proprio")


class Residual(nn.Module):
    def __init__(self, use_hidden):
        super().__init__()
        self.use_hidden = use_hidden
        self.raw_project = nn.ModuleDict({
            key: nn.Sequential(nn.Linear(width, 24), nn.LayerNorm(24), nn.SiLU())
            for key, width in (("vision", 384), ("ae", 192), ("proprio", 50)) if use_hidden
        })
        width = 6 + 24 * len(self.raw_project)
        self.cell = nn.GRU(width, 40, batch_first=True)
        self.read = nn.Linear(40, 2)
        self.dropout = nn.Dropout(.10)
        nn.init.zeros_(self.read.weight)
        nn.init.zeros_(self.read.bias)

    def forward(self, features, margin, steps):
        valid = (steps >= 0).float()
        phase = (steps.clamp_min(0) / 1000).clamp_max(1.5)
        features = [layer(features[key]) for key, layer in self.raw_project.items()]
        current = torch.cat([margin * 4., phase[..., None], valid[..., None], *features], dim=-1)
        state, _ = self.cell(self.dropout(current))
        delta = 2.6 * self.read(state).tanh()
        prior = margin[..., 2:] * 5.
        return prior + delta, delta


def as_data(cohort, normalizers=None):
    steps = torch.from_numpy(cohort.steps)
    valid = steps >= 0
    features = {}
    if normalizers is None:
        normalizers = {}
        for key in INPUTS:
            value = torch.from_numpy(cohort.features[key])
            measured = valid if key != "proprio" else steps > 0
            known = value[measured]
            normalizers[key] = (known.mean(0), known.std(0, unbiased=False).clamp_min(.0001))
    for key in INPUTS:
        value = torch.from_numpy(cohort.features[key])
        measured = valid if key != "proprio" else steps > 0
        center, spread = normalizers[key]
        features[key] = torch.where(measured[..., None], ((value - center) / spread).clamp(-7., 7.), 0.)
    features["proprio"] = torch.cat((features["proprio"], (steps > 0).float()[..., None]), dim=-1)
    margin = torch.from_numpy(cohort.base - thresholds().astype(np.float32))
    masks = {key: torch.from_numpy(value) for key, value in cohort.masks().items()}
    return {"steps": steps, "features": features, "margin": margin, "masks": masks}, normalizers


def weighted_average(values, weights):
    return (values * weights).sum() / weights.sum().clamp_min(1.)


def joint_logits(logits):
    return torch.logsumexp(2. * logits, dim=-1) / 2. - .5 * math.log(2.)


def soft_first_probabilities(logits, valid):
    log_eligible = F.logsigmoid(-logits) * valid.float()
    log_prefix = torch.cumsum(log_eligible, dim=-1) - log_eligible
    return (F.logsigmoid(logits) + log_prefix).exp() * valid.float()


def confidence(cohort, variant):
    known = np.select([cohort.status == "labeled", cohort.status == "automatic"], [1., .70], default=.35)
    low = np.where(cohort.status == "automatic", variant.no_a_automatic, variant.no_a_pending)
    return torch.from_numpy(np.where(cohort.has_a | (cohort.status == "labeled"), known, low).astype(np.float32))


def train_model(fit, data, variant, seed):
    torch.manual_seed(seed)
    model = Residual(variant.use_hidden)
    opt = torch.optim.AdamW(model.parameters(), lr=.0018, weight_decay=.007)
    valid, masks = data["masks"]["valid"], data["masks"]
    targets = torch.stack((masks["near"], masks["active"]), dim=-1).float()
    trust = confidence(fit, variant)
    point_mass = valid.float() * trust[:, None]
    positive = (targets * point_mass[..., None]).sum((0, 1))
    pos_weight = ((point_mass.sum() - positive) / positive.clamp_min(1)).sqrt().clamp(1., 6.)
    point_weight = torch.where(targets.bool(), pos_weight, 1.) * point_mass[..., None]
    history = []
    for _ in range(EPOCHS):
        total, mass = 0., 0
        for group in torch.randperm(len(fit.ids)).split(BATCH):
            features = {key: value[group] for key, value in data["features"].items()}
            logits, delta = model(features, data["margin"][group], data["steps"][group])
            masked = valid[group]
            weights = point_weight[group]
            joint = joint_logits(logits)
            point = weighted_average(F.binary_cross_entropy_with_logits(logits, targets[group], reduction="none"), weights)
            outside = masks["outside"][group]
            off_score = F.softplus(joint.masked_fill(~outside, -100.).amax(dim=1))
            loss = point + .14 * weighted_average(off_score, trust[group] * outside.any(dim=1))
            if variant.first_weight:
                # A temperature around the published-score margin makes a sharp but differentiable first alarm.
                first = soft_first_probabilities(3.5 * (joint - .35), masked)
                objective = []
                for name, importance in (("near", variant.near_first), ("combined", variant.combined_first)):
                    window = masks[name][group]
                    hit = (first * window).sum(dim=1)
                    objective.append(importance * weighted_average(-hit.clamp_min(1e-5).log(),
                                                                   trust[group] * window.any(dim=1)))
                off = (first * outside).sum(dim=1)
                objective.append(.85 * weighted_average(-(1 - off).clamp_min(1e-5).log(),
                                                        trust[group] * outside.any(dim=1)))
                loss += variant.first_weight * sum(objective)
            loss += .024 * weighted_average(delta.square().mean(dim=-1), point_mass[group])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.)
            opt.step()
            total += float(loss.detach()) * len(group)
            mass += len(group)
        history.append(total / mass)
    return model.eval(), history


@torch.inference_mode()
def predict(models, data):
    predictions = []
    for model in models:
        unpacked = []
        for subset in torch.arange(len(data["steps"])).split(BATCH):
            features = {k: v[subset] for k, v in data["features"].items()}
            logits, _ = model(features, data["margin"][subset], data["steps"][subset])
            unpacked.append(joint_logits(logits))
        predictions.append(torch.cat(unpacked))
    return torch.stack(predictions).mean(0).numpy()


def causal_check(model, data):
    with torch.inference_mode():
        features = {k: v[:20] for k, v in data["features"].items()}
        base, steps = data["margin"][:20], data["steps"][:20]
        whole, _ = model(features, base, steps)
        past, _ = model({k: val[:, :5] for k, val in features.items()}, base[:, :5], steps[:, :5])
        error = float((whole[:, :5] - past).abs().max())
        if error > 1e-5:
            raise AssertionError(f"Future queries influenced prefix logits: {error}")
        return error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--tag", default="first_alarm")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    fit, cal = (load_development(name, features=True) for name in ("fit", "calibration"))
    fit_data, normalizers = as_data(fit)
    cal_data, _ = as_data(cal, normalizers)
    release = thresholds()
    reference = evaluate(first_flags((cal.base[:, :, 2:] > release[2:] + 1e-6).any(-1), cal.valid), cal)
    masks = cal.masks()
    manifest = {}
    weights = {}
    cal_signals = {}
    for name, variant in VARIANTS.items():
        models, history = zip(*(train_model(fit, fit_data, variant, seed) for seed in SEEDS), strict=True)
        score = predict(models, cal_data)
        cut, _, _ = best_cut(score, cal, masks, (.57, .43), reference)
        cal_metrics = evaluate(first_flags(score.astype(np.float64) > cut, cal.valid), cal, masks)
        manifest[name] = {
            "variant": asdict(variant), "cutoff": cut, "calibration": cal_metrics,
            "loss": history, "max_causal_prefix_difference": max(causal_check(model, cal_data) for model in models),
        }
        weights[name] = [model.state_dict() for model in models]
        cal_signals[name] = score
        print(name, cal_metrics, flush=True)
    checkpoint = ROOT / f"{args.tag}_weights.pt"
    temp = checkpoint.with_suffix(".tmp")
    torch.save({"states": weights, "normalizers": normalizers}, temp)
    temp.replace(checkpoint)
    with (ROOT / f"{args.tag}_calibration_scores.npz").open("wb") as file:
        np.savez_compressed(file, **cal_signals)
    write_json(ROOT / f"frozen_{args.tag}.json", {
        "cohort": {"fit": len(fit.ids), "calibration": len(cal.ids)},
        "evaluation_seen": False, "seeds": SEEDS, "epochs": EPOCHS,
        "calibration_preferences": {"near": .57, "combined": .43, "outside_max_fraction": OUTSIDE_BUDGET},
        "checkpoint": str(checkpoint), "checkpoint_sha256": file_sha256(checkpoint),
        "baseline_calibration": reference,
        "data_sha256": {name: file_sha256(PRIOR / "challengers/inputs" / f"{name}.npz") for name in ("fit", "calibration")},
        "candidates": manifest,
    })


if __name__ == "__main__":
    main()
