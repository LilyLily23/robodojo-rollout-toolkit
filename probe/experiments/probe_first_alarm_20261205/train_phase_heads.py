"""Fit phase-specific heads with head and prototype controls."""
from dataclasses import asdict, dataclass
import argparse

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from benchmark import ROOT, evaluate, file_sha256, first_flags, load_development, thresholds, write_json
from fit_score_fusion import best_cut
from train_first_alarm import joint_logits, weighted_average

VIEWS = {"early": 576, "late": 384, "expert": 576}
TASKS = ("build_tower", "fold_clothes", "make_kong", "pour_liquid_into_cup", "put_bottles_into_dustbin", "stack_bowls")
PHASES = 11
BATCH = 96
EPOCHS = 22
SEEDS = (18719, 18803, 18839)


@dataclass(frozen=True)
class PhaseVariant:
    phase_residual: bool
    peak_weight: float
    recover_weight: float
    q50_prior: bool = True


VARIANTS = {
    "多层起点与段内头": PhaseVariant(False, 0., 0.),
    "阶段匹配起点与段内头": PhaseVariant(True, 0., 0.),
    "阶段匹配首报排序": PhaseVariant(True, .55, 0.),
    "阶段匹配首报排序与恢复头": PhaseVariant(True, .55, .20),
    "阶段匹配独立读出": PhaseVariant(True, .55, .20, q50_prior=False),
}


class PhaseReadout(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.views = nn.ModuleDict({name: nn.Sequential(nn.Linear(width, 32), nn.LayerNorm(32), nn.SiLU())
                                   for name, width in VIEWS.items()})
        self.encoder = nn.GRU(32 * len(VIEWS) + 51 + 4 + 8, 60, batch_first=True)
        self.task = nn.Embedding(len(TASKS), 8)
        self.read = nn.Linear(60, 3)
        self.drop = nn.Dropout(.13)
        if config.q50_prior:
            nn.init.zeros_(self.read.weight)
            nn.init.zeros_(self.read.bias)

    def forward(self, features, margin, steps, task):
        projections = [layer(features[key]) for key, layer in self.views.items()]
        pos = (steps.clamp_min(0) / 1000.).clamp_max(1.5)
        conditioned = torch.cat([*projections, features["proprio"], pos[..., None], 4. * margin,
                                 self.task(task)[:, None].expand(-1, steps.shape[1], -1)], dim=-1)
        state, _ = self.encoder(self.drop(conditioned))
        logits = self.read(state)
        heads = logits[..., :2]
        if self.config.q50_prior:
            heads = margin[..., 2:] * 5. + 3. * heads.tanh()
        near, interval = heads.unbind(-1)
        recover = logits[..., 2]
        if self.config.recover_weight:
            interval = interval - .30 * recover.sigmoid()
        heads = torch.stack((near, interval), dim=-1)
        return heads, recover


def build_data(data, layer_path, normalizers=None):
    with np.load(layer_path, allow_pickle=False) as layers:
        if data.ids != layers["ids"].tolist() or not np.array_equal(data.steps, layers["steps"]):
            raise ValueError(f"Alignment mismatch in {layer_path}")
        views = {name: torch.from_numpy(layers[name]) for name in VIEWS}
    steps = torch.from_numpy(data.steps)
    task = torch.from_numpy(np.asarray([TASKS.index(case.split("_", 1)[1].rsplit("_", 2)[0]) for case in data.ids]))
    valid = steps >= 0
    masks = {key: torch.from_numpy(value) for key, value in data.masks().items()}
    feats = {"proprio": torch.from_numpy(data.features["proprio"]), **views}
    phase = (steps.clamp_min(0) // 100).clamp_max(PHASES - 1)
    group = task[:, None] * PHASES + phase
    settle = np.zeros(data.steps.shape, dtype=bool)
    for i, events in enumerate(data.events):
        for e in events:
            b = e.get("b")
            if b is not None:
                settle[i] |= (data.steps[i] >= b) & (data.steps[i] < b + 65)
    recovery = torch.from_numpy(settle) & valid & ~masks["combined"]

    confidence = np.select((data.status == "labeled", data.status == "automatic"), (1., .72), default=.35)
    confidence = np.where(data.has_a | (data.status == "labeled"), confidence,
                          np.where(data.status == "automatic", .17, 0.)).astype(np.float32)
    trust = torch.from_numpy(confidence)
    if normalizers is None:
        normalizers = {"global": {}, "phase": {}}
        known = (masks["outside"] & ~masks["near"] & ~recovery).float() * trust[:, None]
        for name, value in feats.items():
            measured = valid if name != "proprio" else steps > 0
            flat = value[measured]
            center, spread = flat.mean(0), flat.std(0, unbiased=False).clamp_min(.0001)
            normalizers["global"][name] = (center, spread)
            if name in VIEWS:
                normalized = ((value - center) / spread).clamp(-7., 7.)
                population = torch.zeros(len(TASKS) * PHASES, value.shape[-1])
                count = torch.zeros(len(TASKS) * PHASES)
                population.index_add_(0, group.flatten(), (normalized * known[..., None]).flatten(0, 1))
                count.index_add_(0, group.flatten(), known.flatten())
                match = (population.reshape(len(TASKS), PHASES, -1).sum(1) /
                         (count.reshape(len(TASKS), PHASES).sum(1, keepdim=True) + 7.))
                prior = match.repeat_interleave(PHASES, dim=0)
                normalizers["phase"][name] = (population + 10 * prior) / (count[:, None] + 10.)
    plain, corrected = {}, {}
    for name, value in feats.items():
        center, spread = normalizers["global"][name]
        measured = valid if name != "proprio" else steps > 0
        current = ((value - center) / spread).clamp(-7., 7.)
        plain[name] = torch.where(measured[..., None], current, 0.)
        if name in VIEWS:
            corrected[name] = torch.where(measured[..., None], current - normalizers["phase"][name][group], 0.)
    plain["proprio"] = torch.cat((plain["proprio"], (steps > 0)[..., None].float()), dim=-1)
    corrected["proprio"] = plain["proprio"]
    return {
        "steps": steps, "task": task, "masks": masks, "valid": valid, "recovery": recovery, "trust": trust,
        "plain": plain, "corrected": corrected, "margin": torch.from_numpy(data.base - thresholds().astype(np.float32)),
    }, normalizers


def max_on(scores, points):
    return scores.masked_fill(~points, -40.).amax(dim=-1)


def ordering(joint, masks, weights):
    near = masks["near"] & masks["combined"]
    combined = masks["combined"]
    outside = masks["outside"]
    prev_bad = (near.flip(dims=[-1]).cumsum(dim=-1).flip(dims=[-1]) > 0) & outside
    imminent = max_on(joint, near)
    success = max_on(joint, combined)
    precedes = max_on(joint, prev_bad)
    bad = max_on(joint, outside)
    first_comp = weighted_average(F.softplus(.70 + precedes - imminent), weights * near.any(-1) * prev_bad.any(-1))
    any_comp = weighted_average(F.softplus(.50 + bad - success), weights * combined.any(-1) * outside.any(-1))
    false_peak = weighted_average(F.softplus(bad - .20), weights * outside.any(-1))
    return first_comp + .55 * any_comp + .62 * false_peak


def train_model(data, cfg, seed):
    torch.manual_seed(seed)
    model = PhaseReadout(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=.0016, weight_decay=.010)
    inputs = data["corrected"] if cfg.phase_residual else data["plain"]
    targets = torch.stack((data["masks"]["near"], data["masks"]["active"]), dim=-1).float()
    trust, valid = data["trust"], data["valid"]
    mass = trust[:, None] * valid.float()
    positives = (targets * mass[..., None]).sum((0, 1))
    ratio = ((mass.sum() - positives) / positives.clamp_min(1)).sqrt().clamp(1., 6.)
    weights = torch.where(targets.bool(), ratio, 1.) * mass[..., None]
    trajectory = []
    for _ in range(EPOCHS):
        total = 0.
        for part in torch.randperm(len(valid)).split(BATCH):
            views = {k: v[part] for k, v in inputs.items()}
            logit, recover = model(views, data["margin"][part], data["steps"][part], data["task"][part])
            score = joint_logits(logit)
            masks = {k: v[part] for k, v in data["masks"].items()}
            point = F.binary_cross_entropy_with_logits(logit, targets[part], reduction="none")
            loss = weighted_average(point, weights[part])
            peak = max_on(score, masks["outside"])
            loss += .13 * weighted_average(F.softplus(peak), trust[part] * masks["outside"].any(-1))
            if cfg.peak_weight:
                loss += cfg.peak_weight * ordering(score, masks, trust[part])
            if cfg.recover_weight:
                rec = data["recovery"][part].float()
                local = rec * 4. + masks["active"].float() + .25
                rec_loss = F.binary_cross_entropy_with_logits(recover, rec, reduction="none")
                loss += cfg.recover_weight * weighted_average(rec_loss, local * mass[part])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.5)
            opt.step()
            total += float(loss.detach()) * len(part)
        trajectory.append(total / len(valid))
    return model.eval(), trajectory


@torch.inference_mode()
def predict(models, data, cfg):
    inputs = data["corrected"] if cfg.phase_residual else data["plain"]
    values = []
    for model in models:
        output = []
        for part in torch.arange(len(data["steps"])).split(BATCH):
            views = {k: v[part] for k, v in inputs.items()}
            logit, _ = model(views, data["margin"][part], data["steps"][part], data["task"][part])
            output.append(joint_logits(logit))
        values.append(torch.cat(output))
    return torch.stack(values).mean(0).numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=5)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    fit, cal = (load_development(name, features=True) for name in ("fit", "calibration"))
    fit_data, normalizers = build_data(fit, ROOT / "layers/fit.npz")
    cal_data, _ = build_data(cal, ROOT / "layers/calibration.npz", normalizers)
    base = evaluate(first_flags((cal.base[:, :, 2:] > thresholds()[2:] + 1e-6).any(-1), cal.valid), cal)
    weights = {}
    models = {}
    signal = {}
    for name, cfg in VARIANTS.items():
        ensemble, training = zip(*(train_model(fit_data, cfg, seed) for seed in SEEDS), strict=True)
        scores = predict(ensemble, cal_data, cfg)
        cut, _, _ = best_cut(scores, cal, cal.masks(), (.57, .43), base)
        metrics = evaluate(first_flags(scores.astype(np.float64) > cut, cal.valid), cal)
        print(name, metrics, flush=True)
        weights[name] = [model.state_dict() for model in ensemble]
        models[name] = {"variant": asdict(cfg), "cutoff": cut, "calibration": metrics, "loss": training}
        signal[name] = scores
    path = ROOT / "phase_weights.pt"
    temp = path.with_suffix(".tmp")
    torch.save({"states": weights, "normalizers": normalizers}, temp)
    temp.replace(path)
    np.savez_compressed(ROOT / "phase_calibration_scores.npz", **signal)
    write_json(ROOT / "frozen_phase.json", {
        "evaluation_seen": False, "epochs": EPOCHS, "seeds": SEEDS,
        "checkpoint": str(path), "checkpoint_sha256": file_sha256(path),
        "layer_data_sha256": {name: file_sha256(ROOT / f"layers/{name}.npz") for name in ("fit", "calibration")},
        "candidates": models, "baseline_calibration": base,
    })


if __name__ == "__main__":
    main()
