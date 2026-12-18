"""Fit A/B uncertainty and positive-unlabeled loss ablations on development."""
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch.nn import functional as F

from benchmark import ROOT, evaluate, file_sha256, first_flags, load_development, thresholds, write_json
from fit_score_fusion import best_cut
from train_first_alarm import Residual, as_data, joint_logits, predict, weighted_average

SEEDS = (61163, 61731, 62507)
EPOCHS = 26
BATCH = 96


@dataclass(frozen=True)
class Variant:
    horizon_jitter: bool
    prior_near: float
    prior_active: float
    unlabeled_mass: float


VARIANTS = {
    "A/B 边界不确定性残差": Variant(True, 0., 0., 0.),
    "无 A 正负未知残差": Variant(False, .025, .075, .55),
    "A/B 不确定性与无 A 正负未知残差": Variant(True, .025, .075, .55),
    "较高漏标先验的正负未知残差": Variant(True, .045, .135, .55),
}


def soft_labels(fit, jitter):
    near, active = [np.zeros_like(fit.steps, dtype=np.float32) for _ in range(2)]
    for i, events in enumerate(fit.events):
        clock = fit.steps[i]
        width = {"labeled": 0, "automatic": 10, "pending": 18}[fit.status[i]] if jitter else 0
        for e in events:
            forecasts = np.arange(-width, width + 1, max(1, width // 4))
            for shift in forecasts:
                a, b = e["a"], e.get("b")
                delta = min(a + int(shift), b - 1) if b is not None and b > 0 else a + int(shift)
                delta = max(0, delta)
                inside = (delta - 50 <= clock) & (clock <= delta + 10)
                live = (delta <= clock) & (True if b is None else clock < b)
                # Average shifted windows per event, then combine events with a noisy OR.
                if shift == forecasts[0]:
                    m_near = np.zeros(len(clock), dtype=np.float32)
                    m_active = np.zeros(len(clock), dtype=np.float32)
                m_near += inside / len(forecasts)
                m_active += live / len(forecasts)
            near[i] = 1. - (1. - near[i]) * (1. - m_near)
            active[i] = 1. - (1. - active[i]) * (1. - m_active)
    values = np.stack((near, active), axis=-1) * fit.valid[..., None]
    return torch.from_numpy(values.clip(0, 1))


def fit_member(fit, data, cfg, seed):
    torch.manual_seed(seed)
    model = Residual(True)
    opt = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.008)
    target = soft_labels(fit, cfg.horizon_jitter)
    known_ep = torch.from_numpy(fit.has_a | (fit.status == "labeled"))
    confidence = np.select((fit.status == "labeled", fit.status == "automatic"), (1., .75), default=.40)
    trust = torch.from_numpy(confidence.astype(np.float32))
    valid = data["masks"]["valid"]
    supervised = known_ep[:, None] * valid * trust[:, None]
    early = data["masks"]["early"]
    # No A with an uncertain label is excluded from the ordinary negative loss.
    pos_weight = (target * supervised[..., None]).sum((0, 1))
    balance = ((supervised.sum() - pos_weight) / pos_weight.clamp_min(1.)).sqrt().clamp(1., 7.)
    offset = torch.tensor([cfg.prior_near, cfg.prior_active])
    weights = supervised[..., None] * (1. + (balance - 1.) * target)
    weights[..., 0] *= 1 + .35 * early.float()
    for _ in range(EPOCHS):
        for batch in torch.randperm(len(fit.ids)).split(BATCH):
            features = {k: v[batch] for k, v in data["features"].items()}
            logits, delta = model(features, data["margin"][batch], data["steps"][batch])
            loss = weighted_average(F.binary_cross_entropy_with_logits(logits, target[batch], reduction="none"),
                                    weights[batch])
            outside = data["masks"]["outside"][batch] & known_ep[batch, None]
            joint = joint_logits(logits)
            max_outside = F.softplus(joint.masked_fill(~outside, -80.).amax(dim=-1))
            loss += .18 * weighted_average(max_outside, outside.any(-1) * trust[batch])
            if cfg.unlabeled_mass:
                unsigned = (~known_ep[batch, None]) & valid[batch]
                # A bounded sensitivity analysis rather than an estimate of the true unlabelled prevalence.
                for head in (0, 1):
                    pos = supervised[batch] * target[batch, :, head]
                    z = logits[:, :, head]
                    marked = weighted_average(F.softplus(-z), pos)
                    unlabeled = weighted_average(F.softplus(z), unsigned)
                    marked_as_negative = weighted_average(F.softplus(z), pos)
                    if (unsigned.any() & (pos.sum() > 0)):
                        nnrisk = offset[head] * marked + (unlabeled - offset[head] * marked_as_negative).clamp_min(0.)
                        loss += cfg.unlabeled_mass * nnrisk
            loss += .034 * weighted_average(delta.square().mean(-1), valid[batch].float())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 3.)
            if not torch.isfinite(nn_norm):
                raise ValueError("Nonfinite uncertainty loss gradient")
            opt.step()
    return model.eval()


def main():
    torch.set_num_threads(6)
    fit, cal = (load_development(split, features=True) for split in ("fit", "calibration"))
    data, normalizers = as_data(fit)
    dev, _ = as_data(cal, normalizers)
    baseline = evaluate(first_flags((cal.base[:, :, 2:] > thresholds()[2:] + 1e-6).any(-1), cal.valid), cal)
    records, states, traces = {}, {}, {}
    masks = cal.masks()
    for name, cfg in VARIANTS.items():
        models = [fit_member(fit, data, cfg, seed) for seed in SEEDS]
        score = predict(models, dev)
        cutoff, _, _ = best_cut(score, cal, masks, (.58, .42), baseline)
        measured = evaluate(first_flags(score.astype(np.float64) > cutoff, cal.valid), cal, masks)
        records[name] = {"variant": asdict(cfg), "cutoff": cutoff, "calibration": measured}
        states[name] = [model.state_dict() for model in models]
        traces[name] = score
        print(name, measured, flush=True)
    path = ROOT / "uncertain_weights.pt"
    temporary = path.with_suffix(".tmp")
    torch.save({"states": states, "normalizers": normalizers}, temporary)
    temporary.replace(path)
    np.savez_compressed(ROOT / "uncertain_calibration_scores.npz", **traces)
    write_json(ROOT / "frozen_uncertain.json", {
        "candidates": records, "checkpoint": str(path), "checkpoint_sha256": file_sha256(path),
        "evaluation_seen": False, "epochs": EPOCHS, "seeds": SEEDS, "baseline_calibration": baseline,
    })


if __name__ == "__main__":
    main()
