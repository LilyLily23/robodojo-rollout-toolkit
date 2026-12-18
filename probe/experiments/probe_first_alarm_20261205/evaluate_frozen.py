"""Score all frozen alternatives once against the canonical 408 reset-q50 rollouts."""
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from benchmark import (METRIC_NAMES, PRIOR, ROOT, counts_by_episode, evaluate, file_sha256, first_flags,
                       load_evaluation, read_json, thresholds, write_json)
from audit_calibration import published
from fit_context_thresholds import apply_offsets
from fit_normal_profile import NormalProfile
from fit_score_fusion import Fusion
from fit_temporal_gate import TemporalGate
from search_multistate_probe import Config, Readout, data_for, layers_for, read, score
from train_first_alarm import Residual, Variant, as_data, predict as predict_first
from train_phase_heads import PhaseReadout, PhaseVariant, build_data, predict as predict_phase
from train_uncertain_ab import Variant as UncertainVariant


def checkpoint(path, digest):
    if file_sha256(path) != digest:
        raise ValueError(f"Unexpected frozen weight content: {path}")
    return torch.load(path, map_location="cpu", weights_only=True)


def load_registry(stem):
    path = ROOT / f"frozen_{stem}.json"
    data = read_json(path)
    if data.get("evaluation_seen") is not False:
        raise ValueError(f"Missing frozen provenance in {path}")
    return data


def score_registry(cohort, layer_path, evaluation_scores=False):
    manifests = {name: load_registry(name) for name in
                 ("fusion", "context", "first_alarm", "phase", "matching", "paired", "multistate", "robust",
                  "uncertain", "temporal", "normal")}
    outputs, cutoffs = {"已发布 V5": published(cohort)}, {"已发布 V5": 0.}
    for name in ("fusion", "context"):
        for method, config in manifests[name]["candidates"].items():
            base = Fusion(**config["shape" if name == "fusion" else "base_shape"]).score(cohort.base, thresholds())
            if name == "context":
                base = apply_offsets(base, cohort, config["task_shift"], config["phase_shift"])
            outputs[method] = base
            cutoffs[method] = config["cutoff"]
    for method, row in manifests["temporal"]["candidates"].items():
        outputs[method] = TemporalGate(**row["shape"]).score(cohort.base, cohort.steps, thresholds())
        cutoffs[method] = row["cutoff"]
    for method, row in manifests["normal"]["candidates"].items():
        profile = NormalProfile(*row["settings"], shift_basis=row["shift_basis"])
        outputs[method] = profile.score(cohort, row["bias"])
        cutoffs[method] = row["cutoff"]
    for family, cls, config_cls, data_wrapper, inference in (
        ("first_alarm", Residual, Variant, as_data, predict_first),
        ("uncertain", Residual, UncertainVariant, as_data, predict_first),
        ("phase", PhaseReadout, PhaseVariant, build_data, predict_phase),
    ):
        data = manifests[family]
        weights = checkpoint(Path(data["checkpoint"]), data["checkpoint_sha256"])
        if family == "phase":
            packed, _ = data_wrapper(cohort, layer_path, weights["normalizers"])
        else:
            packed, _ = data_wrapper(cohort, weights["normalizers"])
        for method, config in data["candidates"].items():
            cfg = config_cls(**config["variant"])
            models = []
            for state in weights["states"][method]:
                settings = cfg if family == "phase" else (cfg.use_hidden if family == "first_alarm" else True)
                model = cls(settings).eval()
                model.load_state_dict(state)
                models.append(model)
            outputs[method] = inference(models, packed, cfg) if family == "phase" else inference(models, packed)
            cutoffs[method] = config["cutoff"]
    if evaluation_scores:
        for family in ("matching", "paired"):
            with np.load(ROOT / f"{family}_evaluation_scores.npz", allow_pickle=False) as packed:
                if set(packed.files) != set(manifests[family]["candidates"]):
                    raise ValueError(f"Unexpected {family} prediction roster")
                for method, config in manifests[family]["candidates"].items():
                    outputs[method] = packed[method]
                    cutoffs[method] = config["cutoff"]
    multi = manifests["multistate"]
    weights = checkpoint(ROOT / "multistate_weights.pt", multi["weights_sha256"])
    packed, _ = data_for(cohort, layers_for(cohort, "frozen inference", path=layer_path), scaling=weights["scaling"])
    for method, row in multi["candidates"].items():
        config = Config(**row["config"])
        models = []
        for state in weights["states"][method]:
            model = Readout(config).eval()
            model.load_state_dict(state)
            models.append(model)
        prediction = np.stack([read(model, packed) for model in models]).mean(0)
        outputs[method] = score(cohort.base, prediction, config, row["alpha"], row["active_boost"])
        cutoffs[method] = row["cutoff"]
    for method, row in manifests["robust"]["candidates"].items():
        if not row["components"].keys() <= outputs.keys():
            if evaluation_scores:
                raise ValueError(f"Incomplete components for {method}")
            continue
        outputs[method] = sum(config["weight"] * np.clip((outputs[component] - config["cutoff"]) / config["scale"], -4., 4.)
                              for component, config in row["components"].items())
        cutoffs[method] = row["cutoff"]
    for method, signals in outputs.items():
        if signals.shape != cohort.steps.shape or not np.isfinite(signals[cohort.valid]).all():
            raise ValueError(f"Nonfinite or unaligned score trace: {method}")
    return outputs, cutoffs


def data_and_traces(cohort, flags):
    outputs, cutoffs = score_registry(cohort, ROOT / "layers/evaluation.npz", evaluation_scores=True)
    reconstructed = first_flags(outputs["已发布 V5"] > cutoffs["已发布 V5"], cohort.valid)
    if not np.array_equal(reconstructed, first_flags(flags[..., 1], cohort.valid)):
        raise ValueError("Released V5 thresholds do not reproduce its capture log")
    return outputs, cutoffs


def paired(base, compare, groups):
    grouped = [np.asarray(index) for index in groups.values()]
    left = np.stack([base[index].sum(0) for index in grouped])
    right = np.stack([compare[index].sum(0) for index in grouped])
    rms = np.random.default_rng(2419).integers(len(groups), size=(4000, len(groups)))
    l, r = left[rms].sum(1), right[rms].sum(1)
    intervals = []
    for col, den1, den2 in ((1, l[:, 0], r[:, 0]), (2, l[:, 0], r[:, 0]), (3, np.full(len(l), len(base)), np.full(len(r), len(compare)))):
        keep = (den1 > 0) & (den2 > 0)
        intervals.append(np.quantile(100. * (r[keep, col] / den2[keep] - l[keep, col] / den1[keep]), (.025, .975)).tolist())
    return dict(zip(METRIC_NAMES, intervals, strict=True))


def pareto(scores):
    def dominates(a, b):
        no_worse = a["near"] >= b["near"] and a["combined"] >= b["combined"] and a["outside"] <= b["outside"]
        strictly = a["near"] > b["near"] or a["combined"] > b["combined"] or a["outside"] < b["outside"]
        return no_worse and strictly
    return [method for method, score in scores.items() if not any(dominates(other, score) for other in scores.values())]


def main():
    torch.set_num_threads(4)
    roster = read_json(ROOT / "evaluation_preregistered.json")
    sources = {name: file_sha256(ROOT / name) for name in roster["sha256"]}
    if sources != roster["sha256"]:
        raise ValueError("One or more files changed after the evaluation roster was frozen")
    cohort, flags = load_evaluation(features=True)
    signals, cutoffs = data_and_traces(cohort, flags)
    masks = cohort.masks()
    # Existing V5 gate is operating on the same frozen continuous base readout.
    gate = read_json(PRIOR / "frozen.json")["rule"]
    n, a = cohort.base[..., 2], cohort.base[..., 3]
    near_cut = gate["onset_threshold"] + gate["tie_margin"]
    act_cut = gate["interval_threshold"] + gate["tie_margin"]
    gate_flags = ((n > near_cut) | (a > act_cut) |
                  ((n > near_cut - gate["onset_relaxation"]) & (a > act_cut - gate["interval_relaxation"])))
    first = {"原版 V3+V4": first_flags(flags[..., 0], cohort.valid), "旧 V5 门控": first_flags(gate_flags, cohort.valid)}
    first.update({method: first_flags(trace.astype(np.float64) > cutoffs[method], cohort.valid)
                  for method, trace in signals.items()})
    current = {method: evaluate(predictions, cohort, masks) for method, predictions in first.items()}
    existing = read_json(PRIOR / "reset_q50_scores.json")["state_rule_ab"]["scores"]
    for new, old in (("已发布 V5", "V5"), ("原版 V3+V4", "V3+V4"), ("旧 V5 门控", "V5 + frozen gate")):
        raw = existing[old]
        expected = (raw["all"]["near"], raw["all"]["expanded"], raw["off"]["alarmed"])
        if expected != tuple(current[new][metric] for metric in METRIC_NAMES):
            raise ValueError(f"Canonical baseline {old} does not match: {current[new]}")
    groups = defaultdict(list)
    for i, case in enumerate(cohort.ids):
        groups[case.split("_", 1)[1]].append(i)
    episodes = {method: counts_by_episode(first_alarm, masks, cohort.has_a) for method, first_alarm in first.items()}
    changes = {method: paired(episodes["已发布 V5"], counts, groups) for method, counts in episodes.items() if method != "已发布 V5"}
    baseline = current["已发布 V5"]
    matched_target = [name for name, row in current.items() if name not in ("已发布 V5", "原版 V3+V4", "旧 V5 门控")
                      and row["near"] >= baseline["near"]
                      and row["combined"] >= baseline["combined"] and row["outside"] < baseline["outside"]]
    higher_target = [name for name in matched_target if current[name]["near"] >= baseline["near"] + 5
                     and current[name]["combined"] >= current["原版 V3+V4"]["combined"]
                     and current[name]["outside"] <= 48]
    result = {
        "provenance": sources,
        "scope": "Frozen rules, identical fixed-q50 reset captures, per-episode state-rule A/B, first alarms only.",
        "scores": current, "paired_delta_vs_v5_ci95_pp": changes, "pareto": pareto(current),
        "meets_baseline_target": matched_target, "meets_raised_target": higher_target,
    }
    np.savez_compressed(ROOT / "evaluation_first_alarms.npz", ids=np.array(cohort.ids), steps=cohort.steps, **first)
    write_json(ROOT / "results_first_alarm.json", result)
    for method, stats in current.items():
        na, episodes = stats["episodes_with_a"], stats["episodes"]
        print(f"| {method} | {stats['near']/na:.1%} | {stats['combined']/na:.1%} "
              f"| {stats['outside']/episodes:.1%}（{stats['outside']}/{episodes}） |")
    print("Primary target:", matched_target)
    print("Raised target:", higher_target)


if __name__ == "__main__":
    main()
