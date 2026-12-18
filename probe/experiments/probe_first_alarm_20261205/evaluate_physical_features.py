"""Check frozen probe transfer to actual q25 runs and paired q50 controls."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from benchmark import Cohort, PRIOR, ROOT, evaluate, file_sha256, first_flags, load_development, read_json, write_json
from cadence_transfer import case_key, compare_by_layout, load, normalize
from evaluate_frozen import score_registry
from evaluate_trigger_precision import frozen_predictions as followup_predictions
from fit_matching_probe import Design, VIEWS, combine as combine_neighbor, compute_predictions, pool, project
from fit_paired_readouts import Setting, apply_directions, combine as combine_paired, transform
from train_decoupled_phase import frozen_predictions as decoupled_predictions, pool_physical
from train_slot_phase_probe import frozen_predictions as slot_predictions


INPUTS = ("vision", "ae", "proprio", "early", "late", "expert")


def reference_profiles():
    manifest = read_json(ROOT / "physical_matching_reference.json")
    model = ROOT / "physical_matching_reference.npz"
    if (file_sha256(model) != manifest["weights_sha256"]
            or file_sha256(ROOT / "layers/fit.npz") != manifest["fit_layer_sha256"]):
        raise ValueError("Physical reference files changed")
    reference = pool(load_development("fit", features=True), "fit")
    with np.load(model, allow_pickle=False) as archive:
        bank = {key: tuple(archive[f"{key}/{i}"] for i in range(4)) for key in VIEWS}
    return reference, bank


def external_scores(cohort, evidence, reference, scores, cutoffs):
    near_neighbor = compute_predictions(reference[0], evidence, reference[1])
    for name, row in read_json(ROOT / "frozen_matching.json")["candidates"].items():
        design = Design(**row["shape"])
        view = near_neighbor[design.family, design.phase_penalty, design.neighbors]
        scores[name] = combine_neighbor(cohort.base, view, design)
        cutoffs[name] = row["cutoff"]
    with np.load(ROOT / "paired_model.npz", allow_pickle=False) as archive:
        bank = {key: tuple(archive[f"{key}/{i}"] for i in range(4)) for key in VIEWS}
        views = project(evidence, bank)
        for name, row in read_json(ROOT / "frozen_paired.json")["candidates"].items():
            features = transform(evidence, views, Setting(**row["shape"]).family)
            coefficients = [archive[f"{name}/{key}"] for key in ("coef", "normal", "score_scale")]
            readout = apply_directions(evidence, features, *coefficients)
            scores[name] = combine_paired(cohort.base, readout, row["weight"])
            cutoffs[name] = row["cutoff"]
    for name, row in read_json(ROOT / "frozen_robust.json")["candidates"].items():
        if name in scores:
            continue
        scores[name] = sum(config["weight"] * np.clip((scores[component] - config["cutoff"]) / config["scale"], -4., 4.)
                           for component, config in row["components"].items())
        cutoffs[name] = row["cutoff"]


def capture(root, mode, raw):
    saved = {}
    for path in sorted((root / mode).glob("*.npz")):
        with np.load(path, allow_pickle=False) as f:
            ids, steps = f["ids"].tolist(), f["steps"]
            views = {key: f[key] for key in INPUTS}
            for i, case in enumerate(ids):
                key = normalize(case)
                n = int(np.count_nonzero(steps[i] >= 0))
                if key not in raw or key in saved or steps[i, :n].tolist() != [q["t"] for q in raw[key]["capture"]]:
                    raise ValueError(f"Misaligned physical features at {mode}/{case}")
                saved[key] = {x: views[x][i, :n] for x in INPUTS}
    return saved


def numeric_id(key):
    rnd, task, sel, layout = key
    return f"{rnd}_{task}_s{sel}_l{layout}"


def predictions(rows, features, keys, boundary, reference):
    ticks = [list(range(0, len(rows[k]["capture"]))) for k in keys]
    if boundary:
        ticks = [[j for j in idx if rows[k]["capture"][j]["t"] % 50 == 0]
                 for k, idx in zip(keys, ticks, strict=True)]
    shape = (len(keys), max(map(len, ticks)))
    steps = np.full(shape, -1, dtype=np.int32)
    base = np.zeros((*shape, 4), dtype=np.float32)
    alignment = {name: np.zeros((*shape, features[keys[0]][name].shape[-1]), dtype=np.float32) for name in INPUTS}
    ids = [numeric_id(k) for k in keys]
    alarms = np.zeros(shape, dtype=bool)
    original = np.zeros(shape, dtype=bool)
    for i, (key, wanted) in enumerate(zip(keys, ticks, strict=True)):
        raw, packed = rows[key]["capture"], features[key]
        n = len(wanted)
        for name in INPUTS:
            alignment[name][i, :n] = packed[name][wanted]
        events = [raw[j] for j in wanted]
        steps[i, :n] = [r["t"] for r in events]
        reading = [(r["v4_boundary"], r["boundary"]) if boundary else (r["v4"], r["dense"]) for r in events]
        base[i, :n] = [(*v4[:2], *v5[:2]) for v4, v5 in reading]
        alarms[i, :n] = [v5[2] for _, v5 in reading]
        original[i, :n] = [v4[2] for v4, _ in reading]
    status = np.full(len(ids), "unlabeled")
    # Modeling buffers receive only tick/score/feature information. Labels are attached
    # after prediction, and the retained release alarms check the arithmetic.
    cohort = Cohort(ids, steps, base, [[] for _ in ids], status, np.zeros(len(ids), dtype=bool),
                    np.full(len(ids), -1), {k: alignment[k] for k in ("vision", "ae", "proprio")}, ids)
    with TemporaryDirectory(prefix="rd-cadence-") as temp:
        layer_path = Path(temp) / "features.npz"
        np.savez(layer_path, ids=np.array(ids), steps=steps, **{k: alignment[k] for k in ("early", "late", "expert")})
        scores, cutoffs = score_registry(cohort, layer_path)
        decoupled = decoupled_predictions(cohort, "physical", layers_path=layer_path)
        external_scores(cohort, pool_physical(cohort, layer_path), reference, scores, cutoffs)
    for name, (score, cutoff) in (followup_predictions(cohort) | decoupled | slot_predictions(cohort)).items():
        scores[name], cutoffs[name] = score, cutoff
    projected = {name: first_flags(scores[name].astype(np.float64) > cutoff, cohort.valid) for name, cutoff in cutoffs.items()}
    saved = first_flags(alarms, cohort.valid)
    if not np.array_equal(projected["已发布 V5"], saved):
        raise ValueError("Released V5 alarms disagree with retained physical replay")
    projected["原版 V3+V4"] = first_flags(original, cohort.valid)
    gate = read_json(PRIOR / "frozen.json")["rule"]
    near, active = base[..., 2], base[..., 3]
    n, a = (gate[f"{key}_threshold"] + gate["tie_margin"] for key in ("onset", "interval"))
    mask = (near > n) | (active > a) | ((near > n - gate["onset_relaxation"]) & (active > a - gate["interval_relaxation"]))
    projected["旧 V5 门控"] = first_flags(mask, cohort.valid)
    cohort.events = [rows[k]["truth"]["events"] for k in keys]
    masks = cohort.masks()
    by_episode = {name: np.column_stack((cohort.has_a, *(np.any(flag & masks[k], axis=1)
                                 for k in ("near", "combined", "outside"))))
                  for name, flag in projected.items()}
    return {name: evaluate(flag, cohort, masks) for name, flag in projected.items()}, by_episode, (scores, cutoffs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path)
    parser.add_argument("features", type=Path)
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--new-seeds", action="store_true")
    parser.add_argument("--paired-new-seeds", action="store_true")
    parser.add_argument("--output", type=Path)
    params = parser.parse_args()
    torch.set_num_threads(3)
    reference = reference_profiles()
    plan_name = "q50_new_seed_plan.json" if params.new_seeds or params.paired_new_seeds else "q25_development_plan.json"
    plan = {case_key(r): r for r in read_json(ROOT / plan_name)["full_development"]}
    if params.new_seeds:
        q50 = load(params.traces, "q50", plan)
        fq50 = capture(params.features, "q50", q50)
        keys = sorted(fq50)
        if not keys or (not params.partial and len(keys) != len(plan)):
            raise ValueError(f"Missing new-seed q50 features: {len(keys)}/{len(plan)}")
        outcomes, by_episode, _ = predictions(q50, fq50, keys, False, reference)
        reference = by_episode["已发布 V5"]
        write_json(params.output or ROOT / "new_seed_q50_confirmation.json", {
            "scope": "New policy seeds in prespecified held-out layouts, fixed q50 and state-rule A/B.",
            "complete_cases": len(keys), "cases": [numeric_id(k) for k in keys],
            "scores": outcomes, "paired_delta_vs_v5_ci95_pp": {
                name: compare_by_layout(keys, reference, rows) for name, rows in by_episode.items()
                if name != "已发布 V5"},
        })
        print(f"{len(keys)} new-seed q50 captures and {len(outcomes)} frozen probes verified")
        return
    q25, q50 = (load(params.traces, mode, plan) for mode in ("q25", "q50"))
    fq25, fq50 = (capture(params.features, mode, rows) for mode, rows in (("q25", q25), ("q50", q50)))
    matched = sorted(fq25.keys() & fq50.keys())
    if not matched or (not params.partial and len(matched) != len(plan)):
        raise ValueError(f"Missing paired physical features: {len(matched)}/{len(plan)}")
    jobs = {"q25_dense": (q25, fq25, False), "q25_boundary": (q25, fq25, True), "q50": (q50, fq50, False)}
    modeled = {name: predictions(rows, features, matched, boundary, reference)
               for name, (rows, features, boundary) in jobs.items()}
    diagnostic = {name: {"models_at_each_clock": {mode: result[0][name] for mode, result in modeled.items()},
                         "observation_only_intervals_pp": compare_by_layout(matched, modeled["q25_boundary"][1][name],
                                                                          modeled["q25_dense"][1][name]),
                         "execution_schedule_intervals_pp": compare_by_layout(matched, modeled["q50"][1][name],
                                                                              modeled["q25_boundary"][1][name])}
                  for name in modeled["q50"][0]}
    write_json(params.output or ROOT / "cadence_candidate_transfer.json", {
        "scope": ("Frozen q50 probes, new-seed held-layout paired resets with separate A/B."
                  if params.paired_new_seeds
                  else "Frozen q50 probes, matched development resets, per-run A/B and a fixed-execution clock comparison."),
        "paired": len(matched), "cases": [numeric_id(k) for k in matched], "methods": diagnostic,
    })
    print(f"{len(matched)} paired development captures and {len(diagnostic)} frozen probes verified")


if __name__ == "__main__":
    with threadpool_limits(8):
        main()
