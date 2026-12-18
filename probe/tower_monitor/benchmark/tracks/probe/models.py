"""CPU baselines for same-query tower action-expert activations."""

from statistics import median
from time import perf_counter_ns

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from capture_data import HIDDEN_DIM, HORIZON, loss_interval, require

MODEL_SCHEMA = "tower-probe-model/v1"
LOGREG = "hidden-logreg/v1"
PHASE_PCA = "hidden-phase-pca/v1"
FORECAST = "hidden-chunk-median-forecast/v1"
FIT_SMOKE = "real-train-canary-smoke"
FIT_DEV = "train-development"
EPS = 1e-6


def positive_queries(capture, target, supervision):
    q = capture.query_step
    if supervision == "window":
        if target.get("window") is None:
            return np.zeros(len(q), dtype=bool)
        first, last = target["window"]
        return (q >= first) & (q <= last)
    lo, hi = loss_interval(target)
    return (q < lo) & (hi <= q + capture.executed_count)


def fit_logreg(captures, targets, supervision="next-chunk", l2=0.02):
    require(supervision in ("window", "next-chunk"), "Unknown logistic supervision")
    require(np.isfinite(l2) and l2 > 0, "L2 must be finite and positive")
    samples, labels, weights, offsets, events = [], [], [], [], []
    layout_counts = {0: set(), 1: set()}
    for capture in captures:
        target = targets[capture.id]
        if target["target"] == "unknown":
            continue
        label = int(target["target"] == "positive")
        if label:
            selected = positive_queries(capture, target, supervision)
        else:
            selected = np.ones(len(capture.query_step), dtype=bool)
        count = int(selected.sum())
        if not count:
            continue
        samples.append(capture.hidden[selected])
        labels.extend([label] * count)
        weights.extend([1.0 / count] * count)
        layout_counts[label].add(capture.layout_key)
        if label:
            chosen = capture.query_step[selected].tolist()
            events.append({"id": capture.id, "queries": chosen})
            offsets.extend(target["loss_step"] - step for step in chosen)
    require(set(labels) == {0, 1}, f"Need both classes on the query grid for {supervision} supervision")
    x, y = np.concatenate(samples).astype(np.float64), np.asarray(labels, dtype=np.float64)
    center = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), EPS)
    design = np.column_stack(((x - center) / scale, np.ones(len(x))))
    weights = np.asarray(weights, dtype=np.float64)
    for label in (0, 1):
        belongs = y == label
        weights[belongs] *= 0.5 / weights[belongs].sum()

    def objective(params):
        logits = design @ params
        loss = np.dot(weights, np.logaddexp(0, logits) - y * logits)
        gradient = design.T @ (weights * (expit(logits) - y))
        gradient[:-1] += l2 * params[:-1]
        return float(loss + l2 / 2 * np.dot(params[:-1], params[:-1])), gradient

    result = minimize(objective, np.zeros(HIDDEN_DIM + 1), method="L-BFGS-B", jac=True,
                      options={"maxiter": 1000, "ftol": 1e-12, "gtol": 1e-8})
    require(result.success and np.isfinite(result.x).all(), f"Logistic fit failed: {result.message}")
    return {
        "method": LOGREG, "supervision": supervision, "l2": l2,
        "center": center.tolist(), "scale": scale.tolist(),
        "coef": result.x[:-1].tolist(), "intercept": float(result.x[-1]),
        "fit": {
            "positive_queries": int(y.sum()), "negative_queries": int((y == 0).sum()),
            "positive_layouts": len(layout_counts[1]), "negative_layouts": len(layout_counts[0]),
            "training_positive_events": events, "iterations": int(result.nit),
            "objective": float(result.fun), "gradient_linf": float(np.linalg.norm(result.jac, ord=np.inf)),
        },
        "forecast_offset_steps": int(median(offsets)) if supervision == "next-chunk" else None,
    }


def phase_residual(centered, basis):
    return centered - (centered @ basis.T) @ basis


def fit_phase_pca(captures, targets, phases, phase_source, rank=8):
    require(type(rank) is int and 1 <= rank < HIDDEN_DIM, "Expected PCA rank in [1, 1023]")
    blocks, weights, layouts = {}, {}, {}
    for capture in captures:
        if targets[capture.id]["target"] != "negative":
            continue
        stages = phases[capture.id]
        for stage in set(stages.tolist()):
            x = capture.hidden[stages == stage]
            blocks.setdefault(stage, []).append(x)
            weights.setdefault(stage, []).extend([1.0 / len(x)] * len(x))
            layouts.setdefault(stage, set()).add(capture.layout_key)
    fitted = {}
    for stage, parts in sorted(blocks.items()):
        x = np.concatenate(parts).astype(np.float64)
        max_rank = min(rank, len(x) - 2)
        if max_rank < 1:
            continue
        weight = np.asarray(weights[stage], dtype=np.float64)
        weight /= weight.sum()
        center = np.average(x, axis=0, weights=weight)
        centered = x - center
        _, singular, vectors = np.linalg.svd(centered * np.sqrt(weight[:, None]), full_matrices=False)
        tolerance = np.finfo(np.float64).eps * max(x.shape) * singular[0]
        used_rank = min(max_rank, int((singular > tolerance).sum()))
        if not used_rank:
            continue
        basis = vectors[:used_rank]
        residual = phase_residual(centered, basis)
        rms = float(np.sqrt(weight @ np.sum(residual**2, axis=1)))
        if rms <= EPS:
            continue
        fitted[stage] = {
            "center": center.tolist(), "basis": basis.tolist(), "residual_rms": rms,
            "rank": used_rank, "reference_queries": len(x), "reference_episodes": len(parts),
            "reference_layouts": len(layouts[stage]),
        }
    require(len(fitted) >= 2, "Need at least two supported stages for stage-matched PCA")
    return {"method": PHASE_PCA, "rank_cap": rank, "phase_source": phase_source, "stages": fitted,
            "stages_without_basis": sorted(set(np.concatenate(list(phases.values()))) - set(fitted))}


def build_readout(model):
    if model["method"] == LOGREG:
        center, scale, coef = (np.asarray(model[key], dtype=np.float64) for key in ("center", "scale", "coef"))
        intercept = model["intercept"]
        require(all(x.shape == (HIDDEN_DIM,) and np.isfinite(x).all() for x in (center, scale, coef))
                and (scale > 0).all() and np.isfinite(intercept), "Invalid logistic weights")

        def logreg(hidden):
            return float(expit(((hidden - center) / scale) @ coef + intercept)), None

        return logreg
    require(model["method"] == PHASE_PCA, "Unknown probe method")
    stages = model["stages"]
    names = sorted(stages)
    centers = np.asarray([stages[name]["center"] for name in names], dtype=np.float64)
    bases = [np.asarray(stages[name]["basis"], dtype=np.float64) for name in names]
    scales = [stages[name]["residual_rms"] for name in names]
    require(len(names) >= 2 and centers.shape == (len(names), HIDDEN_DIM) and np.isfinite(centers).all()
            and all(np.isfinite(scale) and scale > 0 for scale in scales)
            and all(basis.ndim == 2 and 0 < len(basis) < HIDDEN_DIM and basis.shape[1] == HIDDEN_DIM
                    and np.isfinite(basis).all() for basis in bases), "Invalid phase PCA weights")

    def pca(hidden):
        centered = hidden - centers
        choice = int(np.argmin(np.sum(centered**2, axis=1)))
        residual = phase_residual(centered[choice], bases[choice])
        return float(np.linalg.norm(residual) / scales[choice]), names[choice]

    return pca


def predict_rows(model, captures, delay_steps=0.0):
    require(np.isfinite(delay_steps) and delay_steps >= 0, "Delay must be finite and nonnegative")
    require(model["schema"] == MODEL_SCHEMA, "Unsupported model schema")
    require(all(capture.policy_signature == model["policy_signature"] for capture in captures),
            "Training and inference policy signatures differ")
    require(model["fit_scope"] != FIT_SMOKE or all(capture.split == "train" for capture in captures),
            "This canary smoke model is restricted to train layouts")
    readout = build_readout(model)
    readout(captures[0].hidden[0])  # Warm the small BLAS calls before timing.
    timing = "synchronous_control_clock" if delay_steps == 0 else "nominal_fixed_delay"
    rows = []
    for capture in captures:
        points, phases, elapsed = [], [], []
        for q, hidden in zip(capture.query_step.tolist(), capture.hidden, strict=True):
            start = perf_counter_ns()
            risk, phase = readout(hidden)
            elapsed.append((perf_counter_ns() - start) / 1000)
            available = q + delay_steps if delay_steps else q
            require(np.isfinite(risk) and np.isfinite(available), f"{capture.id}: nonfinite prediction or timing")
            points.append([q, available, risk])
            if phase is not None:
                phases.append([q, phase])
        rows.append({"id": capture.id, "points": points, "input": "same-query-action-expert-mean-1024f32",
                     "method": model["method"], "fit_scope": model["fit_scope"],
                     "control_readiness": timing, "delay_steps": delay_steps,
                     "cpu_score_us_p50": float(np.median(elapsed)), "cpu_score_us_p95": float(np.percentile(elapsed, 95)),
                     "end_to_end_latency_ms": None, **({"routed_phases": phases} if phases else {})})
    return rows


def forecast_rows(model, scores, lead_steps=5):
    offset = model.get("forecast_offset_steps")
    require(model["method"] == LOGREG and type(offset) is int and 1 <= offset <= HORIZON,
            "Forecast requires a next-chunk logistic model with a training offset")
    require(type(lead_steps) is int and 1 <= lead_steps <= HORIZON, "Lead must be in [1, 50] control steps")
    rows = []
    for row in scores:
        forecasts = []
        for q, ready, risk in row["points"]:
            estimated_loss = q + offset
            due = estimated_loss - lead_steps
            forecasts.append({"query_step": q, "risk_available_step": ready, "risk": risk,
                              "predicted_loss_step": estimated_loss,
                              "candidate_dispatch_step": due if ready <= due < q + HORIZON else None})
        rows.append({"id": row["id"], "method": FORECAST, "fit_scope": model["fit_scope"],
                     "horizon_steps": HORIZON, "lead_steps": lead_steps, "forecasts": forecasts})
    return rows
