"""Freeze a lower-false-alarm probe using grouped development and calibration data."""

import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import shutil

import numpy as np

from probe_train import Windows, stable_prob, write_json
from onset_select import cutoff_joint, read, read_segment


FORMULAS = {
    "near": (1., 0., 0., 0., 0.),
    "joint": (.62, .38, 0., 0., 0.),
    "lead": (.33, .67, 0., 0., 0.),
    "lead_long": (.43, .46, 0., .11, 0.),
    "post": (.59, .20, .21, 0., 0.),
    "weak_active": (.53, .34, 0., 0., .13),
    "active": (0., 0., 0., 0., 1.),
}
GOAL = {"near": .60, "early": .35, "off": .08, "active": .90}
ALPHA = (.048, .062, .074, .083, .098)
INTERVAL_OFFSETS = (-.025, -.012, 0., .012, .025)


def members(roots, v4):
    candidates = {}
    incumbent = _json(v4 / "frozen-onset.json")["recipe"]
    for root in roots:
        for name in _json(root / "frozen-models.json")["materialized"]:
            if name.startswith(("pose_", "phase_pose")):
                continue
            if name in candidates:
                # Retain the first checkpoint for an identical named fit.
                continue
            candidates[name] = root
    for name, _, _ in incumbent:
        if name not in candidates:
            raise ValueError(f"Missing v4 checkpoint for development comparison: {name}")
    return candidates, incumbent


def _json(path):
    return json.loads(path.read_text())


def old_interval(folder, segment, metric):
    cfg = _json(folder / "interval-checkpoint.json")
    if segment == "val":
        rows = {r["id"]: r["scores"] for r in read(folder / "interval-validation-scores.jsonl.gz")}
        return metric.pack([rows[r["id"]] for r in metric.rows]), cfg["threshold"]
    values = np.zeros(metric.valid.shape, dtype=np.float32)
    for name, formula, weight in cfg["recipe"]:
        if formula != "stop_after_b":
            raise ValueError(f"Unexpected interval formula {formula}")
        rows = {r["id"]: r["scores"] for r in read(folder / f"{segment}-{name}.jsonl.gz")}
        for i, row in enumerate(metric.rows):
            h = rows[row["id"]]
            v = stable_prob(np.asarray(h["active"], dtype=np.float32)) - .10 * stable_prob(np.asarray(h["after_b"], dtype=np.float32))
            values[i, :len(v)] += weight * v
    return values, cfg["threshold"]


def project(metric, raw, recipe=None):
    use = set((tag, f) for tag, f, _ in recipe) if recipe else {(tag, f) for tag in raw for f in FORMULAS}
    return {(tag, f): metric.pack([p @ np.asarray(FORMULAS[f], dtype=np.float32) for p in raw[tag]]) for tag, f in use}


def combine(bank, recipe):
    return sum(weight * bank[tag, formula] for tag, formula, weight in recipe)


def conditional(metric, bank, recipe, specialists, early=None):
    score = combine(bank, recipe)
    for task, expert in specialists.items():
        take = np.array([r["task"] == task for r in metric.rows])
        new = combine(bank, expert["recipe"])[take] * expert["scale"] + expert["intercept"]
        score[take] = (1 - expert["weight"]) * score[take] + expert["weight"] * new
    if early:
        for branch in early if isinstance(early, list) else [early]:
            score = np.maximum(score, combine(bank, branch["recipe"]) * branch["scale"] + branch["intercept"])
    return score


def counts(metric, alarm):
    x = alarm[metric.event_to_row]
    near = (x & metric.near).any(1)
    early = (x & metric.pre).any(1)
    active = (x & metric.during).any(1)
    success = metric.groups["success"]
    weak = metric.weak_empty.any(1)
    return np.array([len(near), near.sum(), early.sum(), active.sum(), metric.clean.any(1).sum(),
                     (alarm & metric.clean).any(1).sum(), weak.sum(), (alarm & metric.weak_empty).any(1).sum(),
                     success.sum(), near[success].sum()], dtype=int)


def rates(x):
    n, near, lead, live, negative, off, weak, alarm_weak, success, hit_success = x
    return np.array([near / max(1, n), lead / max(1, n), live / max(1, n), off / max(1, negative),
                     alarm_weak / max(1, weak), hit_success / max(1, success)])


def summary(x):
    p = rates(x)
    return {"events": int(x[0]), "near": int(x[1]), "early": int(x[2]), "active": int(x[3]), "eligible": int(x[4]),
            "off": int(x[5]), "weak_empty": int(x[6]), "alarmed_weak_empty": int(x[7]),
            "success_events": int(x[8]), "near_success_events": int(x[9]),
            "rates": dict(zip(("near", "early", "active", "off", "weak_empty", "near_success"), p.tolist(), strict=True)),
            "passes": {name: bool(p[i] <= threshold if name == "off" else p[i] >= threshold)
                       for i, (name, threshold) in enumerate((key, GOAL[key]) for key in ("near", "early", "active", "off"))}}


def utility(x):
    near, early, active, off, weak, recovered = rates(x)
    return .49 * near + .44 * early + .07 * recovered - 3.6 * max(off - .078, 0.) - .70 * max(.90 - active, 0.) - .035 * weak


def local_shifts(metric, score, fit, kind):
    if kind == "global":
        return {}
    fit &= metric.clean.any(1)
    if not fit.any():
        return {}
    shifts = {}
    task_names = np.asarray([row["task"] for row in metric.rows])
    full = metric.negative_max(score)
    global_cut = np.quantile(full[fit], .91)
    for task in sorted(set(task_names)):
        authorized = (task_names == task) & fit
        n = int(authorized.sum())
        if n < 12:
            continue
        delta = float((np.quantile(full[authorized], .91) - global_cut) * n / (n + 32))
        delta = float(np.clip(delta, -.10, .10))
        data = {"task": delta}
        if kind == "phase":
            # Use negative episode maxima in broad query phases with shrinkage.
            phases = []
            for offset in (0, 4, 8, 12, 16):
                high = offset + 4 if offset < 16 else metric.width
                slice_mask = metric.clean[:, offset:high]
                if not slice_mask.size:
                    phases.append(0.)
                    continue
                have = slice_mask.any(1) & authorized
                values = np.where(slice_mask, score[:, offset:high], -np.inf).max(1)[have]
                phases.append(float(np.clip((np.quantile(values, .92) - global_cut - delta) * len(values) / (len(values) + 120), -.06, .06))
                              if len(values) >= 10 else 0.)
            data["phase"] = phases
        shifts[task] = data
    return shifts


def offsets_for(task, query, shifts):
    source = shifts.get(task, {})
    phase = source.get("phase")
    return source.get("task", 0.) + (phase[min(query // 4, 4)] if phase is not None else 0.)


def shifted(metric, score, shifts):
    if not shifts:
        return score
    residual = np.asarray([[offsets_for(r["task"], q, shifts) for q in range(metric.width)] for r in metric.rows], dtype=np.float32)
    return score - residual


def shortlist(windows, bank, interval, base, incumbent):
    active = interval > base
    forced = (active & windows.clean).any(1)

    def value(recipe):
        s = combine(bank, recipe)
        negative = windows.negative_max(s)
        experiments = []
        for alpha in (.066, .088, .105):
            cut = cutoff_joint(negative, forced, alpha)
            experiments.append(utility(counts(windows, (s > cut) | active)))
        return float(np.mean(experiments))

    tags = {tag for tag, _ in bank}
    best = []
    solos = []
    for tag in sorted(tags):
        recipe = max(((value([(tag, f, 1.)]), [(tag, f, 1.)]) for f in FORMULAS if f != "active"), key=lambda entry: entry[0])
        solos.append(recipe)
    solos.sort(key=lambda row: row[0], reverse=True)
    best.extend(solos)
    best.append((value(incumbent), incumbent))
    for a, b in combinations(solos[:11], 2):
        for weight in (.30, .5, .7):
            recipe = [(*a[1][0][:2], weight), (*b[1][0][:2], 1. - weight)]
            best.append((value(recipe), recipe))
    for picked in combinations(solos[:7], 3):
        recipe = [(*candidate[1][0][:2], 1. / 3.) for candidate in picked]
        best.append((value(recipe), recipe))
    new_variants = [rec for rec in solos[:11] if all(rec[1][0][0] != entry[0] for entry in incumbent)]
    for _, solo in new_variants:
        for ratio in (.25, .5, .75):
            recipe = [(tag, f, w * (1 - ratio)) for tag, f, w in incumbent] + [(*solo[0][:2], ratio)]
            best.append((value(recipe), recipe))
    for prefixes in (("token_", "noise_"), ("dense_",), ("memory_", "stack_")):
        orthogonal = [row for row in solos if row[1][0][0].startswith(prefixes)]
        for _, solo in orthogonal[:2]:
            for _, core in solos[:3]:
                for weight in (.12, .24, .36):
                    recipe = [(*core[0][:2], 1. - weight), (*solo[0][:2], weight)]
                    best.append((value(recipe), recipe))
    best.sort(key=lambda row: row[0], reverse=True)
    return [recipe for _, recipe in best[:24]] + [incumbent] + [recipe for _, recipe in solos[:6]]


def tuning(metric, bank, interval, base, recipes):
    fold = np.asarray([row["fold"] for row in metric.rows])
    indices = [np.flatnonzero(fold == k) for k in range(3)]
    windows = [Windows([metric.rows[i] for i in ids], metric.width) for ids in indices]
    rows = []
    for recipe in recipes:
        score = combine(bank, recipe)
        for mode in ("global", "task", "phase"):
            processed = [shifted(metric, score, local_shifts(metric, score, (fold != k), mode)) for k in range(3)]
            negatives = [metric.negative_max(y) for y in processed]
            for offset in INTERVAL_OFFSETS:
                state = interval > base + offset
                forced = (state & metric.clean).any(1)
                for alpha in ALPHA:
                    values = []
                    for k, ids in enumerate(indices):
                        fit = fold != k
                        cut = cutoff_joint(negatives[k][fit], forced[fit], alpha)
                        high = (processed[k][ids] > cut) | state[ids]
                        values.append(counts(windows[k], high))
                    current = np.sum(values, axis=0)
                    rows.append({"recipe": recipe, "kind": mode, "budget": alpha, "interval_offset": offset,
                                 "objective": utility(current), "development": summary(current)})
    rank = sorted(rows, key=lambda r: r["objective"], reverse=True)
    near_feasible = [x for x in rank if x["development"]["rates"]["off"] <= .08 and x["development"]["rates"]["active"] >= .885]
    feasible = [x for x in near_feasible if x["development"]["rates"]["active"] >= .90]
    return (feasible or near_feasible or rank)[0], rank[:40]


def allocation(metric, score, keep, state, alpha, shrink):
    eligible = keep & metric.clean.any(1)
    available = int(alpha * eligible.sum())
    if not available:
        return {}
    names = np.asarray([r["task"] for r in metric.rows])
    points = []
    for task in sorted(set(names)):
        idx = np.flatnonzero((names == task) & keep)
        w = Windows([metric.rows[i] for i in idx], metric.width)
        value = score[idx]
        active = state[idx]
        negative = w.negative_max(value)
        forced = (active & w.clean).any(1)
        n = int(np.isfinite(negative).sum())
        if n < 10:
            continue
        clean = np.sort(negative[np.isfinite(negative) & ~forced])[::-1]
        if not len(clean):
            continue
        variants = []
        for extra in range(min(len(clean), max(2, int(.24 * n)) + 1)):
            cut = float(clean[extra])
            result = counts(w, (value > cut) | active)
            cost = result[5]
            benefit = .50 * result[1] + .49 * result[2] + .16 * result[3] - .045 * result[7] + .09 * result[9]
            if cost <= available:
                variants.append((cost, benefit - .32 * abs(cost - alpha * n), cut))
        if not variants:
            return {}
        points.append((task, n, variants))
    dynamic = {0: (0., {})}
    for task, count, variants in points:
        next_step = {}
        for used, (value, offsets) in dynamic.items():
            for cost, added, cut in variants:
                total = used + cost
                if total <= available and (total not in next_step or value + added > next_step[total][0]):
                    next_step[total] = value + added, {**offsets, task: (cut, count)}
        dynamic = next_step
    if not dynamic:
        return {}
    _, selected = max(dynamic.values(), key=lambda row: row[0])
    shared = cutoff_joint(metric.negative_max(score)[keep], (state & metric.clean).any(1)[keep], alpha)
    return {task: {"task": float(np.clip((cut - shared) * n / (n + shrink), -.30, .30))} for task, (cut, n) in selected.items()}


def tune_allocation(metric, bank, interval, base, initial):
    fold = np.asarray([r["fold"] for r in metric.rows])
    indices = [np.flatnonzero(fold == k) for k in range(3)]
    windows = [Windows([metric.rows[i] for i in ids], metric.width) for ids in indices]
    raw = combine(bank, initial["recipe"])
    active = interval > base + initial["interval_offset"]
    forced = (active & metric.clean).any(1)
    champion = initial
    for shrink in (24., 56., 120.):
        for alpha in (.062, .074, .083, .098):
            slate = np.zeros(10, dtype=int)
            for k, ids in enumerate(indices):
                fit = fold != k
                steps = allocation(metric, raw, fit, active, alpha, shrink)
                scored = shifted(metric, raw, steps)
                cut = cutoff_joint(metric.negative_max(scored)[fit], forced[fit], alpha)
                slate += counts(windows[k], (scored[ids] > cut) | active[ids])
            r = summary(slate)
            minimum = min(.90, initial["development"]["rates"]["active"])
            if r["rates"]["off"] <= .08 and r["rates"]["active"] >= minimum and utility(slate) > champion["objective"] + (.002 if champion is initial else 0.):
                champion = {**initial, "kind": "allocate", "budget": alpha, "shrink": shrink,
                            "development": r, "objective": utility(slate)}
    return champion


def learn_specialists(metric, bank, recipe, proposals, keep, base_state, strength):
    if not strength:
        return {}
    incumbent = combine(bank, recipe)
    value = [combine(bank, alternative) for alternative in proposals]
    task_names = np.asarray([r["task"] for r in metric.rows])
    result = {}
    for task in sorted(set(task_names)):
        ids = np.flatnonzero((task_names == task) & keep)
        rows = [metric.rows[i] for i in ids]
        windows = Windows(rows, metric.width)
        n = windows.clean.any(1)
        if n.sum() < 35 or len(windows.event_to_row) < 40:
            continue
        active = base_state[ids]
        forced = (active & windows.clean).any(1)
        origin = incumbent[ids]
        origin_neg = windows.negative_max(origin)[n]
        src = np.quantile(origin_neg, [.64, .90, .98])

        def evaluate(alarm_score):
            negatives = windows.negative_max(alarm_score)
            values = []
            for alpha in (.055, .083, .116):
                threshold = cutoff_joint(negatives, forced, alpha)
                c = counts(windows, (alarm_score > threshold) | active)
                near, lead, _, _, empty, _ = rates(c)
                values.append(.52 * near + .48 * lead - .04 * empty)
            return float(np.mean(values))

        champion = evaluate(origin) + .003
        for candidate, candidate_recipe in zip(value, proposals, strict=True):
            candidate = candidate[ids]
            ref = np.quantile(windows.negative_max(candidate)[n], [.64, .90, .98])
            scale = float(np.clip((src[-1] - src[0]) / max(ref[-1] - ref[0], .015), .45, 2.2))
            intercept = float(src[1] - scale * ref[1])
            mixed = (1 - strength) * origin + strength * (candidate * scale + intercept)
            score = evaluate(mixed)
            if score > champion:
                champion = score
                result[task] = {"recipe": candidate_recipe, "scale": scale, "intercept": intercept, "weight": strength}
    return result


def tune_specialists(metric, bank, interval, base, recipes, initial):
    fold = np.asarray([row["fold"] for row in metric.rows])
    indices = [np.flatnonzero(fold == k) for k in range(3)]
    windows = [Windows([metric.rows[i] for i in ids], metric.width) for ids in indices]
    candidates = recipes[:18]
    recipe = initial["recipe"]
    combo = initial
    for strength in (.25, .5, .75):
        state = interval > base + initial["interval_offset"]
        forced = (state & metric.clean).any(1)
        picked = [learn_specialists(metric, bank, recipe, candidates, fold != k, state, strength) for k in range(3)]
        raw = [conditional(metric, bank, recipe, variant) for variant in picked]
        for kind in ("global", "task", "phase"):
            adjusted = [shifted(metric, values, local_shifts(metric, values, fold != k, kind)) for k, values in enumerate(raw)]
            neg = [metric.negative_max(y) for y in adjusted]
            for alpha in ALPHA:
                total = np.zeros(10, dtype=int)
                for k, ids in enumerate(indices):
                    keep = fold != k
                    cut = cutoff_joint(neg[k][keep], forced[keep], alpha)
                    total += counts(windows[k], (adjusted[k][ids] > cut) | state[ids])
                report = summary(total)
                minimum_active = min(.90, initial["development"]["rates"]["active"])
                margin = .003 if combo is initial else 0.
                if report["rates"]["off"] <= .08 and report["rates"]["active"] >= minimum_active and utility(total) > combo["objective"] + margin:
                    combo = {**initial, "kind": kind, "budget": alpha, "strength": strength,
                             "development": report, "objective": utility(total)}
    if combo is initial:
        return initial, {}
    full = np.ones(len(metric.rows), dtype=bool)
    return combo, learn_specialists(metric, bank, recipe, candidates, full, interval > base + combo["interval_offset"], combo["strength"])


def align_early(main, other, safe, slack):
    src = np.quantile(main[safe], [.70, .93, .98])
    ref = np.quantile(other[safe], [.70, .93, .98])
    scale = float(np.clip((src[-1] - src[0]) / max(ref[-1] - ref[0], .018), .48, 2.1))
    return {"scale": scale, "intercept": float(src[1] - scale * ref[1] - slack)}


def tune_early_branch(metric, bank, interval, base, initial):
    recipe = initial["recipe"]
    score = combine(bank, recipe)
    fold = np.asarray([row["fold"] for row in metric.rows])
    indices = [np.flatnonzero(fold == k) for k in range(3)]
    windows = [Windows([metric.rows[i] for i in ids], metric.width) for ids in indices]
    state = interval > base + initial["interval_offset"]
    forced = (state & metric.clean).any(1)
    raw_negative = metric.negative_max(score)
    safe = np.isfinite(raw_negative) & ~forced
    leads = []
    for key, raw in bank.items():
        if key[1] not in {"lead", "lead_long"}:
            continue
        cut = cutoff_joint(metric.negative_max(raw), forced, .082)
        r = rates(counts(metric, (raw > cut) | state))
        leads.append((float(.29 * r[0] + .71 * r[1]), key))
    candidates = [key for _, key in sorted(leads, reverse=True)[:14]]
    champion, chosen = initial, None
    for key in candidates:
        other = bank[key]
        negative = metric.negative_max(other)
        for slack in (-.015, .01, .035, .065):
            predictions = []
            for k in range(3):
                fit = fold != k
                align = align_early(raw_negative, negative, safe & fit, slack)
                merged = np.maximum(score, other * align["scale"] + align["intercept"])
                predictions.append(shifted(metric, merged, local_shifts(metric, merged, fit.copy(), initial["kind"])))
            negatives = [metric.negative_max(val) for val in predictions]
            for alpha in ALPHA:
                result = np.zeros(10, dtype=int)
                for k, ids in enumerate(indices):
                    fit = fold != k
                    cut = cutoff_joint(negatives[k][fit], forced[fit], alpha)
                    result += counts(windows[k], (predictions[k][ids] > cut) | state[ids])
                r = summary(result)
                guard = min(.90, initial["development"]["rates"]["active"])
                if r["rates"]["off"] <= .08 and r["rates"]["active"] >= guard and utility(result) > champion["objective"] + (.002 if chosen is None else 0.):
                    champion = {**initial, "budget": alpha, "development": r, "objective": utility(result)}
                    chosen = {"recipe": [(*key, 1.)], **align_early(raw_negative, negative, safe, slack)}
    return champion, chosen


def greedy_branches(metric, base_score, pool, active, keep, budget, reserve, n_branches):
    ids = np.flatnonzero(keep)
    w = Windows([metric.rows[i] for i in ids], metric.width)
    state = active[ids]
    live = base_score[ids]
    forced = (state & w.clean).any(1)
    null = w.negative_max(live)
    cut = cutoff_joint(null, forced, budget * reserve)
    current = (live > cut) | state
    limit = int(w.clean.any(1).sum() * budget)
    resolved = []
    used = set()
    spread = max(.035, float(np.quantile(null[np.isfinite(null)], .95) - np.quantile(null[np.isfinite(null)], .80)))
    for branch in range(n_branches):
        front = counts(w, current)
        spare = limit - front[5]
        if spare < 0:
            break
        false = (current & w.clean).any(1)
        options = np.unique(np.rint(np.linspace(0, spare, min(spare + 1, 6))).astype(int))
        best = None
        for key, model in pool.items():
            if key[0] in used:
                continue
            s = model[ids]
            candidates = np.sort(w.negative_max(s)[w.clean.any(1) & ~false])[::-1]
            if not len(candidates):
                continue
            # Rescale slope around the original score's threshold. Only the
            # threshold crossing, not the scale, enters the development fit.
            neg = w.negative_max(s)[w.clean.any(1)]
            gain_scale = float(np.clip(spread / max(.025, np.quantile(neg, .95) - np.quantile(neg, .80)), .45, 2.2))
            for extra in options:
                c = float(candidates[min(extra, len(candidates) - 1)])
                alarm = current | (s > c)
                advance = counts(w, alarm) - front
                if advance[5] > spare:
                    continue
                gain = (.50 * advance[1] + .49 * advance[2] + .12 * advance[3] + .08 * advance[9] - .055 * advance[7])
                if n_branches > 1 and branch + 1 < n_branches:
                    gain -= 1.1 * advance[5]
                if gain > (best[0] if best else 1.0):
                    best = gain, key, alarm, {"recipe": [(*key, 1.)], "scale": gain_scale, "intercept": cut - gain_scale * c}
        if not best:
            break
        _, key, current, recipe = best
        resolved.append(recipe)
        used.add(key[0])
    return resolved


def tune_greedy(metric, bank, interval, base, initial):
    recipe = initial["recipe"]
    root = combine(bank, recipe)
    fold = np.asarray([r["fold"] for r in metric.rows])
    indices = [np.flatnonzero(fold == k) for k in range(3)]
    windows = [Windows([metric.rows[i] for i in ids], metric.width) for ids in indices]
    active = interval > base + initial["interval_offset"]
    forced = (active & metric.clean).any(1)
    pool = {key: value for key, value in bank.items() if key[1] in {"near", "lead"}}
    champion, choice = initial, None
    for depth in (2, 3):
        for reserve in (.63, .81):
            for budget in (.071, .086):
                configs = [greedy_branches(metric, root, pool, active, fold != k, budget, reserve, depth) for k in range(3)]
                raw = [conditional(metric, bank, recipe, {}, variants) for variants in configs]
                for kind in ("global", "task"):
                    preds = [shifted(metric, v, local_shifts(metric, v, fold != k, kind)) for k, v in enumerate(raw)]
                    neg = [metric.negative_max(v) for v in preds]
                    for alpha in (.062, .074, .083, .098):
                        total = np.zeros(10, dtype=int)
                        for k, ids in enumerate(indices):
                            fit = fold != k
                            cut = cutoff_joint(neg[k][fit], forced[fit], alpha)
                            total += counts(windows[k], (preds[k][ids] > cut) | active[ids])
                        report = summary(total)
                        guard = min(.90, initial["development"]["rates"]["active"])
                        if report["rates"]["off"] <= .08 and report["rates"]["active"] >= guard and utility(total) > champion["objective"] + (.002 if choice is None else 0.):
                            full = np.ones(len(metric.rows), dtype=bool)
                            choice = greedy_branches(metric, root, pool, active, full, budget, reserve, depth)
                            champion = {**initial, "budget": alpha, "kind": kind, "chosen_branches": len(choice),
                                        "development": report, "objective": utility(total)}
    return champion, choice


def interval_support_score(base, bank, support):
    if support is None:
        return base
    return base + support["weight"] * (combine(bank, support["recipe"]) - support["center"])


def tune_state(metric, bank, interval, base, initial):
    fold = np.asarray([r["fold"] for r in metric.rows])
    indices = [np.flatnonzero(fold == k) for k in range(3)]
    windows = [Windows([metric.rows[i] for i in ids], metric.width) for ids in indices]
    value = combine(bank, initial["recipe"])
    fitted = [shifted(metric, value, local_shifts(metric, value, fold != k, initial["kind"])) for k in range(3)]
    negatives = [metric.negative_max(data) for data in fitted]
    solos = []
    for key, score in bank.items():
        if key[1] != "active":
            continue
        neg = metric.negative_max(score)
        quality = 0.
        for level in (.035, .054, .08):
            flag = score > metric.quantile(neg, level, correction=False)
            result = counts(metric, flag)
            quality += (result[3] + .18 * result[1]) / result[0]
        solos.append((quality, [(*key, 1.)]))
    solos.sort(key=lambda row: row[0], reverse=True)
    pool = [r for _, r in solos[:9]]
    pool.extend([(*a[0][:2], .5), (*b[0][:2], .5)] for a, b in combinations(pool[:4], 2))
    champion, chosen = initial, None
    for recipe in pool:
        active = combine(bank, recipe)
        med = float(np.quantile(metric.negative_max(active)[metric.clean.any(1)], .80))
        for weight in (.035, .070, .115):
            support = {"recipe": recipe, "weight": weight, "center": med}
            state_score = interval_support_score(interval, bank, support)
            for delta in (-.012, 0., .012, .022, .031):
                iv = state_score > base + delta
                forced = (iv & metric.clean).any(1)
                for alpha in (.062, .074, .083, .098):
                    total = np.zeros(10, dtype=int)
                    for k, ids in enumerate(indices):
                        fit = fold != k
                        cut = cutoff_joint(negatives[k][fit], forced[fit], alpha)
                        total += counts(windows[k], (fitted[k][ids] > cut) | iv[ids])
                    r = summary(total)
                    guard = min(.90, initial["development"]["rates"]["active"])
                    if r["rates"]["off"] <= .08 and r["rates"]["active"] >= guard and utility(total) > champion["objective"] + (.002 if chosen is None else 0.):
                        champion = {**initial, "budget": alpha, "interval_offset": delta, "development": r, "objective": utility(total)}
                        chosen = support
    return champion, chosen


def calibration_cutoff(negatives, forced, rate):
    eligible = np.isfinite(negatives)
    n = int(eligible.sum())
    target = int(n * min(GOAL["off"], rate))
    budget = max(0, target - int((eligible & forced).sum()))
    choices = negatives[eligible & ~forced]
    if not len(choices):
        raise ValueError("Calibration has no eligible trajectories independent of interval alarms")
    k = max(0, len(choices) - budget - 1)
    return float(np.partition(choices, k)[k])


def main(args):
    sources, incumbent = members(args.runs, args.v4)
    _, wm, rows = read_segment("oof", sources)
    bank = project(wm, rows)
    iv, interval_cut = old_interval(args.v3, "oof", wm)
    recipes = shortlist(wm, bank, iv, interval_cut, incumbent)
    initial, leader = tuning(wm, bank, iv, interval_cut, recipes)
    selected, specialists = tune_specialists(wm, bank, iv, interval_cut, recipes, initial)
    with_lead, early = tune_early_branch(wm, bank, iv, interval_cut, initial)
    if with_lead["objective"] > selected["objective"]:
        selected, specialists = with_lead, {}
    else:
        early = None
    greedy, branches = tune_greedy(wm, bank, iv, interval_cut, initial)
    if branches and greedy["objective"] > selected["objective"]:
        selected, specialists, early = greedy, {}, branches
    budgeted = tune_allocation(wm, bank, iv, interval_cut, initial)
    if budgeted["objective"] > selected["objective"]:
        selected, specialists, early = budgeted, {}, None
    state_candidate, support = tune_state(wm, bank, iv, interval_cut, initial)
    if state_candidate["objective"] > selected["objective"]:
        selected, specialists, early = state_candidate, {}, None
    else:
        support = None
    print("Development selection", selected, flush=True)
    recipe = selected["recipe"]
    early_parts = early if isinstance(early, list) else [early] if early else []
    all_entries = list(recipe) + [entry for value in specialists.values() for entry in value["recipe"]]
    all_entries.extend(entry for part in early_parts for entry in part["recipe"])
    if support:
        all_entries.extend(support["recipe"])
    model_sources = {tag: sources[tag] for tag, _, _ in all_entries}
    raw_score = conditional(wm, bank, recipe, specialists, early)
    fit = np.ones(len(wm.rows), dtype=bool)
    if selected["kind"] == "allocate":
        offsets = allocation(wm, raw_score, fit, iv > interval_cut + selected["interval_offset"], selected["budget"], selected["shrink"])
    else:
        offsets = local_shifts(wm, raw_score, fit, selected["kind"])
    _, wc, raw = read_segment("cal", model_sources)
    bank_cal = project(wc, raw, all_entries)
    s = shifted(wc, conditional(wc, bank_cal, recipe, specialists, early), offsets)
    cis, original = old_interval(args.v3, "cal", wc)
    cis = interval_support_score(cis, bank_cal, support)
    interval_threshold = original + selected["interval_offset"]
    interval_high = cis > interval_threshold
    t = calibration_cutoff(wc.negative_max(s), (interval_high & wc.clean).any(1), selected["budget"])
    val = counts(wc, (s > t) | interval_high)
    legacy_models = {tag: sources[tag] for tag, _, _ in incumbent}
    _, old_cal, old_predictions = read_segment("cal", legacy_models)
    old_value = combine(project(old_cal, old_predictions, incumbent), incumbent)
    old_iv, old_cut = old_interval(args.v3, "cal", old_cal)
    old_state = old_iv > old_cut
    old_at_8 = calibration_cutoff(old_cal.negative_max(old_value), (old_state & old_cal.clean).any(1), GOAL["off"])
    args.out.mkdir(parents=True, exist_ok=False)
    digests = {}
    for tag, root in model_sources.items():
        path = root / f"{tag}.pt"
        shutil.copyfile(path, args.out / path.name)
        digests[tag] = sha256(path.read_bytes()).hexdigest()
    out = {"recipe": recipe, "specialists": specialists, "early": early, "interval_support": support,
           "forecast_threshold": t, "interval_threshold": interval_threshold, "offsets": offsets,
           "model_hashes": digests, "goal": GOAL, "selected": selected, "leaderboard": leader, "calibration": summary(val)}
    out["incumbent_at_8"] = {"forecast_threshold": old_at_8, "interval_threshold": old_cut,
                             "calibration": summary(counts(old_cal, (old_value > old_at_8) | old_state))}
    write_json(args.out / "frozen-probe.json", out)
    print("Frozen calibration", summary(val), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    for key in ("v3", "v4", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    main(parser.parse_args())
