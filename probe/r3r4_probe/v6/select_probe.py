"""Select a causal probe recipe on grouped development and calibration rows."""

import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import shutil

import numpy as np

from train_probe import Windows, write_json
from probe_select import (FORMULAS, GOAL, calibration_cutoff, combine, counts, local_shifts,
                          members, old_interval, project, read_segment, shifted, summary)


PHASE_EDGES = (0, 3, 7, 12, 17)


def previous(x, first=None):
    return np.concatenate((x[:, :1] if first is None else np.full((len(x), 1), first, dtype=x.dtype), x[:, :-1]), axis=1)


def forecast_value(score, last, rise):
    return score + rise * (score - last)


def interval_value(iv, last, onset, confirm, sustain):
    return iv + confirm * np.clip(onset - .61, -.50, .37) + sustain * np.clip(last - .70, -.50, .25)


def supported_value(score, support, bank):
    if support is not None:
        signal = bank[tuple(support["member"])]
        score = score + support["weight"] * (signal - support["center"])
    return score


def pooled(values, weights, mode="mean"):
    values = np.asarray(values, dtype=np.float32)
    weights = np.asarray(weights, dtype=np.float32).reshape((-1,) + (1,) * (values.ndim - 1))
    center = (values * weights).sum(axis=0)
    if mode == "odds":
        p = values.clip(1e-5, 1 - 1e-5)
        logit = (weights * np.log(p / (1 - p))).sum(axis=0)
        return 1. / (1. + np.exp(-logit))
    if mode.startswith("spread"):
        sign = -.47 if mode == "spread-penalty" else .39
        std = np.sqrt((((values - center) ** 2) * weights).sum(axis=0))
        return center + sign * std
    return center


def core_score(bank, recipe, pooling="mean"):
    if pooling == "mean":
        return combine(bank, recipe)
    values = [bank[tag, formula] for tag, formula, _ in recipe]
    return pooled(values, [weight for _, _, weight in recipe], pooling)


def combine_specialists(metric, bank, recipe, specialists, pooling="mean"):
    score = core_score(bank, recipe, pooling)
    for task, item in specialists.items():
        selected = np.asarray([row["task"] == task for row in metric.rows])
        alt = bank[tuple(item["member"])][selected]
        score[selected] = score[selected] * (1 - item["weight"]) + item["weight"] * (alt * item["scale"] + item["offset"])
    return score


def affine_terms(table, task, query):
    phase = sum(query >= p for p in PHASE_EDGES[1:])
    return table.get(task, [(1., 0.)] * len(PHASE_EDGES))[phase]


def apply_affine(metric, values, table):
    if not table:
        return values
    out = values.copy()
    for i, row in enumerate(metric.rows):
        phases = table.get(row["task"])
        if phases is None:
            continue
        for start, stop, (scale, bias) in zip(PHASE_EDGES, (*PHASE_EDGES[1:], metric.width), phases, strict=True):
            out[i,start:stop] = values[i,start:stop] * np.float32(scale) + np.float32(bias)
    return out


def fit_affine(metric, score, keep, forced, shrink, phase_strength):
    masks = metric.clean & keep[:, None] & ~forced[:, None]
    all_null = np.where(masks, score, -np.inf).max(1)
    q = [.65, .85, .96]
    center = np.quantile(all_null[np.isfinite(all_null)], q)
    span = max(.04, center[-1] - center[0])
    tasks = np.asarray([row["task"] for row in metric.rows])
    table = {}
    for task in sorted(set(tasks)):
        rows = (tasks == task) & np.isfinite(all_null)
        total = int(rows.sum())
        if total < 15:
            continue
        task_ref = np.quantile(all_null[rows], q)
        w_task = total / (total + shrink)
        task_span = w_task * (task_ref[-1] - task_ref[0]) + (1 - w_task) * span
        task_mid = w_task * task_ref[1] + (1 - w_task) * center[1]
        result = []
        for first, stop in zip(PHASE_EDGES, (*PHASE_EDGES[1:], metric.width), strict=True):
            pool = np.where(masks[rows,first:stop], score[rows,first:stop], -np.inf).max(1) if stop > first else np.array([])
            pool = pool[np.isfinite(pool)]
            if len(pool) >= 12 and phase_strength:
                w = phase_strength * len(pool) / (len(pool) + shrink)
                ref = np.quantile(pool, q)
                middle = w * ref[1] + (1 - w) * task_mid
                current_span = w * (ref[-1] - ref[0]) + (1 - w) * task_span
            else:
                middle, current_span = task_mid, task_span
            scale = float(np.clip(span / max(.035, current_span), .62, 1.65))
            result.append((scale, float(np.clip(center[1] - scale * middle, -.38, .38))))
        table[task] = result
    return table


def quality(r):
    v = r["rates"]
    coverage = .47 * v["near"] + .44 * v["early"] + .09 * v["near_success"]
    return coverage - .04 * v["weak_empty"] - 3.0 * max(v["off"] - .080, 0) - 1.05 * max(.90 - v["active"], 0)


def simple(metric, raw, fixed, budget):
    already = (fixed & metric.clean).any(axis=1)
    cut = calibration_cutoff(metric.negative_max(raw), already, budget)
    return summary(counts(metric, (raw > cut) | fixed))


def shortlist(metric, bank, baseline, active, cap=32):
    solo = []
    for tag, formula in bank:
        if formula == "active":
            continue
        score = bank[tag, formula]
        objective = (quality(simple(metric, score, active, .065)) + quality(simple(metric, score, active, .08))) / 2
        solo.append((objective, (tag, formula)))
    representatives = {}
    for value, member in sorted(solo, reverse=True):
        representatives.setdefault(member[0], (value, member))
    best = list(representatives.values())
    root = [tuple(r) for r in baseline]
    candidates = [root]
    for _, item in best[:16]:
        candidates.append([(*item, 1.)])
        for fraction in (.25, .5):
            candidates.append([(t, f, w * (1 - fraction)) for t, f, w in root] + [(*item, fraction)])
    for left, right in combinations(best[:13], 2):
        for fraction in (.30, .50, .70):
            candidates.append([(*left[1], 1 - fraction), (*right[1], fraction)])
    families = {}
    for _, item in best:
        if item[0].startswith("v6-"):
            families.setdefault(item[0].split("-", 2)[1], item)
    for item in families.values():
        for _, first in best[:5]:
            if first[0] != item[0]:
                for fraction in (.14, .28, .44):
                    candidates.append([(*first, 1 - fraction), (*item, fraction)])
    variants = []
    for recipe in candidates:
        raw = combine(bank, recipe)
        for rise in (0., .17, .32):
            score = forecast_value(raw, previous(raw), rise)
            entry = simple(metric, score, active, .08)
            variants.append((quality(entry), recipe, rise))
    variants = sorted(variants, key=lambda item: item[0], reverse=True)
    # Preserve alternative families for the full cross-fold test.
    few = variants[:cap]
    added = {(tuple(v[1]), v[2]) for v in few}
    for tag, _ in families.values():
        candidate = next((v for v in variants if any(r[0] == tag for r in v[1])), None)
        if candidate and (tuple(candidate[1]), candidate[2]) not in added:
            few.append(candidate)
    few.append((0., root, 0.))
    return few, [item for _, item in best]


def partitions(metric):
    groups = np.asarray([r["fold"] for r in metric.rows])
    ids = [np.flatnonzero(groups == k) for k in range(3)]
    sub = [Windows([metric.rows[i] for i in rows], metric.width) for rows in ids]
    return groups, ids, sub


def ready(metric, parts, raw, policies, shifts):
    folds, ids, _ = parts
    out = []
    for k in range(len(ids)):
        fit = folds != k
        signal = raw if policies is None else policies[k]
        offset = local_shifts(metric, signal, fit.copy(), shifts)
        signal = shifted(metric, signal, offset)
        out.append((signal, metric.negative_max(signal)))
    return out


def assess_ready(metric, parts, buffers, active, budget):
    folds, ids, subwindows = parts
    total = np.zeros(10, dtype=int)
    forced = (active & metric.clean).any(1)
    for k, selected in enumerate(ids):
        fit = folds != k
        signal, maxima = buffers[k]
        threshold = calibration_cutoff(maxima[fit], forced[fit], budget)
        total += counts(subwindows[k], (signal[selected] > threshold) | active[selected])
    return summary(total)


def assess(metric, parts, raw, policies, active, shifts, budget):
    return assess_ready(metric, parts, ready(metric, parts, raw, policies, shifts), active, budget)


def search(metric, bank, state, base_threshold, baseline, fixed_incumbent=False):
    folds, ids, sub = parts = partitions(metric)
    if fixed_incumbent:
        variants = [(0., [tuple(row) for row in baseline], rise) for rise in (0., .17, .32)]
        solos = []
    else:
        variants, solos = shortlist(metric, bank, baseline, state > base_threshold)
    results = []
    strengths = ((0., 0.), (.035, 0.), (.07, 0.), (0., .04), (0., .09), (.045, .055))
    for _, recipe, rise in variants:
        s = combine(bank, recipe)
        forecast = forecast_value(s, previous(s), rise)
        panels = {mode: ready(metric, parts, forecast, None, mode) for mode in ("global", "task")}
        for confirm, sustain in strengths:
            signal = interval_value(state, previous(state, .70), s, confirm, sustain)
            for offset in (-.018, -.008, 0., .008, .017, .028):
                it = base_threshold + offset
                active = signal > it
                for mode in ("global", "task"):
                    for alpha in (.061, .072, .08):
                        trial = assess_ready(metric, parts, panels[mode], active, alpha)
                        option = {"recipe": recipe, "rise": rise, "confirm": confirm, "sustain": sustain,
                                  "interval_threshold": it, "calibration": mode, "budget": alpha,
                                  "development": trial, "objective": quality(trial), "specialists": {}}
                        results.append(option)
        best = max(results[-len(strengths) * 6 * 2 * 3:], key=lambda v: v["objective"])
        print("rank", recipe[0][0], round(best["objective"], 4), best["development"]["rates"], flush=True)
    constrained = [r for r in results if r["development"]["passes"]["off"] and r["development"]["passes"]["active"]]
    selected = max(constrained or results, key=lambda r: r["objective"])
    chosen = [selected]
    found = set()
    for row in sorted(constrained or results, key=lambda r: r["objective"], reverse=True):
        key = tuple(row["recipe"])
        if key not in found:
            found.add(key)
            chosen.append(row)
            if len(chosen) > 7:
                break
    if not fixed_incumbent:
        for row in chosen[1:]:
            candidate = tune_specialists(metric, parts, bank, state, row, solos)
            if candidate["objective"] > selected["objective"] and candidate["development"]["passes"]["off"] and candidate["development"]["passes"]["active"]:
                selected = candidate
        selected = tune_interval(metric, parts, bank, state, selected, chosen[1:])
    selected = tune_affine(metric, parts, bank, state, [selected, *chosen[1:5]])
    selected = tune_pooling(metric, parts, bank, state, [selected, *chosen[1:7]])
    top = sorted(results, key=lambda r: r["objective"], reverse=True)[:28]
    return selected, top


def specialist_table(metric, bank, core, active, fit, choices):
    result = {}
    names = np.asarray([r["task"] for r in metric.rows])
    for task in sorted(set(names)):
        ids = np.flatnonzero((names == task) & fit)
        w = Windows([metric.rows[i] for i in ids], metric.width)
        base = core[ids]
        fallback = active[ids]
        neg = w.negative_max(base)
        keep = np.isfinite(neg)
        if keep.sum() < 35:
            continue
        reference = np.quantile(neg[keep], [.65, .87, .96])
        original = [simple(w, base, fallback, budget)["rates"] for budget in (.057, .077, .095)]
        best = .006
        for member in choices:
            alternative = bank[member][ids]
            alternative_neg = w.negative_max(alternative)[keep]
            q = np.quantile(alternative_neg, [.65, .87, .96])
            scale = float(np.clip((reference[-1] - reference[0]) / max(q[-1] - q[0], .02), .5, 2.))
            offset = float(reference[1] - scale * q[1])
            alt = alternative * scale + offset
            for fraction in (.28, .55, .74):
                mix = (1 - fraction) * base + fraction * alt
                value = []
                for baseline, budget in zip(original, (.057, .077, .095), strict=True):
                    performance = simple(w, mix, fallback, budget)["rates"]
                    value.append(.46 * (performance["near"] - baseline["near"]) + .48 * (performance["early"] - baseline["early"])
                                 + .06 * (performance["near_success"] - baseline["near_success"]) - .04 * (performance["weak_empty"] - baseline["weak_empty"]))
                current = float(np.mean(value) - .018 * (fraction - .28))
                if current > best:
                    result[task] = {"member": member, "scale": scale, "offset": offset, "weight": fraction}
                    best = current
    return result


def tune_specialists(metric, parts, bank, state, policy, choices):
    folds, ids, sub = parts
    raw = combine(bank, policy["recipe"])
    active = interval_value(state, previous(state, .70), raw, policy["confirm"], policy["sustain"]) > policy["interval_threshold"]
    table = [specialist_table(metric, bank, raw, active, folds != k, choices) for k in range(3)]
    shifted_scores = []
    for specialists in table:
        value = combine_specialists(metric, bank, policy["recipe"], specialists)
        shifted_scores.append(forecast_value(value, previous(value), policy["rise"]))
    alternatives = []
    for alpha in (.065, .074, .08):
        score = assess(metric, parts, raw, shifted_scores, active, policy["calibration"], alpha)
        alternatives.append({**policy, "budget": alpha, "development": score, "objective": quality(score)})
    eligible = [r for r in alternatives if r["development"]["passes"]["off"] and r["development"]["passes"]["active"]]
    if not eligible:
        return policy
    selected = max(eligible, key=lambda r: r["objective"])
    if selected["objective"] >= policy["objective"] + .0025:
        selected["specialists"] = specialist_table(metric, bank, raw, active, np.ones(len(metric.rows), dtype=bool), choices)
        return selected
    return policy


def tune_interval(metric, parts, bank, state, current, alternatives):
    members = []
    for key, scores in bank.items():
        if key[1] != "active":
            continue
        negatives = metric.negative_max(scores)
        state_gain = 0.
        for alpha in (.03, .05, .075):
            cutoff = metric.quantile(negatives, alpha, correction=False)
            rates = summary(counts(metric, scores > cutoff))["rates"]
            state_gain += rates["active"] + .11 * rates["near"] - .12 * rates["weak_empty"]
        members.append((state_gain, key))
    members.sort(reverse=True)
    picked = [key for _, key in members[:7]]
    picked.extend(key for _, key in members if key[0].startswith("v6-state-") and key not in picked)
    winner = current
    for policy in [current, *alternatives[:3]]:
        if policy["specialists"]:
            continue
        raw = combine(bank, policy["recipe"])
        score = combine_specialists(metric, bank, policy["recipe"], policy["specialists"])
        forecast = forecast_value(score, previous(score), policy["rise"])
        prepared = ready(metric, parts, forecast, None, policy["calibration"])
        orig = interval_value(state, previous(state, .70), raw, policy["confirm"], policy["sustain"])
        for key in picked:
            null = metric.negative_max(bank[key])
            center = float(np.quantile(null[np.isfinite(null)], .76))
            for weight in (.035, .065, .095):
                extra = {"member": key, "center": center, "weight": weight}
                adjusted = supported_value(orig, extra, bank)
                for shift in (-.008, 0., .008, .016):
                    it = policy["interval_threshold"] + shift
                    active = adjusted > it
                    for alpha in (.068, .075, .08):
                        r = assess_ready(metric, parts, prepared, active, alpha)
                        value = quality(r)
                        if r["passes"]["off"] and r["passes"]["active"] and value >= winner["objective"] + .0018:
                            winner = {**policy, "interval_threshold": it, "interval_support": extra,
                                      "budget": alpha, "development": r, "objective": value}
    return winner


def tune_affine(metric, parts, bank, state, policies):
    folds, ids, sub = parts
    winner = policies[0]
    for candidate in policies:
        if candidate["specialists"]:
            continue
        raw = combine(bank, candidate["recipe"])
        score = combine_specialists(metric, bank, candidate["recipe"], candidate["specialists"])
        forecast = forecast_value(score, previous(score), candidate["rise"])
        origin = interval_value(state, previous(state, .70), raw, candidate["confirm"], candidate["sustain"])
        active = supported_value(origin, candidate.get("interval_support"), bank) > candidate["interval_threshold"]
        forced = (active & metric.clean).any(1)
        for shrink in (26., 60., 105.):
            for phase in (0., .55, .88):
                table = [fit_affine(metric, forecast, folds != k, forced, shrink, phase) for k in range(3)]
                values = [apply_affine(metric, forecast, t) for t in table]
                panel = ready(metric, parts, forecast, values, "global")
                for alpha in (.069, .075, .08):
                    result = assess_ready(metric, parts, panel, active, alpha)
                    q = quality(result)
                    if result["passes"]["off"] and result["passes"]["active"] and q > winner["objective"] + .0015:
                        full = np.ones(len(metric.rows), dtype=bool)
                        winner = {**candidate, "calibration": "global", "budget": alpha, "tail_affine": fit_affine(metric, forecast, full, forced, shrink, phase),
                                  "development": result, "objective": q}
    return winner


def tune_pooling(metric, parts, bank, state, policies):
    folds, _, _ = parts
    winner = policies[0]
    for row in policies:
        if row["specialists"] or len(row["recipe"]) < 2:
            continue
        for mode in ("odds", "spread-penalty", "spread-gain"):
            core = core_score(bank, row["recipe"], mode)
            onset = forecast_value(core, previous(core), row["rise"])
            iv = interval_value(state, previous(state, .70), core, row["confirm"], row["sustain"])
            iv = supported_value(iv, row.get("interval_support"), bank)
            for delta in (-.009, 0., .009):
                threshold = row["interval_threshold"] + delta
                active = iv > threshold
                for calibration in ("global", "task"):
                    ready_data = ready(metric, parts, onset, None, calibration)
                    for budget in (.065, .074, .08):
                        result = assess_ready(metric, parts, ready_data, active, budget)
                        q = quality(result)
                        if q > winner["objective"] + .0015 and result["passes"]["off"] and result["passes"]["active"]:
                            winner = {**row, "pooling": mode, "tail_affine": {}, "calibration": calibration, "budget": budget,
                                      "interval_threshold": threshold, "development": result, "objective": q}
    return winner


def count_cut(null, forced, target):
    usable = np.sort(null[np.isfinite(null) & ~forced])[::-1]
    remaining = max(0,target-int(forced.sum()))
    return float(usable[min(remaining,len(usable)-1)])


def task_budget(metric, core, bank, state, keep, candidates, alpha, shrink):
    task_names = np.asarray([r["task"] for r in metric.rows])
    known = metric.clean.any(1)
    forced = (state & metric.clean).any(1)
    budget = int((known & keep).sum()*alpha)
    baseline_cut = count_cut(metric.negative_max(core)[keep],forced[keep],budget)
    all_options = {}
    for task in sorted(set(task_names)):
        aliases = np.flatnonzero((task_names==task)&keep)
        subset = Windows([metric.rows[i] for i in aliases], metric.width)
        fixed = state[aliases]
        force = forced[aliases]
        original = core[aliases]
        known_task = subset.clean.any(1)
        n = int(known_task.sum())
        if n < 25:
            return {},{}
        q_ref = np.quantile(subset.negative_max(original)[known_task], [.67,.88,.96])
        possible = {}

        def offer(value, options, preference):
            null = subset.negative_max(value)
            for count in range(int(force.sum()), min(n-1,int(.20*n)+1)):
                t = count_cut(null,force,count)
                outcome = counts(subset,(value>t)|fixed)
                reward = .44*outcome[1]+.48*outcome[2]+.10*outcome[3]+.11*outcome[9]-.052*outcome[7]
                reward -= .29*abs(outcome[5]-alpha*n)+preference
                if outcome[5] not in possible or reward > possible[outcome[5]][0]:
                    possible[outcome[5]] = (float(reward), float(t), options)

        offer(original, None, 0.)
        for member in candidates:
            alternate = bank[member][aliases]
            q = np.quantile(subset.negative_max(alternate)[known_task], [.67,.88,.96])
            scale = float(np.clip((q_ref[-1]-q_ref[0])/max(.028,q[-1]-q[0]),.54,1.9))
            offset = float(q_ref[1]-scale*q[1])
            for fraction in (.30,.57):
                value = (1-fraction)*original+fraction*(alternate*scale+offset)
                offer(value,{"member":member,"weight":fraction,"scale":scale,"offset":offset}, .60*fraction)
        all_options[task] = (n,possible)
    dp = {0:(0.,{})}
    for task, (n, options) in all_options.items():
        next_ = {}
        for spent,(score,selection) in dp.items():
            for cost,(value,cut,specialist) in options.items():
                limit = spent+cost
                if limit <= budget and (limit not in next_ or score+value>next_[limit][0]):
                    next_[limit] = (score+value,{**selection,task:(n,cut,specialist)})
        dp = next_
    if not dp:
        return {},{}
    final = max(dp.values(),key=lambda a:a[0])[1]
    selectors = {t:item[2] for t,item in final.items() if item[2] is not None}
    offsets = {t:{"task":float(np.clip((cut-baseline_cut)*n/(n+shrink),-.29,.29))} for t,(n,cut,_) in final.items()}
    return selectors,offsets


def tune_budget(metric, parts, bank, state, initial, candidates):
    if initial["specialists"]:
        return initial
    folds, ids, subset = parts
    core = core_score(bank,initial["recipe"],initial.get("pooling","mean"))
    raw = interval_value(state,previous(state,.70),core,initial["confirm"],initial["sustain"])
    active = supported_value(raw,initial.get("interval_support"),bank)>initial["interval_threshold"]
    forced = (active&metric.clean).any(1)
    winner = initial
    c = candidates[:16] + [key for key in candidates[16:] if key[0].startswith("v6-")][:6]
    for alpha in (.071,.082,.096):
        for shrink in (28.,68.):
            result = np.zeros(10,dtype=int)
            for k in range(3):
                fit = folds!=k
                members,offsets = task_budget(metric,core,bank,active,fit,c,alpha,shrink)
                values = combine_specialists(metric,bank,initial["recipe"],members,initial.get("pooling","mean"))
                values = shifted(metric,values,offsets)
                threshold = calibration_cutoff(metric.negative_max(values)[fit],forced[fit],.08)
                result += counts(subset[k],(values[~fit]>threshold)|active[~fit])
            r = summary(result)
            if r["passes"]["off"] and r["passes"]["active"] and quality(r)>winner["objective"]+.002:
                keep = np.ones(len(metric.rows),bool)
                members,offsets = task_budget(metric,core,bank,active,keep,c,alpha,shrink)
                winner = {**initial,"rise":0.,"tail_affine":{},"calibration":"global","budget":.08,
                          "allocated_offsets":offsets,"specialists":members,"development":r,"objective":quality(r)}
    return winner


def freeze(args):
    sources, baseline = members(args.runs, args.v4)
    if args.fixed_incumbent:
        sources = {tag:sources[tag] for tag,_,_ in baseline}
    _, metric, prediction = read_segment("oof", sources)
    bank = project(metric, prediction)
    iv, iv_cut = old_interval(args.v3, "oof", metric)
    selected, leaderboard = search(metric, bank, iv, iv_cut, baseline, args.fixed_incumbent)
    if not args.fixed_incumbent:
        _, solos = shortlist(metric, bank, baseline, iv>iv_cut)
        selected = tune_budget(metric, partitions(metric), bank, iv, selected, solos)
    print("Development selection", selected, flush=True)
    recipe = selected["recipe"]
    specialists = selected["specialists"]
    pooling = selected.get("pooling", "mean")
    support = selected.get("interval_support")
    refs = [*recipe] + [[*s["member"], 1.] for s in specialists.values()]
    if support is not None:
        refs.append([*support["member"], 1.])
    needed = {tag: sources[tag] for tag, _, _ in refs}
    decision = combine_specialists(metric, bank, recipe, specialists, pooling)
    forecast = forecast_value(decision, previous(decision), selected["rise"])
    forecast = apply_affine(metric, forecast, selected.get("tail_affine", {}))
    offsets = selected.get("allocated_offsets") or local_shifts(metric, forecast, np.ones(len(metric.rows), dtype=bool), selected["calibration"])
    _, calibrated, predictions = read_segment("cal", needed)
    cal = project(calibrated, predictions, refs)
    raw_score = core_score(cal, recipe, pooling)
    decision = combine_specialists(calibrated, cal, recipe, specialists, pooling)
    forecast = forecast_value(decision, previous(decision), selected["rise"])
    forecast = shifted(calibrated, apply_affine(calibrated, forecast, selected.get("tail_affine", {})), offsets)
    iv, base = old_interval(args.v3, "cal", calibrated)
    state = interval_value(iv, previous(iv, .70), raw_score, selected["confirm"], selected["sustain"])
    state = supported_value(state, support, cal)
    active = state > selected["interval_threshold"]
    threshold = calibration_cutoff(calibrated.negative_max(forecast), (active & calibrated.clean).any(1), selected["budget"])
    calibration = summary(counts(calibrated, (forecast > threshold) | active))
    args.out.mkdir(parents=True, exist_ok=False)
    digests = {}
    for tag, root in needed.items():
        file = root / f"{tag}.pt"
        shutil.copyfile(file, args.out / file.name)
        digests[tag] = sha256(file.read_bytes()).hexdigest()
    chosen = {**selected, "schema": "rd-probe-v6-trigger", "calibration_metrics": calibration, "forecast_threshold": threshold,
              "offsets": offsets, "model_hashes": digests, "goal": GOAL, "score_tie_margin": 1e-6,
              "selection_records": leaderboard}
    write_json(args.out / "frozen-probe.json", chosen)
    print("Calibration", calibration, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--fixed-incumbent", action="store_true")
    for name in ("v3", "v4", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    freeze(parser.parse_args())
