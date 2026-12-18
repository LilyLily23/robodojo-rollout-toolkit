"""Re-fit and compare probe families on disjoint layouts within the new training group."""

from collections import Counter
from dataclasses import asdict, dataclass
from hashlib import sha256
import math
import random
import sys
from time import perf_counter

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from captures import BENCHMARK, require
from readout import InsufficientData, fit_binary, fit_dispatch, fit_success_pca, training_features
from replay_probe import replay_all

sys.path.insert(0, str(BENCHMARK))
sys.path.insert(0, str(BENCHMARK / "race2"))
from compare import paired_interval
from metrics import BUDGET, calibrate, score_case, summarize, validate

SEED = 17002
DRAWS = 4000
BASE = "next-chunk-direct"


@dataclass(frozen=True)
class FitSpec:
    channel: str
    features: str
    supervision: str
    contrast: bool = False
    hard_negatives: bool = False
    negative_peak: bool = False
    visual_only: bool = False


WARNING = {
    "next": FitSpec("warn", "hidden", "chunk"),
    "window": FitSpec("warn", "hidden", "window"),
    "action": FitSpec("warn", "action", "window"),
    "transition": FitSpec("warn", "transition", "window"),
    "fused": FitSpec("warn", "fused", "window"),
    "fused-hard": FitSpec("warn", "fused", "window", hard_negatives=True),
    "overlap-peak": FitSpec("warn", "hidden", "overlap", negative_peak=True),
    "next-peak": FitSpec("warn", "hidden", "chunk", negative_peak=True),
}
CONFIRM = {
    "hidden": FitSpec("confirm", "hidden", "post-loss"),
    "action": FitSpec("confirm", "action", "post-loss"),
    "transition": FitSpec("confirm", "transition", "post-loss"),
    "paired": FitSpec("confirm", "transition", "post-loss", contrast=True),
    "fused": FitSpec("confirm", "fused", "post-loss"),
    "pca": FitSpec("confirm", "hidden", "pca"),
    "visual-pair": FitSpec("confirm", "transition", "post-loss", contrast=True, visual_only=True),
    "visual-peak": FitSpec("confirm", "transition", "post-loss", contrast=True, negative_peak=True, visual_only=True),
}
TERMINAL = {mode: FitSpec("terminal", mode, "recorded-end-tail") for mode in ("hidden", "action", "fused")}
ROUTES = {
    BASE: ("next", "hidden", "direct"),
    "next-chunk-fixed": ("next", "hidden", "fixed"),
    "next-chunk-slot": ("next", "hidden", "slot"),
    "visible-window-direct": ("window", "hidden", "direct"),
    "action-only-direct": ("action", "action", "direct"),
    "hidden-transition-direct": ("transition", "transition", "direct"),
    "hidden-pair-direct": ("transition", "paired", "direct"),
    "pca-confirm-direct": ("window", "pca", "direct"),
    "fusion-direct": ("fused", "fused", "direct"),
    "fusion-fixed": ("fused", "fused", "fixed"),
    "fusion-slot": ("fused", "fused", "slot"),
    "fusion-hard-direct": ("fused-hard", "fused", "direct"),
    "mixed-window-direct": ("window", "visual-pair", "direct"),
    "mixed-action-direct": ("action", "visual-pair", "direct"),
    "mixed-peak-direct": ("next-peak", "visual-peak", "direct"),
    "mixed-overlap-direct": ("overlap-peak", "visual-peak", "direct"),
    "mixed-overlap-fixed": ("overlap-peak", "visual-peak", "fixed"),
    "mixed-overlap-slot": ("overlap-peak", "visual-peak", "slot"),
}


def choose_folds(reviewed, refs):
    kinds = [refs[ep.id]["target"] if ep.hidden is not None else "no-hidden" for ep in reviewed]
    groups = [ep.selector * 100 + ep.layout for ep in reviewed]
    for seed in range(SEED, SEED + 32):
        splitter = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed)
        tests = [[reviewed[i] for i in test] for _, test in splitter.split(reviewed, kinds, groups)]
        if all(sum(ep.hidden is not None and refs[ep.id]["threat_window"] is not None for ep in test) >= 1
               and sum(ep.hidden is not None and refs[ep.id]["target"] == "negative" for ep in test) >= 2 for test in tests):
            break
    else:
        raise ValueError("Insufficient grouped supervision for four disjoint development folds")
    plans = []
    for i, test in enumerate(tests):
        test_keys = {ep.layout_key for ep in test}
        available = [ep for ep in reviewed if ep.hidden is not None and ep.layout_key not in test_keys]
        candidates = sorted({ep.layout_key for ep in available if refs[ep.id]["target"] == "negative"},
                            key=lambda key: sha256(f"race2/{seed}/{i}/{key}".encode()).digest())
        size = min(9, math.ceil(.60 * len(candidates)))
        cal_keys = set(candidates[:size])
        passes = {ep.layout_key for ep in available if refs[ep.id]["terminal_failure"] is False}
        if not passes & cal_keys and passes:
            cal_keys.add(min(passes))
        cal = [ep for ep in reviewed if ep.layout_key in cal_keys]
        require(cal and not (cal_keys & test_keys), "Inner calibration and outer test groups overlap")
        plans.append({"test": test, "cal": cal, "test_keys": test_keys, "cal_keys": cal_keys, "seed": seed})
    return plans


def fit(spec, train, targets, features):
    if spec.supervision == "pca":
        return fit_success_pca(train, targets)
    subset = [ep for ep in train if targets[ep.id].source == "visual"] if spec.visual_only else train
    return fit_binary(subset, targets, features[spec.features], spec.channel, supervision=spec.supervision,
                      features=spec.features, contrast=spec.contrast, hard_negatives=spec.hard_negatives,
                      negative_peak=spec.negative_peak)


def fit_group(specs, train, targets, features):
    output, skips = {}, {}
    for name, spec in specs.items():
        try:
            output[name] = fit(spec, train, targets, features)
        except InsufficientData as error:
            skips[name] = str(error)
    return output, skips


def config_summary(models):
    return {name: {key: value for key, value in model.items() if key not in ("center", "scale", "basis", "coef", "intercept")}
            for name, model in models.items()}


def count(episodes, targets):
    covered = [ep for ep in episodes if ep.hidden is not None]
    return {"episodes": len(episodes), "same_rpc_episodes": len(covered), "layouts": len({ep.layout_key for ep in episodes}),
            "same_rpc_layouts": len({ep.layout_key for ep in covered}), "queries": sum(len(ep.query) for ep in covered),
            "sources": dict(Counter(targets[ep.id].source for ep in episodes)),
            "targets": dict(Counter(targets[ep.id].kind for ep in episodes)),
            "same_rpc_targets": dict(Counter(targets[ep.id].kind for ep in covered))}


def coverage(episodes, refs):
    assessed = [ep for ep in episodes if ep.hidden is not None]
    loss = [ep for ep in episodes if refs[ep.id]["loss_window"] is not None]
    threat = [ep for ep in episodes if refs[ep.id]["threat_window"] is not None]
    gaps = [int(ep.steps - ep.query[-1]) for ep in assessed]
    return {"last_query_before_end": sum(gap > 0 for gap in gaps),
            "last_query_at_end": sum(gap == 0 for gap in gaps), "same_rpc_episodes": len(assessed),
            "query_to_end_steps_min_median_max": [min(gaps), float(np.median(gaps)), max(gaps)] if gaps else None,
            "threat_queries_in_window": {"numerator": sum(any(refs[ep.id]["threat_window"][0] <= q <
                refs[ep.id]["threat_window"][1] for q in ep.query) for ep in threat), "denominator": len(threat)},
            "loss_queries_at_or_after_upper_bound": {"numerator": sum(any(q >= refs[ep.id]["loss_window"][0]
                for q in ep.query) for ep in loss), "denominator": len(loss)},
            "loss_after_last_query": sum(bool(ep.hidden is not None and ep.query[-1] < refs[ep.id]["loss_window"][0]) for ep in loss),
            "loss_without_same_rpc_signal": sum(ep.hidden is None for ep in loss)}


def grouped_report(refs, cases):
    result = summarize(refs, cases)
    result["by_selector"] = {str(selector): summarize({key: row for key, row in refs.items() if row["selector"] == selector}, cases)
                             for selector in sorted({ref["selector"] for ref in refs.values()})}
    return result


def compare(refs, cases, baseline):
    results = {}
    for metric, select, event in (
        ("threat_recall", lambda r: r["threat_window"] is not None, lambda c: c["threat"]["outcome"] == "confirmed"),
        ("loss_recall", lambda r: r["loss_window"] is not None, lambda c: c["loss"]["outcome"] == "confirmed"),
        ("joint_false_alarm", lambda r: r["target"] == "negative", lambda c: c["any_alarm"]),
    ):
        pool = [ref for ref in refs.values() if select(ref)]
        left = {ref["id"]: {"outcome": event(cases[ref["id"]])} for ref in pool}
        right = {ref["id"]: {"outcome": event(baseline[ref["id"]])} for ref in pool}
        results[metric] = paired_interval(pool, left, right, True, DRAWS, random.Random(SEED))
    return results


def ranking(row, mode):
    if mode == "terminal":
        a, fp = row["terminal"]["recall"], row["terminal"]["false_alarm"]
        return fp["numerator"] <= math.floor(BUDGET * fp["denominator"]), (a["numerator"], fp["numerator"])
    threat, loss = (row[c]["recall"]["numerator"] for c in ("threat", "loss"))
    false = row["joint_false_alarm"]
    return false["numerator"] <= math.floor(BUDGET * false["denominator"]), (
        threat, loss, false["numerator"], row["loss"]["outcomes"].get("premature", 0))


def choose(results, mode="channels"):
    candidates = [(k, *ranking(value["same_rpc"], mode)) for k, value in results.items()]
    feasible = any(ok for _, ok, _ in candidates)

    def preference(item):
        name, _, result = item
        if mode == "terminal":
            hits, false = result
            return (-hits, false, name) if feasible else (false, -hits, name)
        threat, loss, false, premature = result
        utility = (-min(threat, loss), -(threat + loss), -threat)
        simplicity = (int(name in ROUTES and ROUTES[name][2] != "direct"), premature, name)
        return (*utility, false, *simplicity) if feasible else (false, *utility, *simplicity)

    return min((item for item in candidates if item[1] or not feasible), key=preference)[0], feasible


def run_development(episodes, reviewed, targets, refs):
    features = {mode: {ep.id: training_features(ep, mode) for ep in episodes if ep.hidden is not None}
                for mode in ("hidden", "action", "transition", "fused")}
    supported = {ep.id: refs[ep.id] for ep in reviewed if ep.hidden is not None}
    rows_by_route, cases_by_route, terminal_cases, folds = {}, {}, {}, []
    for i, plan in enumerate(choose_folds(reviewed, refs)):
        started = perf_counter()
        excluded = plan["test_keys"] | plan["cal_keys"]
        train = [ep for ep in episodes if ep.layout_key not in excluded]
        tests, cal = plan["test"], plan["cal"]
        warnings, missing_warn = fit_group(WARNING, train, targets, features)
        confirmations, missing_confirm = fit_group(CONFIRM, train, targets, features)
        endings, missing_terminal = fit_group(TERMINAL, train, targets, features)
        schedules = {"direct": None} | fit_dispatch(train, targets)
        cal_refs = {ep.id: refs[ep.id] for ep in cal}
        test_refs = {ep.id: refs[ep.id] for ep in tests}
        fold_rows = {"fold": i, "seed": plan["seed"], "test_ids": sorted(test_refs), "calibration_ids": sorted(cal_refs),
                     "test_layouts": sorted(plan["test_keys"]), "calibration_layouts": sorted(plan["cal_keys"]),
                     "train_layouts": sorted({ep.layout_key for ep in train}), "fit": count(train, targets),
                     "test": count(tests, targets), "calibration": count(cal, targets), "warnings": config_summary(warnings),
                     "confirmations": config_summary(confirmations), "terminal": config_summary(endings), "schedules": schedules,
                     "unavailable": {"warning": missing_warn, "confirmation": missing_confirm, "terminal": missing_terminal},
                     "thresholds": {}, "terminal_thresholds": {}}
        for name, (warning, confirm, schedule) in ROUTES.items():
            if warning not in warnings or confirm not in confirmations or schedule not in schedules:
                continue
            predictions = replay_all(tests + cal, warnings[warning], confirmations[confirm], None, schedules[schedule])
            validate(test_refs | cal_refs, predictions)
            thresholds = calibrate(cal_refs, predictions)
            fold_rows["thresholds"][name] = thresholds
            cases_by_route.setdefault(name, {}).update({ep.id: score_case(refs[ep.id], predictions[ep.id], thresholds) for ep in tests})
            rows_by_route.setdefault(name, {}).update({ep.id: predictions[ep.id] for ep in tests})
        for name, model in endings.items():
            # End thresholds are independent of the two fixed support-loss control heads.
            predictions = replay_all(tests + cal, warnings["next"], confirmations["hidden"], model, None)
            thresholds = calibrate(cal_refs, predictions, terminal=True)
            fold_rows["terminal_thresholds"][name] = thresholds["terminal"]
            terminal_cases.setdefault(name, {}).update({ep.id: score_case(refs[ep.id], predictions[ep.id], thresholds) for ep in tests})
        folds.append(fold_rows)
        print(f"fold {i}: {len(test_refs)} test, {len(cal_refs)} calibration, {perf_counter()-started:.1f}s", flush=True)
    require(set(cases_by_route[BASE]) == refs.keys(), "Baseline did not score the complete development inventory")
    complete = {name: cases for name, cases in cases_by_route.items() if cases.keys() == refs.keys()}
    endings = {name: cases for name, cases in terminal_cases.items() if cases.keys() == refs.keys()}
    metrics = {name: {"all": grouped_report(refs, cases), "same_rpc": grouped_report(supported, cases),
                      "paired_vs_baseline_same_rpc": compare(supported, cases, complete[BASE])}
               for name, cases in complete.items()}
    terminal = {name: {"all": summarize(refs, cases), "same_rpc": summarize(supported, cases)} for name, cases in endings.items()}
    selection, within_budget = choose(metrics)
    selected_end, terminal_within_budget = choose(terminal, "terminal") if terminal else (None, False)
    final_names = tuple(dict.fromkeys([selection, BASE]))
    final_dispatch = {"direct": None} | fit_dispatch(episodes, targets)
    chosen_end = fit(TERMINAL[selected_end], episodes, targets, features) if selected_end else None
    fitted = {}
    for route in final_names:
        w, l, d = ROUTES[route]
        fitted[route] = {"threat": fit(WARNING[w], episodes, targets, features),
                         "loss": fit(CONFIRM[l], episodes, targets, features), "terminal": chosen_end,
                         "dispatch": final_dispatch[d]}
    for name, result in metrics.items():
        s = result["same_rpc"]
        print(name, "threat", s["threat"]["recall"], "loss", s["loss"]["recall"], "joint FAR", s["joint_false_alarm"], flush=True)
    return ({"selected": selection, "heldout_joint_budget_met": within_budget, "selected_terminal": selected_end,
             "terminal_budget_met": terminal_within_budget, "folds": folds, "metrics": metrics, "terminal_metrics": terminal,
             "query_coverage": {"all": coverage(reviewed, refs), "same_rpc": coverage([e for e in reviewed if e.hidden is not None], refs)},
             "cases": complete, "terminal_cases": endings, "selection_bootstrap_draws": DRAWS,
             "route_definitions": ROUTES, "readout_specs": {"warn": {k: asdict(s) for k, s in WARNING.items()},
                  "confirm": {k: asdict(s) for k, s in CONFIRM.items()}}}, fitted, {name: rows_by_route[name] for name in complete})
