"""Tune chunk decision thresholds on internal out-of-fold q50 predictions only."""

import argparse
from collections import defaultdict
from dataclasses import asdict
import gzip
import itertools
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import beta

sys.path.append(str(Path(__file__).resolve().parents[1]))
from data import layout_key, write_json
from metrics import negative_mask
from rules import Rule, decision_signals, prefixes

POLICY_HEADS = ("a10", "a25", "a50", "active", "a11_25", "a26_50")
BUDGETS = (.05, .10, .15, .20)


def thresholds(rows, risk, budget):
    masks = [negative_mask(row, 50) for row in rows]
    negative = np.array([np.max(sequence[:len(mask)][mask]) for sequence, mask in zip(risk, masks, strict=True) if mask.any()])
    count = len(negative)
    if count == 0:
        raise ValueError("No observed negative windows in the calibration set")
    k = int(np.ceil((count + 1) * (1 - budget)))
    cutoff = float(np.partition(negative, k-1)[k-1]) if k <= count else 1.
    return cutoff, count, int((negative > cutoff).sum())


def read_scores(path):
    with gzip.open(path, "rt") as source:
        return [json.loads(line) for line in source]


class Replay:
    def __init__(self, rows):
        self.rows = rows
        n = len(rows)
        t = max(len(row["clocks"]) for row in rows)
        self.times = np.full((n, t), -1)
        self.valid = np.zeros((n, t), dtype=bool)
        self.neg = np.zeros((n, t), dtype=bool)
        self.active = np.zeros((n, t), dtype=bool)
        self.closest = np.full((n, t), -1, dtype=int)
        self.event_leads = defaultdict(list)
        self.risks = {name: np.zeros((n, t)) for name in POLICY_HEADS}
        for i, row in enumerate(rows):
            clock = np.asarray(row["clocks"])
            self.times[i, :len(clock)] = clock
            self.valid[i, :len(clock)] = True
            self.neg[i, :len(clock)] = negative_mask(row, 50)
            for name in POLICY_HEADS:
                self.risks[name][i, :len(clock)] = row["scores"][name]
            for event in row["events"]:
                lead = event["a"] - clock
                available = np.flatnonzero((lead > 0) & (lead <= 50))
                if len(available):
                    k = int(available[-1])
                    self.event_leads[i, k].append(int(lead[k]))
                    self.closest[i, k] = max(self.closest[i, k], int(lead[k]))
                self.active[i, :len(clock)] |= (lead <= 0) & (clock < (event["b"] if event["b"] is not None else row["steps"] + 1))
        self.event_count = sum(len(r["events"]) for r in rows)
        self.success = np.array([r["success"] for r in rows])

    def signal(self, trigger):
        return decision_signals(self.risks, trigger)

    def cuts(self, rule, cutoff):
        return np.where(self.valid, prefixes(rule, cutoff, self.risks), 50)

    def apply(self, lengths, detail=False):
        cut = (lengths < 50) & self.valid
        some = cut.any(axis=1)
        index = cut.argmax(axis=1)
        seq = np.arange(len(self.rows))
        first = (seq, index)
        useful = some & (lengths[first] < self.closest[first])
        false = cut & self.neg
        first_false = some & self.neg[first]
        first_active = some & self.active[first]
        events_hit = sum(lengths[i, k] < max(leads) and cut[i, k] for (i, k), leads in self.event_leads.items())
        out = {"episodes": len(seq), "events": self.event_count,
               "valid_queries": int(self.valid.sum()), "short_suggestions": int(cut.sum()),
               "first_cut": int(some.sum()), "first_cut_early_enough": int(useful.sum()),
               "first_cut_early_enough_on_success": int((useful & self.success).sum()),
               "first_cut_at_active_problem": int(first_active.sum()), "first_cut_off_event": int(first_false.sum()),
               "negative_eligible_episodes": int(self.neg.any(axis=1).sum()), "episodes_with_off_event_cut": int(false.any(axis=1).sum()),
               "q50_grid_early_enough_after_first_cut_included": int(events_hit),
               "prefix_histogram": {str(length): int((self.valid & (length == lengths)).sum())
                                    for length in np.unique(lengths)}}
        if detail:
            out["per_episode"] = [{"id": r["id"], "first_step": int(self.times[first][i]) if some[i] else None,
                                   "first_length": int(lengths[first][i]) if some[i] else None,
                                   "first_cut_early_enough": bool(useful[i]), "first_cut_off_event": bool(first_false[i])}
                                  for i, r in enumerate(self.rows)]
        return out


def candidates():
    for trigger, (short, medium), near_scale, budget in itertools.product(
            ("a50", "timing", "active_discount", "onset_contrast"),
            ((10, 20), (10, 25), (10, 35), (15, 25), (15, 35)),
            (.6, .85, 1.05), BUDGETS):
        yield Rule(trigger, short, medium, near_scale, budget)


def select_controller(path):
    examples = read_scores(path)
    folds = [Replay([r for r in examples if r["fold"] == fold]) for fold in (0, 1, 2)]
    calibration = {}
    for fold, replay in enumerate(folds):
        for kind in ("a50", "timing", "active_discount", "onset_contrast"):
            score, _ = replay.signal(kind)
            for budget in BUDGETS:
                calibration[fold, kind, budget] = thresholds(replay.rows, score, budget)[0]
    all_rules = []
    for rule in candidates():
        scores = []
        for fold, replay in enumerate(folds):
            cutoff = calibration[fold, rule.trigger, rule.budget]
            counts = replay.apply(replay.cuts(rule, cutoff))
            event = counts["first_cut_early_enough"] / max(counts["events"], 1)
            burden = counts["short_suggestions"] / counts["valid_queries"]
            false = counts["first_cut_off_event"] / max(counts["negative_eligible_episodes"], 1)
            early_hit = counts["q50_grid_early_enough_after_first_cut_included"] / max(counts["events"], 1)
            # Put most weight on the first divergence and penalize frequent early re-queries.
            scores.append({"objective": event + .15 * early_hit - .25 * burden - .35 * false, **counts})
        all_rules.append({"config": asdict(rule), "objective": float(np.mean([fold["objective"] for fold in scores])),
                          "folds": scores})
    ordered = sorted(all_rules, key=lambda item: item["objective"], reverse=True)
    # Report an operating policy at the original 10% target and a flexible-budget alternative.
    strict = next(item for item in ordered if item["config"]["budget"] == .1)
    flexible = ordered[0]
    return strict, flexible, ordered


def weak_group_bound(rows, scores, cutoff):
    # The confidence interval is a descriptive layout-level aggregate on weak event windows.
    outcomes = defaultdict(list)
    for row, score in zip(rows, scores, strict=True):
        mask = negative_mask(row, 50)
        if mask.any():
            outcomes[layout_key(row)].append(bool((score[:len(mask)][mask] > cutoff).any()))
    n = len(outcomes)
    hits = sum(any(value) for value in outcomes.values())
    upper = float(beta.ppf(.95, hits + 1, n - hits)) if 0 <= hits < n else 1.
    return {"eligible_layouts": n, "off_event_layouts": hits, "one_sided_95pct_upper": upper}


def main(args):
    selection = json.loads((args.run / "frozen_selection.json").read_text())
    name = selection["selected"]
    rule, flexible, leader = select_controller(args.run / f"oof-{name}.jsonl.gz")
    choice = {"probe": name, "fixed_10pct": rule, "best_internal_utility": flexible, "top10": leader[:10]}
    write_json(args.run / "frozen_controller.json", choice)
    calibrated_rows = read_scores(args.run / "selected-calibration.jsonl.gz")
    test_rows = read_scores(args.run / f"val-{name}.jsonl.gz")
    # Recover layout keys using source episode IDs; the split itself is unchanged.
    manifest = json.loads((args.cache / "manifest.json").read_text())
    identities = {r["id"]: r for r in manifest["episodes"]}
    for row in calibrated_rows + test_rows:
        actual = identities[row["id"]]
        row.update({k: actual[k] for k in ("selector", "layout", "prior_blind")})
    calib = Replay(calibrated_rows)
    groups = {"all": test_rows, "confirmed": [row for row in test_rows if row["status"] == "labeled"],
              "prior_blind": [row for row in test_rows if row["prior_blind"]]}
    reports = {}
    for key, candidate in (("fixed_10pct", rule), ("best_internal_utility", flexible)):
        config = Rule(**candidate["config"])
        score, _ = calib.signal(config.trigger)
        cutoff, count, false = thresholds(calibrated_rows, score, config.budget)
        report = {"rule": asdict(config), "cutoff": cutoff, "calibration_episodes": count,
                  "calibration_off_event": false, "weak_calibration_layouts": weak_group_bound(calibrated_rows, score, cutoff)}
        for group, rows in groups.items():
            replay = Replay(rows)
            report[group] = replay.apply(replay.cuts(config, cutoff), detail=group == "all")
        reports[key] = report
    write_json(args.run / "controller.json", {"schema": "rd-adaptive-prefix-v2", "probe": name,
                                              "mode": "offline-q50-first-cut", "reports": reports})
    print(json.dumps({key: {k: v for k, v in report.items() if k != "all"} for key, report in reports.items()}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    main(parser.parse_args())
