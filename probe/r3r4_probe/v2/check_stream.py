"""Verify q50 score parity and compare the archived v1 controller on shared layouts."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from prepare import DELIVERY, PRIOR_LAYOUTS, layout_key, write_json
from adaptive import Cadence, OnlineProbe
from online import CadenceV2, OnlineV2
from policy import Replay, read_scores


def main(args):
    torch.set_num_threads(1)
    manifest = json.loads((args.cache / "manifest.json").read_text())
    release = json.loads((args.run / "release.json").read_text())
    baseline_dir = PRIOR_LAYOUTS.parent
    before = json.loads((baseline_dir / "results.json").read_text())["models"]["SAFE-LSTM"]["event_operating_points"]
    prior = json.loads(PRIOR_LAYOUTS.read_text())
    allowed = {tuple(k) for name in ("test", "closed_loop") for k in prior[name]}
    name = release["recipe_key"]
    expected = {r["id"]: r for r in read_scores(args.run / "extension" / f"val-blend-{name}.jsonl.gz")}
    error = 0.
    time_ms = []
    baseline = defaultdict(list)
    current = defaultdict(list)
    expected_decisions = {rule: {r["id"]: (r["first_step"], r["first_length"])
                                 for r in value["validation_q50_replay"]["all"]["per_episode"]}
                          for rule, value in release["policies"].items()}
    for row in manifest["episodes"]:
        if row["fold"] >= 0:
            continue
        task, selector, layout = layout_key(row)
        folder = args.raw / f"round-{row['round']:02d}" / task / f"selector{selector}" / f"layout{layout}"
        probe = OnlineV2(args.run, task)
        now = {rule: CadenceV2(value) for rule, value in release["policies"].items()}
        comparable = layout_key(row) in allowed
        if comparable:
            old = OnlineProbe(baseline_dir / "SAFE-LSTM.pt", task)
            old_rules = {budget: Cadence(before[f"a25@{budget}"]["calibration"]["value"],
                                         before[f"a50@{budget}"]["calibration"]["value"]) for budget in (10, 20)}
        lengths = defaultdict(list)
        past_lengths = defaultdict(list)
        for i, q in enumerate(row["clocks"]):
            path = folder / f"probe/hidden/query-{i:06d}/arrays.npz"
            readings = probe.score(path, q)
            if i > 0:
                time_ms.append((readings["score_ready_monotonic_ns"] - readings["score_start_monotonic_ns"]) / 1e6)
            for head, p in readings["risk"].items():
                error = max(error, abs(p - expected[row["id"]]["scores"][head][i]))
            for rule, cadence in now.items():
                lengths[rule].append(cadence.choose(readings["risk"])[0])
            if comparable:
                earlier = old.score(path, q)["risk"]
                for budget, cadence in old_rules.items():
                    past_lengths[budget].append(cadence.choose(earlier)[0])
        for rule, choices in lengths.items():
            decision = next(((q, length) for q, length in zip(row["clocks"], choices, strict=True) if length < 50), (None, None))
            if decision != expected_decisions[rule][row["id"]]:
                raise ValueError(f"Live prefix selection differs for {row['id']}, {rule}")
            if comparable:
                current[rule].append((row["id"], choices))
        if comparable:
            for rule, choices in past_lengths.items():
                baseline[str(rule)].append((row["id"], choices))
    if error > 3e-5:
        raise ValueError(f"Online scores depart from saved batch scores: {error}")
    score_rows = {r["id"]: r for r in manifest["episodes"]}
    compared = {}
    detail = {}
    def compare_choices(choices):
        rows, prefixes = [], []
        for id, values in choices:
            r = score_rows[id].copy()
            r["scores"] = expected[id]["scores"]
            rows.append(r)
            prefixes.append(values)
        reports = {}
        for name, selected in (("all", list(range(len(rows)))),
                               ("confirmed", [i for i, r in enumerate(rows) if r["status"] == "labeled"])):
            replay = Replay([rows[i] for i in selected])
            padded = np.full(replay.valid.shape, 50)
            for j, index in enumerate(selected):
                padded[j, :len(prefixes[index])] = prefixes[index]
            result = replay.apply(padded, detail=True)
            reports[name] = result
        return reports
    for name, choices in baseline.items():
        compared[f"v1_{name}"] = compare_choices(choices)
    for name, choices in current.items():
        compared[f"v2_{name}"] = compare_choices(choices)
    for method, groups in compared.items():
        for group, result in groups.items():
            detail[method, group] = result.pop("per_episode")
    intervals = {}
    for newer, earlier in (("v2_strict", "v1_10"), ("v2_flexible", "v1_20"), ("v2_flexible", "v1_10")):
        for group in ("all", "confirmed"):
            counts = defaultdict(lambda: np.zeros(2, dtype=int))
            for a, b in zip(detail[newer, group], detail[earlier, group], strict=True):
                if a["id"] != b["id"]:
                    raise ValueError("Controller comparison misaligned episode IDs")
                row = score_rows[a["id"]]
                counts[layout_key(row)] += [int(a["first_cut_early_enough"]) - int(b["first_cut_early_enough"]),
                                           len(row["events"])]
            matrix = np.stack(list(counts.values()))
            rng = np.random.default_rng(20261202)
            draws = matrix[rng.integers(len(matrix), size=(2500, len(matrix)))].sum(axis=1)
            valid = draws[:, 1] > 0
            intervals[f"{newer} minus {earlier}/{group}"] = np.quantile(draws[valid, 0] / draws[valid, 1], [.025, .975]).tolist()
    output = {"heldout_episodes": len(expected), "queries": sum(len(r["clocks"]) for r in expected.values()),
              "max_abs_score_delta": error, "cpu_scoring_ms_with_sidecar": dict(zip(("p50", "p95"), map(float, np.quantile(time_ms, [.5, .95])), strict=True)),
              "paired_layout_bootstrap_ci95_early_cut_fraction_delta": intervals,
              "pairs_on_layouts_never_used_by_v1_for_training_or_tuning": compared}
    write_json(args.run / "stream-check.json", output)
    print(json.dumps({key: val for key, val in output.items() if key != "pairs_on_layouts_never_used_by_v1_for_training_or_tuning"}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=DELIVERY / "raw")
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    main(parser.parse_args())
