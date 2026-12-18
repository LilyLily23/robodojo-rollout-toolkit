"""Score the first alarm of every r3/r4 holdout episode on the frozen query logs."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
HITS = ("near", "before", "active", "combined")
FUSION_LOGS = {
    "V4＋AE": "v4_ae/release/validation-queries.jsonl.gz",
    "V5": "v5/release/validation-queries.jsonl.gz",
    "V6 同频": "v6/release/query/validation-queries.jsonl.gz",
    "V6 多种子同频": "v6/release/query-consensus/validation-queries.jsonl.gz",
    "V6 轮次 V4 阈值对照": "v6/release/v4-control/validation-queries.jsonl.gz",
    "V6 chunk 内定时": "v6/release/slot/slot-validation-queries.jsonl.gz",
    "V6 查询＋chunk 内定时": "v6/release/hybrid/hybrid-validation-queries.jsonl.gz",
}


def read_rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as source:
        rows = [json.loads(line) for line in source]
    result = {row["id"]: row for row in rows}
    if len(rows) != len(result):
        raise ValueError(f"Duplicate episode IDs in {path}")
    return result


def matches(when, events, a_key, b_key):
    """Use independent episode-level windows, all evaluated at one alarm time."""
    hits = dict.fromkeys(HITS, False)
    for event in events:
        a, b = event[a_key], event[b_key]
        before_end = b is None or when < b
        hits["near"] |= a - 50 <= when <= a + 10
        hits["before"] |= a - 50 <= when < a
        hits["active"] |= a <= when and before_end
        hits["combined"] |= a - 50 <= when and before_end
    return hits


def evaluate(reference, rows, flag_key, unit):
    if rows.keys() != reference.keys():
        raise ValueError(f"Mismatched holdout IDs: {reference.keys() ^ rows.keys()}")
    fields = ("a", "b") if unit == "control_step" else ("a_frame", "b_frame")
    n_positive = sum(bool(row["events"]) for row in reference.values())
    counts = Counter()
    for episode_id, sample in reference.items():
        row = rows[episode_id]
        if row.get("events", sample["events"]) != sample["events"]:
            raise ValueError(f"Mismatched A/B labels for {episode_id}")
        time_key = "clocks" if unit == "control_step" else "query_frames"
        legacy_key = "clock" if unit == "control_step" else "frames"
        time = row.get(time_key, row.get(legacy_key, sample[legacy_key]))
        alarm = row[flag_key]
        if len(time) != len(alarm) or any(b <= a for a, b in zip(time, time[1:])):
            raise ValueError(f"Invalid alarm timeline for {episode_id}")
        when = next((t for t, flag in zip(time, alarm, strict=True) if flag), None)
        if when is None:
            continue
        counts["ever_alarmed"] += 1
        events = sample["events"]
        hits = matches(when, events, *fields)
        counts.update(key for key in HITS if hits[key])
        if not hits["combined"]:
            counts["outside_with_a" if events else "outside_without_a"] += 1
    outside = counts["outside_with_a"] + counts["outside_without_a"]
    if counts["ever_alarmed"] != counts["combined"] + outside:
        raise ValueError("First alarms must partition into combined hits and outside alarms")
    return {
        **{key: {"count": counts[key], "total": n_positive} for key in HITS},
        "outside": {"count": outside, "total": len(reference)},
        "outside_with_a": counts["outside_with_a"],
        "outside_without_a": counts["outside_without_a"],
        "ever_alarmed": counts["ever_alarmed"],
        "never_alarmed": len(reference) - counts["ever_alarmed"],
    }


def v2_traces(root, reference):
    import numpy as np
    from v2.rules import decision_signals

    card = json.loads((root / "release.json").read_text())
    rows = read_rows(root / "extension" / f"val-blend-{card['recipe_key']}.jsonl.gz")
    if rows.keys() != reference.keys():
        raise ValueError("V2 holdout IDs differ")
    for mode in ("strict", "flexible"):
        rule = card["policies"][mode]
        flags = {}
        for episode_id, row in rows.items():
            if row["clocks"] != reference[episode_id]["clock"]:
                raise ValueError(f"V2 clock differs for {episode_id}")
            risk = {key: np.asarray(value, np.float32) for key, value in row["scores"].items()}
            score, _ = decision_signals(risk, rule["params"]["trigger"])
            flags[episode_id] = {"alarm": (score > rule["cutoff"]).tolist()}
        yield f"V2 {mode}", (flags, "alarm")


def run(root):
    base = read_rows(root / "v4/release/validation-onset-scores.jsonl.gz")
    if len(base) != 408:
        raise ValueError(f"Expected 408 held-out episodes, found {len(base)}")
    cut = json.loads((root / "v4_ae/release/paired.json").read_text())["v4_matched_calibration_threshold"]
    recalibrated = {key: {"alarm": [active or score > cut + 1e-6
                                   for active, score in zip(row["v3_alarm"], row["onset_score"], strict=True)]}
                    for key, row in base.items()}
    models = {
        "V4 原版联合": (base, "alarms"),
        "V4 起点头": (base, "onset_alarm"),
        "V3 段内头": (base, "v3_alarm"),
        "V4＋AE 同名义预算对照": (recalibrated, "alarm"),
        **{name: (read_rows(root / path), "alarm") for name, path in FUSION_LOGS.items()},
        **dict(v2_traces(root / "v2/release", base)),
    }
    return {
        "protocol": "first_alarm_episode_v1",
        "windows": {"near": "[a-50,a+10]", "before": "[a-50,a)", "active": "[a,b)", "combined": "[a-50,b)"},
        "episodes": len(base),
        "episodes_with_a": sum(bool(row["events"]) for row in base.values()),
        "episodes_without_a": sum(not row["events"] for row in base.values()),
        "annotations": sum(len(row["events"]) for row in base.values()),
        "missing_b": "through episode end",
        "scores": {unit: {name: evaluate(base, rows, flags, unit) for name, (rows, flags) in models.items()}
                   for unit in ("control_step", "video_frame")},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    print(json.dumps(run(args.root), ensure_ascii=False, indent=2))
