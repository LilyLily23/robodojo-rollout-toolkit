"""Build fixed-seed paired q50/q25/adaptive pilot and validation manifests."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from prepare import DELIVERY, layout_key, order, write_json

MODES = ("q50", "q25", "flexible", "strict")


def plans(release, raw, dev_per_task, val_per_task):
    models = json.loads((release / "release.json").read_text())
    plans = {}
    for name, count in (("fit", dev_per_task), ("validation", val_per_task)):
        tasks = defaultdict(lambda: defaultdict(list))
        for task, selector, layout in models["assignment"][name]:
            tasks[task][selector].append((task, selector, layout))
        picked = []
        cells = []
        for task, grouped in sorted(tasks.items()):
            ranked = [order(grouped[selector], "paired-plan") for selector in sorted(grouped)]
            chosen = [x for triple in zip(*ranked) for x in triple][:count]
            if len(chosen) != count:
                raise ValueError(f"Insufficient balanced layouts for {task}")
            picked.extend(chosen)
        for task, selector, layout in picked:
            rounds = (3,) if name == "fit" else (3, 4)
            for round_id in rounds:
                root = raw / f"round-{round_id:02d}" / task / f"selector{selector}" / f"layout{layout}"
                meta = json.loads((root / "episode.json").read_text())["raw_rollout"]
                cells.append({"task": task, "selector": selector, "layout": layout,
                              "round": f"round-{round_id:02d}", "policy_seed": meta["policy_seed"],
                              "sim_version": meta["sim_version"], "split": name, "modes": MODES})
        plans[name] = cells
    a = {layout_key(x) for x in plans["fit"]}
    b = {layout_key(x) for x in plans["validation"]}
    if a & b:
        raise ValueError("Pilot and validation layouts overlap")
    return plans


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--raw", type=Path, default=DELIVERY / "raw")
    parser.add_argument("--dev-per-task", type=int, default=3)
    parser.add_argument("--val-per-task", type=int, default=6)
    args = parser.parse_args()
    result = plans(args.release, args.raw, args.dev_per_task, args.val_per_task)
    write_json(args.release / "paired-plan.json", result)
    print({name: len(items) for name, items in result.items()})
