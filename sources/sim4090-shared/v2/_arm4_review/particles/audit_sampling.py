"""Count particle sampling gaps at ARM4 anchor and switch steps."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np


def match(source, step):
    i = np.searchsorted(source, step, side="right") - 1
    return int(source[max(0, i)]) if len(source) else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("delivery", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--use-original-paths", action="store_true")
    args = parser.parse_args()
    arm4 = args.delivery / "data/arm4"
    rows = []
    with (arm4 / "RERENDER.tsv").open(newline="") as source:
        for row in csv.DictReader(source, delimiter="\t"):
            if row["gate"] != "not_rerendered":
                continue
            rel = row["cell"]
            folder = arm4 / rel
            meta = json.loads((folder / "meta.json").read_text())
            attempt = meta["successful_attempt_index"]
            episode = json.loads((folder / f"attempt{attempt}_episode.json").read_text())
            task = meta["task"]
            rel_source = Path(episode["restore_objstate"]).parts[-5:]
            pos = Path(episode["restore_objstate"]) if args.use_original_paths else args.delivery / "data" / Path(*rel_source)
            anchor = int(episode["restore_report"]["anchor_plan"]["anchor_step"])
            switch = int(episode["switch_step"])
            with np.load(pos, allow_pickle=False) as arrays:
                steps = arrays["step_idx"]
                kind = "fluid" if task == "pour_liquid_into_cup" else "garment"
                sample_steps = arrays["fluid_step_idx"] if kind == "fluid" else steps
                names = json.loads(str(arrays[f"{kind}_names"]))
                rows.append({
                    "cell": rel, "task": task, "anchor": anchor, "switch": switch,
                    "anchor_reference": match(sample_steps, anchor),
                    "switch_reference": match(sample_steps, switch),
                    "k_plus_1_exists": (anchor + 1) in sample_steps,
                    "name_count": len(names), "names": names,
                    "archive_has_velocity": any(
                        key.startswith(kind + "_") and "vel" in key for key in arrays.files
                    ),
                    "metadata_particle_every": json.loads(str(arrays["meta"]))["particle_every"],
                    "particle_rows": len(sample_steps), "objstate_rows": len(steps),
                    "same_step_indices": np.array_equal(sample_steps, steps),
                })
    args.output.write_text(json.dumps(rows, indent=2) + "\n")
    for task in sorted({r["task"] for r in rows}):
        items = [r for r in rows if r["task"] == task]
        print(task, len(items), "particle_every", Counter(r["metadata_particle_every"] for r in items),
              "object counts", Counter(r["name_count"] for r in items),
              "same indices", sum(r["same_step_indices"] for r in items),
              "anchor exact", sum(r["anchor"] == r["anchor_reference"] for r in items),
              "switch exact", sum(r["switch"] == r["switch_reference"] for r in items),
              "adjacent row", sum(r["k_plus_1_exists"] for r in items),
              "velocity available", sum(r["archive_has_velocity"] for r in items))
        print("nonexact anchor/switch:",
              [(r["cell"], r["anchor"], r["anchor_reference"], r["switch"], r["switch_reference"])
               for r in items if r["anchor"] != r["anchor_reference"] or r["switch"] != r["switch_reference"]])


if __name__ == "__main__":
    main()
