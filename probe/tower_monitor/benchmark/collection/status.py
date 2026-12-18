"""Read published receipts and optionally generate a retry plan for missing cells."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from accept import RECEIPT, already_accepted, episode_path, fingerprint
from plan import FIELDS
from worker import read_plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--round", dest="rounds", type=int, choices=range(3, 9), action="append",
                        help="audit selected rounds directly from the given plan, repeatable")
    parser.add_argument("--deployment", action="append", required=True, help="allowed deployment ID, repeatable")
    parser.add_argument("--hashes", action="store_true", help="reread and hash accepted archives")
    parser.add_argument("--pending", type=Path, help="write missing cells to a new plan")
    args = parser.parse_args()
    rows = read_plan(args.plan)
    if args.rounds:
        rounds = set(args.rounds)
        if missing := rounds - {row["round"] for row in rows}:
            parser.error(f"Rounds absent from the given plan: {sorted(missing)}")
        rows = [row for row in rows if row["round"] in rounds]
    counts = Counter()
    pending = []
    for row in rows:
        if not already_accepted(args.campaign, row, args.deployment):
            pending.append(row)
            continue
        folder = episode_path(args.campaign / "episodes" / f"r{row['round']:02d}", row)
        receipt = json.loads((folder / RECEIPT).read_text())
        if args.hashes:
            for name, expected in receipt["files"].items():
                if fingerprint(folder / name) != expected:
                    raise ValueError(f"Published fingerprint changed: {folder / name}")
        counts[row["round"], row["split"], receipt["verdict"]] += 1
    if args.pending and pending:
        with args.pending.open("x", newline="") as output:
            writer = csv.DictWriter(output, FIELDS, delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(pending)
    print(json.dumps({
        "plan": str(args.plan),
        "plan_sha256": fingerprint(args.plan)["sha256"],
        "rounds": sorted({row["round"] for row in rows}),
        "planned": len(rows),
        "accepted": len(rows) - len(pending),
        "pending": len(pending),
        "groups": [
            {"round": round_id, "split": split, "verdict": verdict, "count": count}
            for (round_id, split, verdict), count in sorted(counts.items())
        ],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
