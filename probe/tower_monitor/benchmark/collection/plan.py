"""Freeze the R05 layout groups and generate the six-round build_tower grid."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


COLLECTION = Path(__file__).resolve().parent
LAYOUT_LOCK = COLLECTION.parent / "layout_splits.json"
R05 = COLLECTION.parents[1] / "runs" / "r05.json"
ROUNDS = range(3, 9)
CANARY_LAYOUTS = {(0, 11), (1, 1), (2, 0)}
FIELDS = ("round", "selector", "layout", "policy_seed", "split")


def freeze_layouts(source):
    raw = source.read_bytes()
    by_layout = defaultdict(set)
    historical = Counter()
    for case in json.loads(raw)["cases"]:
        key = (case["selector"], case["layout"])
        by_layout[key].add({"train": "train", "cal": "cal", "test": "blind"}[case["split"]])
        historical[(*key, case["pass"])] += 1
    expected = {(selector, layout) for selector in range(3) for layout in range(55)}
    if set(by_layout) != expected or historical != Counter(
        (selector, layout, round_id) for selector, layout in expected for round_id in (1, 2)
    ):
        raise ValueError("R05 must hold both historical rounds of the complete layout grid")
    groups = {str(selector): defaultdict(list) for selector in range(3)}
    for (selector, layout), tags in sorted(by_layout.items()):
        if len(tags) != 1:
            raise ValueError(f"Rounds disagree on layout group {(selector, layout)}")
        groups[str(selector)][next(iter(tags))].append(layout)
    for selector, group in groups.items():
        if {split: len(layouts) for split, layouts in group.items()} != {"train": 33, "cal": 11, "blind": 11}:
            raise ValueError(f"Unexpected group sizes for selector {selector}")
    return {
        "schema": "tower_layout_splits/v1",
        "task": "build_tower",
        "source": "runs/r05.json",
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "selectors": groups,
    }


def policy_seed(round_id, selector, layout):
    name = f"tower-pi05/v1/{round_id}/{selector}/{layout}".encode()
    return int.from_bytes(hashlib.blake2s(name, digest_size=4).digest(), "big")


def make_rows(layout_lock):
    by_layout = {
        (int(selector), layout): split
        for selector, groups in layout_lock["selectors"].items()
        for split, layouts in groups.items()
        for layout in layouts
    }
    if len(by_layout) != 165 or any(by_layout.get(key) != "train" for key in CANARY_LAYOUTS):
        raise ValueError("Expected a complete grid and training-only canary layouts")
    rows = [
        (round_id, selector, layout, policy_seed(round_id, selector, layout), split)
        for round_id in ROUNDS
        for (selector, layout), split in sorted(by_layout.items())
    ]
    if len({row[3] for row in rows}) != len(rows) or any(row[3] == 0 for row in rows):
        raise ValueError("Policy seeds must be unique and differ from the stock default")
    return rows


def write_new(path, content):
    if path.exists():
        if path.read_text() != content:
            raise ValueError(f"Existing frozen file differs: {path}")
    else:
        with path.open("x", encoding="utf-8") as file:
            file.write(content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true", help="create or check the frozen layout assignment")
    parser.add_argument("--canary", action="store_true", help="three training layouts in rounds 3 and 4")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.freeze:
        layout_lock = freeze_layouts(R05)
        write_new(LAYOUT_LOCK, json.dumps(layout_lock, indent=2, sort_keys=True) + "\n")
    else:
        layout_lock = json.loads(LAYOUT_LOCK.read_text())
    rows = make_rows(layout_lock)
    if args.canary:
        rows = [row for row in rows if row[0] in (3, 4) and row[1:3] in CANARY_LAYOUTS]
    from io import StringIO

    table = StringIO()
    writer = csv.writer(table, delimiter="\t", lineterminator="\n")
    writer.writerow(FIELDS)
    writer.writerows(rows)
    write_new(args.output, table.getvalue())
    print(f"{args.output}: {len(rows)} planned episodes")


if __name__ == "__main__":
    main()
