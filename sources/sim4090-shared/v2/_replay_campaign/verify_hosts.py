#!/usr/bin/env python3
"""Delivery-tree integrity report, identical on both hosts (no cv2 needed)."""
import csv, hashlib, json, os, subprocess, sys
from pathlib import Path

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "/mnt/public/hhx/Sim/delivery_20261118/data/arm4")
TASKS = ("pour_liquid_into_cup", "fold_clothes")
LABEL = "regenerated_replay"


def sha256(p, blocks=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(blocks), b""):
            h.update(b)
    return h.hexdigest()


def main():
    print(f"ROOT {ROOT}")
    # 1) CHECKSUMS
    sums = {}
    for line in (ROOT / "CHECKSUMS.sha256").read_text().splitlines():
        if not line.strip():
            continue
        h, rel = line.split("  ", 1)
        sums[rel] = h
    bad, missing = [], []
    for rel, h in sums.items():
        p = ROOT / rel
        if not p.is_file():
            missing.append(rel)
        elif sha256(p) != h:
            bad.append(rel)
    metas = [str(p.relative_to(ROOT)) for p in ROOT.rglob("meta.json")]
    print(f"CHECKSUMS entries {len(sums)} · verified {len(sums)-len(bad)-len(missing)} · "
          f"BAD {len(bad)} · missing {len(missing)} · meta.json on disk {len(metas)}")
    if bad[:3]:
        print("  bad examples", bad[:3])

    # 2) mp4 / _old / rerender blocks
    live = sorted(p for p in ROOT.rglob("*.mp4") if "_old" not in p.parts)
    old = sorted(p for p in ROOT.rglob("_old/*.mp4"))
    old_prev = [p for p in old if p.name.endswith(".prev")]
    print(f"mp4 live {len(live)} · _old {len(old)} (of which .prev {len(old_prev)})")

    per_task = {}
    cap = {"present": 0, "absent": 0, "none": 0}
    lbl = 0
    for rel in metas:
        m = json.loads((ROOT / rel).read_text())
        r = m.get("rerender") or {}
        cell = rel.split("/meta.json")[0]
        parts = cell.split("/")
        task = parts[2] if len(parts) > 2 else "?"
        if task in TASKS:
            d = per_task.setdefault(task, {"cells": 0, "label": 0, "present": 0})
            d["cells"] += 1
            if r.get("label") == LABEL:
                d["label"] += 1
                if r.get("capture_state") == "present":
                    d["present"] += 1
        if r.get("label") == LABEL:
            lbl += 1
            cap[r.get("capture_state", "absent")] = cap.get(r.get("capture_state", "absent"), 0) + 1
    print(f"rerender.label={LABEL} {lbl} · capture_state {cap}")
    for t, d in sorted(per_task.items()):
        print(f"  {t:24s} cells {d['cells']} labelled {d['label']} capture_present {d['present']}")

    # 3) TSVs
    for name in ("RERENDER.tsv", "REAL_VERDICT.tsv"):
        p = ROOT / name
        rows = list(csv.DictReader(p.open(newline=""), delimiter="\t"))
        tasks = {}
        for r in rows:
            cell = r.get("cell", "")
            parts = cell.split("/")
            task = parts[2] if len(parts) > 2 else "?"
            tasks[task] = tasks.get(task, 0) + 1
        print(f"{name} rows {len(rows)} · cols {len(rows[0]) if rows else 0} · "
              f"pour {tasks.get(TASKS[0],0)} fold {tasks.get(TASKS[1],0)}")
    # 4) publish scope check: files that must never change
    tsv_pour = {r["cell"] for r in csv.DictReader((ROOT/"RERENDER.tsv").open(newline=""), delimiter="\t")
                if r["cell"].split("/")[2] in TASKS}
    print(f"TSV rows in scope (pour+fold) {len(tsv_pour)}")


if __name__ == "__main__":
    main()
