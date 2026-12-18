#!/usr/bin/env python3
"""Final accounting for the r1124 unstick run.

Prints:
  farm      : episode.json count, per (pass,task) done/fail/pass, mean cell wall time
  takeover  : per task cells attempted, capture_state present (npz), capture_status ok,
              real-verdict distribution per task
  snapshot  : (delegated to measure_r1124.py)

Usage: summarize_r1124.py <farm_root> <timing_glob_dir>
"""
import collections
import glob
import json
import os
import sys

FARM = sys.argv[1] if len(sys.argv) > 1 else "/mnt/public/hhx/Sim/v2/farm_r1124"
LOGS = sys.argv[2] if len(sys.argv) > 2 else os.path.join(FARM, "logs")

# ---------- farm -----------------------------------------------------------
eps = sorted(glob.glob(os.path.join(FARM, "clean*", "*", "selector*", "layout*", "episode.json")))
per = collections.Counter()
verd = collections.Counter()
for ep in eps:
    parts = ep.split("/")
    pas, task = parts[-5], parts[-4]
    per[(pas, task)] += 1
    try:
        e = json.load(open(ep))
    except Exception:
        verd[(pas, task, "unreadable")] += 1
        continue
    v = ((e.get("real_verdict") or {}).get("verdict")) or "none"
    verd[(pas, task, v)] += 1
print("=== farm: %d episode.json" % len(eps))
for k in sorted(per):
    print("  %-7s %-24s n=%-3d pass=%-3d fail=%-3d none=%d" % (
        k[0], k[1], per[k], verd[(k[0], k[1], "pass")], verd[(k[0], k[1], "fail")],
        verd[(k[0], k[1], "none")]))
print("  total verdicts: pass=%d fail=%d none=%d" % (
    sum(v for k, v in verd.items() if k[2] == "pass"),
    sum(v for k, v in verd.items() if k[2] == "fail"),
    sum(v for k, v in verd.items() if k[2] == "none")))

# farm single-cell timings (this run's lanes)
tfs = sorted(glob.glob(os.path.join(LOGS, "timing_L*.tsv")))
dts = []
for tf in tfs:
    for line in open(tf):
        p = line.rstrip("\n").split("\t")
        if len(p) >= 6:
            try:
                dts.append((int(p[5]), p[0], p[1], int(p[4])))
            except ValueError:
                pass
if dts:
    vals = sorted(d[0] for d in dts)
    print("  single-cell timings: n=%d mean=%.0fs median=%.0fs min=%d max=%d  rc!=0:%d" % (
        len(vals), sum(vals) / len(vals), vals[len(vals) // 2], vals[0], vals[-1],
        sum(1 for d in dts if d[3] != 0)))
    # per-task means
    bt = collections.defaultdict(list)
    for d in dts:
        bt[(d[1], d[2])].append(d[0])
    for k in sorted(bt):
        v = bt[k]
        print("    %-7s %-24s n=%-3d mean=%.0fs" % (k[0], k[1], len(v), sum(v) / len(v)))

# ---------- takeover ------------------------------------------------------
TKO = os.path.join(FARM, "tko")
for task in ("pour_liquid_into_cup", "fold_clothes"):
    cells = sorted(glob.glob(os.path.join(TKO, task, "selector*", "layout*", "t*")))
    present = [c for c in cells if glob.glob(os.path.join(c, "attempt*_objstate_takeover.npz"))]
    okc, verd_c = [], collections.Counter()
    n_npz = 0
    garment_vel = 0
    for c in cells:
        npzs = sorted(glob.glob(os.path.join(c, "attempt*_objstate_takeover.npz")))
        n_npz += len(npzs)
        cok = False
        for f in glob.glob(os.path.join(c, "attempt*_capture_checks.json")):
            try:
                d = json.load(open(f))
            except Exception:
                continue
            if d.get("summary", {}).get("capture_status") == "ok":
                cok = True
        if cok:
            okc.append(c)
        bj = os.path.join(c, "best_of_3.json")
        v = "none"
        if os.path.exists(bj):
            try:
                b = json.load(open(bj))
                v = ((b.get("real_verdict") or {}).get("verdict")) or (
                    "pass" if b.get("real_success") else "fail")
            except Exception:
                pass
        verd_c[v] += 1
    print("=== takeover %s: %d cells attempted, %d present (npz), %d npz files" % (
        task, len(cells), len(present), n_npz))
    print("    capture_status ok cells: %d" % len(okc))
    print("    real verdicts: %s" % dict(verd_c))

# fabric-velocity presence in fold npz
try:
    import numpy as np
    bad = []
    for task in ("fold_clothes",):
        for c in sorted(glob.glob(os.path.join(TKO, task, "selector*", "layout*", "t*"))):
            for f in sorted(glob.glob(os.path.join(c, "attempt*_objstate_takeover.npz"))):
                with np.load(f, allow_pickle=False) as z:
                    if "garment_0_vel" not in z.files:
                        bad.append(f)
    print("=== fold npz missing garment_0_vel: %d" % len(bad))
    for b in bad[:10]:
        print("    ", b)
except Exception as exc:  # noqa: BLE001
    print("=== garment_0_vel scan skipped:", exc)
