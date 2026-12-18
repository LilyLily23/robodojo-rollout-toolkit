#!/usr/bin/env python3
"""Definitive fold takeover plan for r1124.

Universe:
  A) every already-attempted fold cell under <tko>/fold_clothes (22 dirs) -- includes
     the cells mk_tko_cells.py drops because t>0.85 (they were attempted before);
  B) every new fold cell from the freshly generated fail list (never attempted).

Pass resolution (the tko tree has no pass level):
  * npz present  -> the npz's own garment_names must match that pass's recorded
                    objstate.npz garment_names (per-process counter is the fingerprint)
  * npz absent   -> the recorded name from REPORT_GARMENT_MATCH.md §1.2, or, for the
                    remaining ones, the pass that mk_tko_cells.py assigned.
step = best_of_3.json["switch_step"] (attempted) / the generated step column (new).

Writes <out>/fold_all7.cells, fold_run6.cells, lane{0,1,2}.cells, plan.json
"""
import ast
import glob
import json
import os
import sys

import numpy as np

FARM = "/mnt/public/hhx/Sim/v2/farm_r1124"
TKO = FARM + "/tko"
L = 500
# REPORT_GARMENT_MATCH.md §1.2, recorded archive names of the 13 blocked cells
BLOCKED_NAME = {
    (0, 12, 0.346): "garment/Top_Long/Top_Long_4_32#0",
    (0, 12, 0.85): "garment/Top_Long/Top_Long_4_32#0",
    (0, 20, 0.144): "garment/Top_Long/Top_Long_1_47#0",
    (0, 20, 1.0): "garment/Top_Long/Top_Long_1_47#0",
    (0, 30, 0.0): "garment/Top_Long/Top_Long_1_17#0",
    (0, 31, 0.55): "garment/Top_Long/Top_Long_4_22#0",
    (0, 32, 0.144): "garment/Top_Long/Top_Long_1_27#0",
    (0, 8, 0.95): "garment/Top_Long/Top_Long_1_17#0",
    (0, 9, 0.5): "garment/Top_Long/Top_Long_4_22#0",
    (2, 22, 0.55): "garment/Top_Long/Top_Long_4_17#0",
    (2, 34, 0.346): "garment/Top_Long/Top_Long_9_27#0",
    (2, 36, 0.55): "garment/Top_Long/Top_Long_4_37#0",
    (2, 37, 0.144): "garment/Top_Long/Top_Long_1_42#0",
}


def gnames(p):
    with np.load(p, allow_pickle=False) as z:
        v = z["garment_names"]
        if v.ndim == 0:
            val = ast.literal_eval(str(v.item()))
            return [val] if isinstance(val, str) else list(val)
        return [x.decode() if isinstance(x, bytes) else str(x) for x in v]


def pass_for(sel, lay, t, npz):
    want = None
    if npz:
        want = gnames(npz)[0]
    elif (sel, lay, t) in BLOCKED_NAME:
        want = BLOCKED_NAME[(sel, lay, t)]
    got = []
    for pas in ("clean1", "clean2"):
        p = os.path.join(FARM, pas, "fold_clothes", "selector%d" % sel,
                         "layout%d" % lay, "objstate.npz")
        if not os.path.exists(p):
            continue
        nm = gnames(p)
        if want is None or want in nm:
            got.append((pas, want is not None))
    if not got:
        return None, "unresolved(want=%s)" % want
    matching = [g for g in got if g[1]]
    if len(matching) == 1:
        return matching[0][0], "name-match"
    if len(got) == 1:
        return got[0][0], "only-pass-with-layout"
    return None, "ambiguous(%s)" % [g[0] for g in matching or got]


def main():
    out = sys.argv[1]
    newcells = sys.argv[2:]
    os.makedirs(out, exist_ok=True)
    rows, seen = [], set()

    # ---- A) attempted dirs -------------------------------------------------
    for d in sorted(glob.glob(TKO + "/fold_clothes/selector*/layout*/t*")):
        rel = d.split("fold_clothes/")[1]
        sel = int(rel.split("selector")[1].split("/")[0])
        lay = int(rel.split("layout")[1].split("/")[0])
        t = float(rel.split("/t")[-1])
        npz = sorted(glob.glob(d + "/attempt*_objstate_takeover.npz"))
        bj = os.path.join(d, "best_of_3.json")
        step = None
        if os.path.exists(bj):
            step = json.load(open(bj)).get("switch_step")
        pas, how = pass_for(sel, lay, t, npz[0] if npz else None)
        if pas is None:
            print("SKIP unresolved", rel, how)
            continue
        base = os.path.join(FARM, pas, "fold_clothes", "selector%d" % sel, "layout%d" % lay)
        r = {"sel": sel, "lay": lay, "t": t, "pass": pas, "step": int(step),
             "traj": base + "/traj.npz", "obj": base + "/objstate.npz",
             "cls": "present" if npz else "blocked", "why": how,
             "npz": len(npz)}
        assert os.path.exists(r["traj"]) and os.path.exists(r["obj"]), r
        rows.append(r)
        seen.add((sel, lay, round(t, 6)))

    # ---- B) new never-attempted cells -------------------------------------
    for cf in newcells:
        for line in open(cf):
            p = [x for x in line.rstrip("\n").split("\t") if x != ""]
            if len(p) < 7:
                continue
            sel, lay, t, traj, obj, step, pas = (int(p[0]), int(p[1]), float(p[2]), p[3],
                                                 p[4], int(p[5]), p[6])
            key = (sel, lay, round(t, 6))
            if key in seen:
                continue
            d = os.path.join(TKO, "fold_clothes", "selector%d" % sel, "layout%d" % lay, "t%g" % t)
            if glob.glob(d + "/attempt*_objstate_takeover.npz") or os.path.exists(
                    os.path.join(d, "best_of_3.json")):
                print("SKIP (already attempted, not in A?)", key)
                continue
            rows.append({"sel": sel, "lay": lay, "t": t, "pass": pas, "step": step,
                         "traj": traj, "obj": obj, "cls": "new", "why": "generated", "npz": 0})
            seen.add(key)

    order = {"blocked": 0, "new": 1, "present": 2}
    rows.sort(key=lambda r: (order[r["cls"]], r["sel"], r["lay"], r["t"]))
    from collections import Counter
    print("classification:", Counter(r["cls"] for r in rows), "total", len(rows))
    print("pass:", Counter((r["cls"], r["pass"]) for r in rows))
    for r in rows:
        print("  %-8s s%-2d l%-3d t=%-7g %s step=%-4d %s" % (
            r["cls"], r["sel"], r["lay"], r["t"], r["pass"], r["step"], r["why"]))
    with open(os.path.join(out, "plan.json"), "w") as f:
        json.dump(rows, f, indent=1)
    with open(os.path.join(out, "fold_all7.cells"), "w") as g, \
            open(os.path.join(out, "fold_run6.cells"), "w") as h:
        for r in rows:
            g.write("\t".join([str(r["sel"]), str(r["lay"]), "%.6f" % r["t"], r["traj"],
                               r["obj"], str(r["step"]), r["pass"]]) + "\n")
            h.write("\t".join([str(r["sel"]), str(r["lay"]), "%.6f" % r["t"], r["traj"],
                               r["obj"], str(r["step"])]) + "\n")
    # 3 lanes with the priority cells (blocked) spread round-robin at the head
    rank = {"blocked": 0, "new": 1, "present": 2}
    names = ["lane0.cells", "lane1.cells", "lane2.cells"]
    fhs = [open(os.path.join(out, n), "w") for n in names]
    i = 0
    for r in rows:                      # already cls-sorted -> blocked cells land on all 3 lanes first
        fhs[i % 3].write("\t".join([str(r["sel"]), str(r["lay"]), "%.6f" % r["t"], r["traj"],
                                    r["obj"], str(r["step"])]) + "\n")
        i += 1
    for f in fhs:
        f.close()
    print("wrote", out, names)


if __name__ == "__main__":
    main()
