#!/usr/bin/env python3
"""Plan the fold takeover run: classify every fold cell with a real-verdict fail.

blocked  : tko dir exists with best_of_3.json but NO *_objstate_takeover.npz
           (the 13 cells the garment-name matcher rejected)
new      : tko dir does not exist (never attempted)
present  : tko dir already has an npz (re-run to re-validate with the fixed
           capture instrument; original files are backed up)

Writes <out>/fold_all7.cells  (7 cols, for mk_snap_jobs2.py)
       <out>/fold_run6.cells  (6 cols, priority order: blocked, new, present)
       <out>/lane{0,1,2}.cells (round-robin)
Usage: plan_fold.py <farm_root> <tko_root> <out_dir> <cells_file>...
"""
import glob
import os
import sys


def main():
    farm, tko, out = sys.argv[1], sys.argv[2], sys.argv[3]
    os.makedirs(out, exist_ok=True)
    rows = {}
    for cf in sys.argv[4:]:
        if "fold_clothes" not in os.path.basename(cf):
            continue
        for line in open(cf):
            p = [x for x in line.rstrip("\n").split("\t") if x != ""]
            if len(p) < 7:
                continue
            sel, lay, t, traj, obj, step, pas = int(p[0]), int(p[1]), float(p[2]), p[3], p[4], int(p[5]), p[6]
            key = (sel, lay, round(t, 6))
            # first pass wins; clean1 sorts first in the argv order
            rows.setdefault(key, {"sel": sel, "lay": lay, "t": t, "traj": traj,
                                  "obj": obj, "step": step, "pass": pas})
    cls = {"blocked": [], "new": [], "present": []}
    for key, r in sorted(rows.items()):
        d = os.path.join(tko, "fold_clothes", "selector%d" % r["sel"],
                         "layout%d" % r["lay"], "t%g" % r["t"])
        npz = glob.glob(os.path.join(d, "attempt*_objstate_takeover.npz"))
        if npz:
            r["why"] = "npz=%d" % len(npz)
            cls["present"].append(r)
        elif os.path.exists(os.path.join(d, "best_of_3.json")):
            r["why"] = "best_of_3-no-npz"
            cls["blocked"].append(r)
        else:
            r["why"] = "never-attempted"
            cls["new"].append(r)
    order = []
    for k in ("blocked", "new", "present"):
        print("%-8s %d" % (k, len(cls[k])))
        for r in cls[k]:
            print("    s%-2d l%-3d t=%-8g %s %s" % (r["sel"], r["lay"], r["t"], r["pass"], r["why"]))
        order += cls[k]
    f7 = os.path.join(out, "fold_all7.cells")
    f6 = os.path.join(out, "fold_run6.cells")
    with open(f7, "w") as g, open(f6, "w") as h:
        for r in order:
            g.write("\t".join([str(r["sel"]), str(r["lay"]), "%.6f" % r["t"], r["traj"],
                               r["obj"], str(r["step"]), r["pass"]]) + "\n")
            h.write("\t".join([str(r["sel"]), str(r["lay"]), "%.6f" % r["t"], r["traj"],
                               r["obj"], str(r["step"])]) + "\n")
    lanes = [[], [], []]
    for i, r in enumerate(order):
        lanes[i % 3].append(r)
    for i, L in enumerate(lanes):
        with open(os.path.join(out, "lane%d.cells" % i), "w") as h:
            for r in L:
                h.write("\t".join([str(r["sel"]), str(r["lay"]), "%.6f" % r["t"], r["traj"],
                                   r["obj"], str(r["step"])]) + "\n")
        print("lane%d: %d cells" % (i, len(L)))
    print("total fold takeover cells:", len(order))


if __name__ == "__main__":
    main()
