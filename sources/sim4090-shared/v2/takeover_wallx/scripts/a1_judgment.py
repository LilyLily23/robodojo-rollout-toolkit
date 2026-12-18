#!/usr/bin/env python3
"""a1 judgment report for bt/mk/pour @ E.

Reports per task:
  * cell-level: best_of_3.json count + success (a1: == attempt-level)
  * attempt-level: attempt*_episode.json count + success (cross-check)
  * suffix_steps distribution for FAILED attempts:
        steps >= 2L (打满)  -> expert完全无进展
        steps <  2L (提前结束) -> expert 做了事但没成功
  * per-cell detail with switch_step / steps / L
"""
import glob
import json
import os

D = "/mnt/public/hhx/Sim/v2/dagger_v1/wallx_flora"
TASKS = {"build_tower": "bt", "make_kong": "mk", "pour_liquid_into_cup": "pour"}


def main():
    for task, tag in TASKS.items():
        cells = sorted(glob.glob("%s/%s/selector*/layout*/t*/best_of_3.json" % (D, task)))
        eps = sorted(glob.glob("%s/%s/selector*/layout*/t*/attempt*_episode.json" % (D, task)))
        cell_ok = sum(1 for b in cells if json.load(open(b)).get("success"))
        att_ok = sum(1 for e in eps if json.load(open(e)).get("success"))
        print("== %s (%s) ==" % (tag, task))
        print("  cell-level   : %d / %d" % (cell_ok, len(cells)))
        print("  attempt-level: %d / %d" % (att_ok, len(eps)))
        full = early = 0
        rows = []
        for e in eps:
            d = json.load(open(e))
            steps = d.get("steps") or 0
            L = d.get("L") or 0
            lim = 2 * L
            suff = d.get("suffix_steps")
            if d.get("success"):
                continue
            if steps >= lim:
                full += 1
            else:
                early += 1
            rows.append((os.path.basename(os.path.dirname(e)), d.get("attempt"), steps, lim, suff,
                         "FULL" if steps >= lim else "early"))
        print("  failures: %d  (full=2L: %d, early: %d)" % (full + early, full, early))
        for r in rows[:20]:
            print("    %-36s att=%s steps=%-5s lim=%-5s suffix=%-5s %s" % r)
        print()


if __name__ == "__main__":
    main()
