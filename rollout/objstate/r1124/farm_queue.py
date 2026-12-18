#!/usr/bin/env python3
"""Build a claimable single-cell queue for the r1124 farm (ABSOLUTE farm root).

One file per pending cell: <cells_dir>/<pass>__<task>__s<sel>__l<lay>.cell
contents: "pass<TAB>task<TAB>selector<TAB>layout"

Resume-aware, same rules as farm_rollout_r1124.py:
  * skip when <root>/<pass>/<task>/selector<S>/layout<L>/episode.json exists
  * skip when UNSTABLE_FAILS >= RD_UNSTABLE_SKIP_N (default 3)

Usage: farm_queue.py <farm_root> <cells_dir> [--passes clean1,clean2]
"""
import os
import sys

TASKS = ["pour_liquid_into_cup", "fold_clothes"]
SELS = [0, 1, 2]


def main():
    root = os.path.abspath(sys.argv[1])          # absolute -- see §528 trap
    cells_dir = os.path.abspath(sys.argv[2])
    passes = ["clean1", "clean2"]
    if "--passes" in sys.argv:
        passes = sys.argv[sys.argv.index("--passes") + 1].split(",")
    nskip = int(os.environ.get("RD_UNSTABLE_SKIP_N", "3"))
    os.makedirs(cells_dir, exist_ok=True)
    tot = done = unstable = missing_q = 0
    per = {}
    for pas in passes:
        for task in TASKS:
            for sel in SELS:
                qf = os.path.join(root, "ops", "queue", f"{pas}__{task}__selector{sel}.txt")
                if not os.path.exists(qf):
                    print("MISSING QUEUE %s" % qf)
                    missing_q += 1
                    continue
                layouts = [int(x) for x in open(qf).read().strip().split(",") if x.strip()]
                for lay in layouts:
                    tot += 1
                    d = os.path.join(root, pas, task, f"selector{sel}", f"layout{lay}")
                    if os.path.exists(os.path.join(d, "episode.json")):
                        done += 1
                        continue
                    try:
                        uf = int(open(os.path.join(d, "UNSTABLE_FAILS")).read().strip())
                    except Exception:
                        uf = 0
                    if uf >= nskip:
                        unstable += 1
                        continue
                    fn = os.path.join(cells_dir, f"{pas}__{task}__s{sel}__l{lay}.cell")
                    with open(fn, "w") as f:
                        f.write("\t".join([pas, task, str(sel), str(lay)]) + "\n")
                    per[(pas, task)] = per.get((pas, task), 0) + 1
    print(f"root={root}")
    print(f"total={tot} done={done} unstable_skipped={unstable} pending={tot - done - unstable}")
    for k in sorted(per):
        print("  pending %-8s %-24s %d" % (k[0], k[1], per[k]))


if __name__ == "__main__":
    main()
