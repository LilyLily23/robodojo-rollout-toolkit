#!/usr/bin/env python3
"""Emit cells rows whose out dir has no best_of_3.json yet (claim-aware queue builder)."""
import json, os, sys
cells_file, task = sys.argv[1], sys.argv[2]
limit = int(sys.argv[3]) if len(sys.argv) > 3 else 0
M = sys.argv[4] if len(sys.argv) > 4 else "/mnt/public/hhx/Sim/v2/takeover_wallx"
n = 0
for line in open(cells_file):
    line = line.rstrip("\n")
    if not line.strip() or line.lstrip().startswith("#"):
        continue
    p = line.split("\t") if "\t" in line else line.split()
    if len(p) < 3:
        continue
    d = os.path.join(M, task, "selector%d" % int(p[0]), "layout%d" % int(p[1]), "t%g" % float(p[2]))
    if os.path.exists(os.path.join(d, "best_of_3.json")):
        continue
    _cf = os.path.join(d, "cell_fail.json")
    if os.path.exists(_cf):
        try:
            _e = json.load(open(_cf))
            if int(_e.get("n", 1)) >= 3:
                continue
        except Exception:
            pass
    print("\t".join(p[:4]) if len(p) >= 4 else line + "\t-")
    n += 1
    if limit and n >= limit:
        break
