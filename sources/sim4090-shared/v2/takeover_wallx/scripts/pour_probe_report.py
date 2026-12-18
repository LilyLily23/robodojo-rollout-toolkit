#!/usr/bin/env python3
"""pour T=0.15 probe report: attempt-level success + failure causes.

For each probe cell:
  success            -> expert handled it
  fail_expert        -> normal episode ended without success (attempt json status=done)
  abort              -> crashed/aborted (cell_fail.json / CELLFAIL / no attempt json)
Also prints score_at_T / final_score when available to see how close it got.
"""
import glob
import json
import os

D = "/mnt/public/hhx/Sim/v2/dagger_v1"
PROBE = D + "/wallx/pour_liquid_into_cup"
CELLS = D + "/wallx/cells_pour_t015_probe10.txt"

planned = []
for line in open(CELLS):
    p = line.rstrip("\n").split("\t")
    if len(p) >= 4:
        planned.append((int(p[0]), int(p[1]), float(p[2])))

rows = []
n_ok = n_exp = n_abort = n_pending = 0
for sel, lay, t in planned:
    cell = "%s/selector%d/layout%d/t%s" % (PROBE, sel, lay, ("%g" % t))
    b = os.path.join(cell, "best_of_3.json")
    if not os.path.exists(b):
        n_pending += 1
        rows.append((sel, lay, "pending", "", ""))
        continue
    d = json.load(open(b))
    ep = os.path.join(cell, "attempt1_episode.json")
    e = {}
    if os.path.exists(ep):
        try:
            e = json.load(open(ep))
        except Exception:
            pass
    cf = os.path.join(cell, "cell_fail.json")
    if d.get("success"):
        n_ok += 1
        rows.append((sel, lay, "success", "steps=%s" % d.get("steps"), "score=%.2f" % (e.get("final_score") or 0)))
    elif os.path.exists(cf) or (not e) or e.get("status") not in (None, "done"):
        n_abort += 1
        rows.append((sel, lay, "abort", (e.get("status") or "no_episode"), ""))
    else:
        n_exp += 1
        rows.append((sel, lay, "expert_fail", "steps=%s" % e.get("steps"),
                     "scoreT=%.2f final=%.2f" % (e.get("score_at_T") or 0, e.get("final_score") or 0)))

print("pour T=0.15 probe: planned=%d success=%d expert_fail=%d abort=%d pending=%d"
      % (len(planned), n_ok, n_exp, n_abort, n_pending))
valid = n_ok + n_exp  # aborts excluded from success rate
print("attempt-level success rate (excluding aborts): %s"
      % (("%d/%d = %.0f%%" % (n_ok, valid, 100.0 * n_ok / valid)) if valid else "n/a"))
for r in rows:
    print("  s%d_l%-3d %-12s %-20s %s" % r)
