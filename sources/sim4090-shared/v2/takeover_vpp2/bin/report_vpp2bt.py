#!/usr/bin/env python3
"""Status report for the build_tower VPP2 b3 chain (out route out/vpp2bt)."""
import glob, json, os, sys, time

OUT = sys.argv[1] if len(sys.argv) > 1 else "/mnt/public/hhx/Sim/v2/takeover_4090/out/vpp2bt"
CELLS = "/mnt/public/hhx/Sim/v2/takeover_vpp2/cells/bt_fail55.txt"
L = 1050
total = len([l for l in open(CELLS) if l.strip()])

rows = []
for p in glob.glob(os.path.join(OUT, "**", "best_of_3.json"), recursive=True):
    try:
        j = json.load(open(p))
    except Exception:
        continue
    outs = j.get("attempt_outcomes", [])
    rows.append(dict(t=float(j.get("t") or 0.0), ok=bool(j.get("success")),
                     att=len(outs), st=[a.get("status") for a in outs],
                     mtime=os.path.getmtime(p)))

inflight = []
for p in glob.glob(os.path.join(OUT, "**", "attempt*_episode.json"), recursive=True):
    d = os.path.dirname(p)
    if not os.path.exists(os.path.join(d, "best_of_3.json")):
        inflight.append(d)

def bucket(t):
    return "early(<0.2)" if t < 0.2 else "late(>=0.2)"

done = len(rows)
ok = sum(r["ok"] for r in rows)
print(f"build_tower VPP2 b3   done {done}/{total}   success {ok}   "
      f"rate {100.0*ok/done if done else 0:.1f}%   b3 (attempts cap 3)")
if inflight:
    print(f"in-flight cells: {len(inflight)}")

for b in ("early(<0.2)", "late(>=0.2)"):
    sub = [r for r in rows if bucket(r["t"]) == b]
    k = sum(r["ok"] for r in sub)
    print(f"  {b:<12} done {len(sub):>2}  success {k:>2}"
          f"  rate {100.0*k/len(sub) if sub else 0:5.1f}%")

# failure classification: restore_failed (infrastructure, fixable) vs policy_failed
rf = [r for r in rows if not r["ok"] and "restore_failed" in r["st"]]
pf = [r for r in rows if not r["ok"] and "restore_failed" not in r["st"]]
print(f"  failures: restore-failed {len(rf)} (fixable)  |  policy-failed {len(pf)} (genuinely unsolved)")
if rf:
    print("    restore-failed cells: " + ", ".join(f"t{r['t']:.3f}" for r in rf[:8]))
from collections import Counter
hist = Counter(st for r in rows for st in r["st"])
print("  attempt-level status: " + "  ".join(f"{k}={v}" for k, v in sorted(hist.items())))
hist_att = Counter(r["att"] for r in rows)
print("  attempts used per closed cell: " + "  ".join(f"{k}att={v}" for k, v in sorted(hist_att.items())))

if done >= 2:
    ts = sorted(r["mtime"] for r in rows)
    span_min = (ts[-1] - ts[0]) / 60.0
    if span_min > 0:
        rate = (done - 1) / span_min
        print(f"  empirical {rate*60:.2f} cells/h ({span_min:.0f} min span, n={done})"
              f"  ETA {(total-done)/rate/60:.1f} h for remaining {total-done}")

# model projection from the MEASURED aggregate rate (n=2 workers sharing one server:
# 0.43 steps/s each = 0.86 aggregate; solo worker was 0.68, so the 2nd worker adds +26%)
AGG = float(os.environ.get("AGG", "0.86"))
EATT = float(os.environ.get("EATT", "1.8"))
avg_t = sum(float(l.split()[2]) for l in open(CELLS) if l.strip()) / total
suffix = L * (1 - avg_t)
early = [float(l.split()[2]) for l in open(CELLS) if l.strip() and float(l.split()[2]) < 0.2]
e_suf = sum(L * (1 - t) for t in early) / len(early)
print(f"  model @ aggregate {AGG:.2f} steps/s (measured), avg suffix {suffix:.0f} steps, E[att]={EATT}:")
print(f"    all {total} cells ~ {total*EATT*suffix/AGG/3600:.0f} h + ~2.5 h restore overhead")
print(f"    early bucket ({len(early)} cells, suffix {e_suf:.0f}) ~ {len(early)*EATT*e_suf/AGG/3600:.1f} h")
