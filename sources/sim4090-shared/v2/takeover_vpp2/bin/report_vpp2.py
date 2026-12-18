#!/usr/bin/env python3
"""Progress/success report for the VPP2 make_kong route (out/vpp2)."""
import json, os, sys, glob, datetime

OUT = "/mnt/public/hhx/Sim/v2/takeover_4090/out/vpp2"
TOTAL = 48
rows = []
for f in glob.glob(os.path.join(OUT, "**", "best_of_3.json"), recursive=True):
    d = json.load(open(f))
    st = os.path.getmtime(f)
    rows.append((st, d))
rows.sort()
succ = sum(1 for _, d in rows if d.get("success"))
print(f"cells done {len(rows)}/{TOTAL}  success {succ}  fail {len(rows)-succ}"
      f"  rate {100.0*succ/len(rows) if rows else 0:.1f}%")
if rows:
    t0, t1 = rows[0][0], rows[-1][0]
    span = max(t1 - t0, 1e-9)
    print(f"first {datetime.datetime.fromtimestamp(t0):%H:%M:%S} last {datetime.datetime.fromtimestamp(t1):%H:%M:%S}"
          f"  span {span/60:.1f} min  cells/min {len(rows)/(span/60) if len(rows)>1 else float('nan'):.3f}")
def _steps(d):
    a = (d.get("attempt_outcomes") or [{}])[0]
    return a.get("suffix_steps") or a.get("steps") or 0

def _wall(d):
    return d.get("wall_s") or 0.0

print()
print(f"{'sel/lay':>9} {'t':>9} {'succ':>5} {'att':>3} {'steps':>6} {'wall_s':>7}")
for st, d in rows:
    print(f"{str(d['selector'])+'/'+str(d['layout']):>9} {d['t']:>9.4f} {str(d.get('success')):>5}"
          f" {d.get('attempts') or 0:>3} {_steps(d):>6} {_wall(d):>7.1f}")
claims = glob.glob(os.path.join(OUT, "**", ".claim"), recursive=True)
print(f"\nin flight ({len(claims)}): " + ", ".join(
    c.split("/make_kong/")[1].rsplit("/", 1)[0].replace("selector", "s").replace("layout", "l").replace("/", " ")
    for c in claims))
