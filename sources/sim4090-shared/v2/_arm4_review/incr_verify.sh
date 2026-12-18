#!/bin/bash
# Verify every finished cell once, accumulating into $CUM. Re-runnable; only new cells cost time.
set -uo pipefail
R=/mnt/public/hhx/Sim/v2/_arm4_review
PY=/mnt/public/cwy/robodojo-x1pro/env/bin/python
CUM=${CUM:-/tmp/verify_cum.json}
cd "$R"
find out_156 -name rerender.json | sed 's|.*out_156/n[12]/||; s|/rerender.json||' | sort > /tmp/all_done.txt
$PY - "$CUM" <<'PY'
import json, sys, os
cum = json.load(open(sys.argv[1])) if os.path.exists(sys.argv[1]) else []
have = {r["cell"] for r in cum if r.get("gate") not in (None, "missing")}
new = [l.strip() for l in open("/tmp/all_done.txt") if l.strip() and l.strip() not in have]
open("/tmp/new_done.txt", "w").write("\n".join(new) + ("\n" if new else ""))
print(f"cumulative={len(cum)} new={len(new)}")
PY
if [ -s /tmp/new_done.txt ]; then
  $PY verify156.py --queue /tmp/new_done.txt --outs "$R/out_156/n1" "$R/out_156/n2" --json /tmp/verify_new.json > /tmp/verify_new.log 2>&1
  $PY - "$CUM" <<'PY'
import json, sys, os
cum = json.load(open(sys.argv[1])) if os.path.exists(sys.argv[1]) else []
new = json.load(open("/tmp/verify_new.json"))
by = {r["cell"]: r for r in cum}
by.update({r["cell"]: r for r in new})
out = sorted(by.values(), key=lambda r: r["cell"])
json.dump(out, open(sys.argv[1], "w"), indent=1)
print(f"cumulative now {len(out)}")
PY
fi
