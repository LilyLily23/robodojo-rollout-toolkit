#!/bin/bash
# acceptance.sh -- one-shot handover §6 acceptance snapshot (2026-10-28).
#
# Prints:
#   1) A100 inference services health (7 ports, 426 + real WS selfcheck if available)
#   2) local production: workers, cells done, per-worker steps/min
#   3) cluster nodes: workers, cells done/new, kit_janitor, crash files
#   4) data: new-protocol cell counts per T (local + cluster merged by audit)
#   5) pending cell count (fleet-wide)
# Exit 0 when the headline criteria look healthy, 1 otherwise (best effort).
set -uo pipefail
L=/media/star/Work/Sim/timing_value_rd
R=/mnt/public/hhx/Sim
ok=1

echo "==================== 1) A100 services ===================="
A100=$(timeout 25 ssh -p 41275 -o ConnectTimeout=8 root@113.56.214.18 \
  'bash /mnt/public/hhx/timing_value_rd/ops/a100_health.sh -q 2>/dev/null | tail -1' 2>/dev/null)
echo "A100: ${A100:-UNREACHABLE}"
case "$A100" in *GREEN*) : ;; *) ok=0 ;; esac

echo "==================== 2) local 4090 ===================="
NTK=$(ps -eo args | grep -cE '[t]akeover_rollout\.py --task')
echo "tk workers running: $NTK"
find "$L/takeover" -name best_of_3.json 2>/dev/null | wc -l | sed 's/^/local new-protocol cells: /'
for f in /tmp/rd_cell_logs/*.log; do
  [ -f "$f" ] || continue
  s=$(tr '\r' '\n' < "$f" 2>/dev/null | sed 's/\x1b\[[0-9;]*m//g' | grep -aoE 'env0 step: [0-9]+' | tail -1 | grep -oE '[0-9]+$')
  [ -n "${s:-}" ] && echo "  $(basename "$f" .log): step=$s"
done
grep -a "\[prof\]" /tmp/rd_cell_logs/*.log 2>/dev/null | tail -2

echo "==================== 3) cluster nodes ===================="
for spec in "43905:node1" "43605:node2"; do
  port=${spec%%:*}; name=${spec##*:}
  out=$(timeout 25 ssh -p "$port" -o ConnectTimeout=8 root@guangdong-b-is.cloud.infini-ai.com \
    "echo workers=\$(ps -eo args | grep -cE 'takeover[_]rollout.py --task'); \
     echo janitor=\$(ps -eo args | grep -cE 'kit[_]janitor'); \
     echo crashfiles=\$(ls /mnt/public/cwy/robodojo-x1pro/env/lib/python3.11/site-packages/isaacsim/kit/data/Kit/Isaac-Sim/5.1/crash_*.txt 2>/dev/null | wc -l); \
     echo cells=\$(find $R/takeover -name best_of_3.json 2>/dev/null | wc -l); \
     echo farm=\$(find $R/farm -name episode.json 2>/dev/null | wc -l); \
     echo tunnels=\$(for p in 7201 7202 7211 7212; do printf '%s:%s ' \$p \$(curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:\$p/ 2>/dev/null); done)" 2>/dev/null | tr '\n' ' ')
  echo "$name: ${out:-UNREACHABLE}"
done

echo "==================== 4) merged data (audit) ===================="
if [ -f "$L/audit/audit_summary.json" ]; then
  python3 - "$L/audit/audit_summary.json" <<'PY'
import json, sys, collections
try:
    d = json.load(open(sys.argv[1]))
except Exception as e:
    print("audit_summary unreadable:", e); raise SystemExit(0)
cells = d.get("cells") if isinstance(d, dict) else d
if isinstance(cells, dict):
    cells = list(cells.values())
mat = collections.defaultdict(lambda: [0, 0])
for c in cells or []:
    if not isinstance(c, dict):
        continue
    if c.get("protocol") not in ("new", "new_protocol", "2L") and not c.get("best_of_3"):
        # tolerate several schemas
        if not c.get("new_protocol"):
            continue
    key = (c.get("task"), c.get("t"))
    mat[key][1] += 1
    if c.get("success"):
        mat[key][0] += 1
for k in sorted(mat, key=lambda x: (str(x[0]), float(x[1]) if x[1] is not None else 0)):
    s, n = mat[k]
    print(f"  {k[0]:14s} T={k[1]}: {s}/{n}")
PY
else
  echo "  (no audit/audit_summary.json yet)"
fi

echo "==================== 5) fleet pending grid ===================="
python3 - "$L" <<'PY'
import subprocess, sys
L = sys.argv[1]
for task in ("stack_blocks", "insert_tubes"):
    out = subprocess.run([sys.executable, f"{L}/cell_queue.py", "--task", task,
                          "--data-roots", L, "--out-root", L,
                          "--slots", "0,1,2,3,4,5,6,7", "--slot-n", "8"],
                         capture_output=True, text=True).stdout
    n = len([x for x in out.splitlines() if x.strip()])
    print(f"  {task}: {n} cells still pending")
PY

echo "RESULT: $([ "$ok" = 1 ] && echo HEALTHY || echo CHECK)"
exit $(( 1 - ok ))
