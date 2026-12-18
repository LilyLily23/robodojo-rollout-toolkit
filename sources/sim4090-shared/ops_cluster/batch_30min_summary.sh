#!/bin/bash
# node2 batch 30-min summary (Lead 10:46 calibration): writes /opt/rd_home/logs/batch_30min_summary.txt
set -uo pipefail
OUT=/opt/rd_home/logs/batch_30min_summary.txt
W1="2026-10-29 10:31:50"; W2="2026-10-29 11:02:40"
{
echo "=== node2 batch 30-min summary $(date '+%F %T') ==="
echo "--- [1] cells completed in window (best_of_3 mtime) ---"
find /mnt/public/hhx/Sim/takeover -name best_of_3.json -newermt "$W1" ! -newermt "$W2" 2>/dev/null | wc -l
echo "--- [2] per-worker CELLEND (batch pass since 10:13) ---"
for f in /opt/rd_cell_logs/batch_*.log; do echo "$(basename "$f"): starts=$(grep -ac CELLSTART "$f") ends=$(grep -ac CELLEND "$f") builds=$(grep -ac 'env built in' "$f") reuse=$(grep -ac 'cells_done_this_proc=[1-9]' "$f")"; done
echo "--- [3] attempt distribution (cells completed in window) ---"
for f in $(find /mnt/public/hhx/Sim/takeover -name best_of_3.json -newermt "$W1" ! -newermt "$W2" 2>/dev/null); do
  python3 -c "import json,sys;d=json.load(open(sys.argv[1]));print('attempts=%s success=%s' % (d.get('attempts'),d.get('success')))" "$f" 2>/dev/null
done | sort | uniq -c
echo "--- [4] per-cell wall by batch position (sum attempt wall_s) ---"
python3 - <<'PY'
import glob, re, json, os
for bf in sorted(glob.glob('/opt/rd_cell_logs/batch_*.log')):
    txt=open(bf, errors='replace').read()
    rows=[]
    for idx,m in enumerate(re.finditer(r'\[tko\] CELLSTART (\S+) s(\d+) l(\d+) t(\S+)', txt)):
        task,sel,lay,tt=m.group(1),int(m.group(2)),int(m.group(3)),m.group(4)
        d=f'/mnt/public/hhx/Sim/takeover/{task}/selector{sel}/layout{lay}/t{tt}'
        walls=[]
        for j in range(1,5):
            p=os.path.join(d,f'attempt{j}_episode.json')
            if os.path.exists(p):
                try: walls.append(float(json.load(open(p)).get('wall_s') or 0))
                except Exception: pass
        rows.append((idx+1, f'{task}/s{sel}/l{lay}/t{tt}', sum(walls), len(walls)))
    if rows:
        print(os.path.basename(bf))
        for r in rows[:6]:
            print('   cell#%d %s total_wall=%.0fs attempts=%d' % r)
PY
echo "--- [5] CELLEND -> next CELLSTART + rebuild check ---"
for f in /opt/rd_cell_logs/batch_*.log; do echo "## $(basename "$f")"; grep -aE "CELLSTART|CELLEND|building env|env built" "$f" | tail -8; done
echo "--- [6] BATCH pass lines (ours) ---"
for f in tcurve_stack_blocks_s4-5 tcurve_stack_blocks_s6-7 tcurve_insert_tubes_s4 tcurve_insert_tubes_s6 tcurve_insert_tubes_s5-7 tcurve_insert_tubes_s0-1-2-3-4-5-6-7; do grep -a "BATCH pass=" /mnt/public/hhx/Sim/logs/$f.log 2>/dev/null | tail -2; done
echo "--- [7] faults ---"
echo "strike_poison=$(grep -a 'STRIKE\|POISON' /mnt/public/hhx/Sim/logs/tcurve_*.log 2>/dev/null | wc -l)"
echo "oom=$(cat /opt/rd_cell_logs/batch_*.log 2>/dev/null | grep -acE 'CUDA out of memory|Out of memory')"
echo "crash_since_1031=$(find /mnt/public/cwy/robodojo-x1pro/env/lib/python3.11/site-packages/isaacsim/kit/data/Kit/Isaac-Sim/5.1 -name 'crash_*.txt' -newermt '10:31' 2>/dev/null | wc -l)"
echo "crash_since_1013=$(find /mnt/public/cwy/robodojo-x1pro/env/lib/python3.11/site-packages/isaacsim/kit/data/Kit/Isaac-Sim/5.1 -name 'crash_*.txt' -newermt '10:13' 2>/dev/null | wc -l)"
echo "--- [8] uplink ---"
sent(){ ss -tni 2>/dev/null | grep -A1 -E "127\.0\.0\.1:721[1-5] " | grep -o "bytes_sent:[0-9]*" | awk -F: '{s+=$2} END {print s+0}'; }
for i in 1 2; do a=$(sent); sleep 20; b=$(sent); echo "win$i=$(( (b-a)/20/1024 )) KiB/s"; done
echo "--- [9] GPU / procs ---"
nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv,noheader
echo "workers=$(ps -eo args | grep -c 'ops/cluster_worker') auto_sweep=$(pgrep -f '[a]uto_sweep_node2.sh' | wc -l) watchdog=$(pgrep -f '[h]ang_watchdog_unified' | wc -l)"
} 2>&1 | tee -a "$OUT"
