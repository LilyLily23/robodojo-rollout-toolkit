#!/bin/bash
# monitor_v2.sh -- production metrics sampler (2026-10-28).
#
# Every SAMPLE_S seconds appends one CSV row per active local takeover worker:
#   ts,worker,cell,step,steps_per_min,tunnel_MBps
# plus a global line (worker=GLOBAL) with farm/takeover counts on local and
# cluster and the A100 health verdict every 5 min.
#
# Step counters are parsed from the node-local per-cell logs written by
# run_tcurve.sh v2 (/tmp/rd_cell_logs/<cell>.log) -- those logs contain the
# env's "env0 step: N / M" progress lines.
#
# Usage: monitor_v2.sh [interval_seconds]
set -uo pipefail
L=/media/star/Work/Sim/timing_value_rd
OUT=$L/logs/prod_metrics.csv
INT=${1:-60}
[ -f "$OUT" ] || echo "ts,worker,cell,step,steps_per_min,tunnel_MBps,farm_local,tk_local,farm_cluster,tk_cluster,a100" >> "$OUT"

tunnel_rate() {  # port -> MB/s of obs upstream over the last interval
  python3 - "$1" <<'PY2'
import subprocess, re, sys, json, time
port = sys.argv[1]
state = "/tmp/rd_tunrate.json"
def sample():
    out = subprocess.run(["ss","-tni"], capture_output=True, text=True).stdout
    total = 0; cur = None; send_bytes = None
    for ln in out.splitlines():
        if ln.startswith("ESTAB"):
            m = re.match(r'^ESTAB\s+\S+\s+\S+\s+(\S+)\s+(\S+)', ln)
            cur = m.groups() if m else None
            send_bytes = None
            continue
        if cur and send_bytes is None:
            m2 = re.search(r'bytes_sent:(\d+)', ln)
            if m2:
                send_bytes = int(m2.group(1))
                peer = cur[1]
                if peer.endswith(":" + port):
                    total += send_bytes
                cur = None
    return total
try:
    st = json.load(open(state))
except Exception:
    st = {}
prev = st.get(port)
now = sample(); now_t = time.time()
st[port] = now
json.dump(st, open(state, "w"))
# 60s cadence: rate = delta / elapsed
elapsed = max(1.0, now_t - float(st.get(port + "_t", now_t)))
st[port + "_t"] = now_t
json.dump(st, open(state, "w"))
if prev is None:
    print("0.00")
else:
    print(f"{max(0.0,(now-prev))/1e6/60.0:.2f}" if elapsed < 5 else f"{max(0.0,(now-prev))/1e6/elapsed:.2f}")
PY2
}

while true; do
  TS=$(date +%H:%M:%S)
  # local counts
  FL=$(find "$L/farm" -name episode.json 2>/dev/null | wc -l)
  TL=$(find "$L/takeover" -name best_of_3.json 2>/dev/null | wc -l)
  # cluster counts + a100 verdict (every 5 min via a stamp file)
  MIN=$(( 10#$(date +%M) % 5 ))
  if [ "$MIN" -eq 0 ] || [ ! -f /tmp/rd_cluster_stamp ] || [ $(( $(date +%s) - $(stat -c %Y /tmp/rd_cluster_stamp) )) -gt 300 ]; then
    CS=$(timeout 25 ssh -p 43905 -o ConnectTimeout=8 root@guangdong-b-is.cloud.infini-ai.com \
      "echo \$(find /mnt/public/hhx/Sim/farm -name episode.json 2>/dev/null | wc -l) \$(find /mnt/public/hhx/Sim/takeover -name best_of_3.json 2>/dev/null | wc -l)" 2>/dev/null)
    AH=$(timeout 25 ssh -p 41275 -o ConnectTimeout=8 root@113.56.214.18 'bash /mnt/public/hhx/timing_value_rd/ops/a100_health.sh -q' 2>/dev/null | tail -1)
    echo "$TS|${CS:-NA}|${AH:-NA}" > /tmp/rd_cluster_stamp
    CL_TS=$(cat /tmp/rd_cluster_stamp)
  else
    CL_TS=$(cat /tmp/rd_cluster_stamp)
  fi
  FC=$(echo "$CL_TS" | cut -d'|' -f2 | awk '{print $1}')
  TC=$(echo "$CL_TS" | cut -d'|' -f2 | awk '{print $2}')
  AH=$(echo "$CL_TS" | cut -d'|' -f3)
  FC=${FC:-NA}; TC=${TC:-NA}

  for LOG in /tmp/rd_cell_logs/stack_blocks_*.log /tmp/rd_cell_logs/insert_tubes_*.log; do
    [ -f "$LOG" ] || continue
    # only logs touched in the last 10 min
    [ $(( $(date +%s) - $(stat -c %Y "$LOG") )) -gt 600 ] && continue
    CELL=$(basename "$LOG" .log)
    STEP=$(tr '\r' '\n' < "$LOG" | sed 's/\x1b\[[0-9;]*m//g' | grep -aoE "env0 step: [0-9]+" | tail -1 | grep -oE "[0-9]+" | tail -1)
    STEP=${STEP:-0}
    ST1="$CELL"
    STATE=/tmp/rd_step_${CELL//\//_}
    PREV=$(cat "$STATE" 2>/dev/null | cut -d' ' -f1); PREVT=$(cat "$STATE" 2>/dev/null | cut -d' ' -f2)
    NOWT=$(date +%s); echo "$STEP $NOWT" > "$STATE"
    if [ -n "${PREV:-}" ] && [ -n "${PREVT:-}" ] && [ "$NOWT" -gt "$PREVT" ]; then
      SPM=$(python3 -c "print(f'{($STEP-$PREV)*60/($NOWT-$PREVT):.1f}')" 2>/dev/null)
    else
      SPM="NA"
    fi
    # worker port guess from *other* log? keep tunnel rate 0 here; global line carries it
    echo "$TS,$CELL,$CELL,$STEP,${SPM:-NA},0,$FL,$TL,$FC,$TC,$AH" >> "$OUT"
  done
  echo "$TS,GLOBAL,-,0,NA,$(tunnel_rate 7101),$FL,$TL,$FC,$TC,$AH" >> "$OUT"
  sleep "$INT"
done
