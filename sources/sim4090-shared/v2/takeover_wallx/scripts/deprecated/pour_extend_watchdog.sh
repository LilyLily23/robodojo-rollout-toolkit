#!/bin/bash
# Keep pour takeover clients going on the 90-cell queue until arm4 >= TARGET (20) or queue exhausted.
S=/mnt/public/hhx/Sim/v2/takeover_wallx/scripts
D=/mnt/public/hhx/Sim/v2/dagger_v1/wallx
M=/mnt/public/hhx/Sim/v2/takeover_wallx
MED=/mnt/public/hhx/Sim/rd_media_dagger/wallx
PY=/mnt/public/cwy/robodojo-x1pro/env/bin/python
CELLS=$D/cells_pour_t05_ext137.txt
TARGET=${TARGET:-20}
count() {
  $PY - <<"PYEOF"
import glob, json
print(sum(1 for b in glob.glob("/mnt/public/hhx/Sim/v2/dagger_v1/wallx/pour_liquid_into_cup/selector*/layout*/t0.5/best_of_3.json") if json.load(open(b)).get("success")))
PYEOF
}
echo "[pour-ext] started $(date) target=$TARGET"
while true; do
  c=$(count)
  if [ "$c" -ge "$TARGET" ]; then echo "[pour-ext] $(date) target reached arm4=$c"; break; fi
  pend=$($PY $S/cells_pending.py "$CELLS" pour_liquid_into_cup 0 $D | wc -l)
  if [ "$pend" -eq 0 ]; then echo "[pour-ext] $(date) queue exhausted arm4=$c"; break; fi
  for g in 0 1 2 3; do
    if ! pgrep -f "run_dagger_chain.sh $g pour_liquid_into_cup 400" > /dev/null; then
      echo "[pour-ext] $(date) relaunch gpu$g pending=$pend arm4=$c"
      setsid nohup env RD_DAGGER_MEDIA=$MED WALLX_MAX_ATTEMPTS=1 bash $S/run_dagger_chain.sh "$g" pour_liquid_into_cup 400 "$CELLS" 6027 $D > $M/logs/dagger_pour_ext_g${g}.log 2>&1 < /dev/null &
      sleep 6
    fi
  done
  sleep 180
done
