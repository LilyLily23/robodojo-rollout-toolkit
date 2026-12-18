#!/bin/bash
# When fold arm3 successes reach 100, flag marker and let watchdog move gpu3 client to t05.
PY=/mnt/public/cwy/robodojo-x1pro/env/bin/python
MARK=/tmp/wallx_arm3_done
LOG=/mnt/public/hhx/Sim/v2/takeover_wallx/logs/dagger_switcher.log
count() {
  $PY - <<"PYEOF"
import glob, json
n=0
for root in ("/mnt/public/hhx/Sim/v2/dagger_v1/wallx","/mnt/public/hhx/Sim/v2/dagger_v1/wallx_n2"):
    for b in glob.glob(root+"/fold_clothes/selector*/layout*/t0/best_of_3.json"):
        try:
            if json.load(open(b)).get("success"): n+=1
        except Exception: pass
print(n)
PYEOF
}
echo "[sw] started $(date)" >> $LOG
while true; do
  c=$(count)
  if [ "$c" -ge 100 ]; then
    if [ ! -f $MARK ]; then
      echo "[sw] $(date) arm3=$c >=100 -> switching gpu3 to t05" >> $LOG
      touch $MARK
      for p in $(ps -eo pid,args | awk "/run_dagger_chain.sh 3 fold_clothes/ && !/awk/ {print \$1}"); do kill -TERM $p 2>/dev/null; done
      sleep 2
      for p in $(ps -eo pid,args | awk "/cwy\/robodojo-x1pro\/env\/bin\/python/ && /takeover_wallx.py/ {print \$1}"); do
        e=$(tr "\0" "\n" < /proc/$p/environ 2>/dev/null | grep "^CUDA_VISIBLE_DEVICES=")
        case "$e" in CUDA_VISIBLE_DEVICES=3) kill -9 $p 2>/dev/null;; esac
      done
    fi
    break
  fi
  sleep 120
done
echo "[sw] done $(date) $MARK" >> $LOG
