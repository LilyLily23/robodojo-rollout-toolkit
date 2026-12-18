#!/bin/bash
GPU=$1
ST=/mnt/public/hhx/Sim/v2/takeover_wallx/scripts/objstate_selftest
for E in 0 3; do
  bash $ST/run_takeover_selftest.sh $GPU $E "mk0_e$E" 2>&1 | grep -vE "^\[farm\]"
done
echo "== ALL DONE $(hostname) =="
