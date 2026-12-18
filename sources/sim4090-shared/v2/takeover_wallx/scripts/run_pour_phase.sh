#!/bin/bash
# pour phase: 2 clients on pour t05 (trim90) + 1 client on pour t0 (trim120); gpu3 left idle.
S=/mnt/public/hhx/Sim/v2/takeover_wallx/scripts
D=/mnt/public/hhx/Sim/v2/dagger_v1/wallx
M=/mnt/public/hhx/Sim/v2/takeover_wallx
MED=/mnt/public/hhx/Sim/rd_media_dagger/wallx
T05=$D/cells_pour_t05_trim90.txt
T0=$D/cells_pour_t0_trim120.txt
setsid nohup env RD_DAGGER_MEDIA=$MED bash $S/run_dagger_chain.sh 0 pour_liquid_into_cup 400 $T05 6027 $D > $M/logs/dagger_pour_g0.log 2>&1 < /dev/null &
sleep 3
setsid nohup env RD_DAGGER_MEDIA=$MED bash $S/run_dagger_chain.sh 1 pour_liquid_into_cup 400 $T05 6027 $D > $M/logs/dagger_pour_g1.log 2>&1 < /dev/null &
sleep 3
setsid nohup env RD_DAGGER_MEDIA=$MED WALLX_MAX_ATTEMPTS=2 bash $S/run_dagger_chain.sh 2 pour_liquid_into_cup 400 $T0 6027 $D > $M/logs/dagger_pour_g2.log 2>&1 < /dev/null &
echo "[pour] launched $(date)"
