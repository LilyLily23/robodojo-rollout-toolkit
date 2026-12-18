#!/bin/bash
S=/mnt/public/hhx/Sim/v2/takeover_wallx/scripts
D=/mnt/public/hhx/Sim/v2/dagger_v1/wallx
D2=/mnt/public/hhx/Sim/v2/dagger_v1/wallx_src2
M=/mnt/public/hhx/Sim/v2/takeover_wallx
MED=/mnt/public/hhx/Sim/rd_media_dagger/wallx_src2
setsid nohup env RD_DAGGER_MEDIA=$MED WALLX_MAX_ATTEMPTS=3 bash $S/run_dagger_chain.sh 0 fold_clothes 500 $D/cells_src2_fix5.txt 6029 $D2 > $M/logs/dagger_src2_fix5.log 2>&1 < /dev/null &
echo "[fix5] launched $(date)"
