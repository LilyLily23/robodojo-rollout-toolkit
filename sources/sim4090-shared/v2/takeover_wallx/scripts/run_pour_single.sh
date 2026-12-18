#!/bin/bash
S=/mnt/public/hhx/Sim/v2/takeover_wallx/scripts
D=/mnt/public/hhx/Sim/v2/dagger_v1/wallx
M=/mnt/public/hhx/Sim/v2/takeover_wallx
MED=/mnt/public/hhx/Sim/rd_media_dagger/wallx
GPU=$1
env RD_DAGGER_MEDIA=$MED WALLX_MAX_ATTEMPTS=3 bash $S/run_dagger_chain.sh "$GPU" pour_liquid_into_cup 400 $D/cells_pour_t05_trim40.txt 6027 $D >> $M/logs/dagger_pour_single_g${GPU}.log 2>&1
