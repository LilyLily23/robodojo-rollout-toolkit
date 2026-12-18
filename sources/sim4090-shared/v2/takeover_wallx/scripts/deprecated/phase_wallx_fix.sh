#!/bin/bash
# wallx_fix: re-run the fold cells whose media is broken (a1-only, 3 clients, staggered 8s).
# Shared-layer fixes in place: eval_env run_id includes pid (no EBUSY) + ffmpeg finalize timeout -> video_failed marker.
S=/mnt/public/hhx/Sim/v2/takeover_wallx/scripts
D=/mnt/public/hhx/Sim/v2/dagger_v1
M=/mnt/public/hhx/Sim/v2/takeover_wallx
MED=/mnt/public/hhx/Sim/rd_media_dagger/wallx_fix
CELLS=$D/wallx/cells_fold_t05_fix40.txt
export ROBODOJO_VIDEO_FINALIZE_TIMEOUT=120
for g in 0 1 2; do
  setsid nohup env RD_DAGGER_MEDIA=$MED WALLX_MAX_ATTEMPTS=1 HOME=/tmp/rd_wallx_home_gpu$g \
    bash $S/run_dagger_chain.sh $g fold_clothes 500 $CELLS 6020 $D/wallx_fix \
    > $M/logs/dagger_wallx_fix_g$g.log 2>&1 < /dev/null &
  echo "[wallx_fix] gpu$g launched $(date +%H:%M:%S)"
  sleep 8
done
