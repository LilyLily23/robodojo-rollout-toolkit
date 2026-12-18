#!/bin/bash
# run_worker_vpp2bt.sh <gpu> <port> <task> <L_task> <cells_file> <out_route>
# build_tower VPP2 worker. Byte-for-byte the make_kong launcher except:
#   * driver takeover_restore_bt.py  <- deliberately NOT named *vpp2.py* so that the
#     make_kong supervisor's `pgrep -f takeover_restore_vpp2.py` cannot see it
#     (that supervisor only relaunches while it counts < 3 workers; if it saw ours
#     it would think the make_kong line is staffed and stop replacing dead workers)
#   * driver dir DRVBT (own copy), RUN_ID prefix vpp2bt
set -uo pipefail
GPU=${1:?gpu}; PORT=${2:?port}; TASK=${3:?task}; LTASK=${4:?L}
CELLS=${5:?cells}; OUTR=${6:?out_route}
MAXC=${7:-0}   # optional: 1 = single-cell smoke/proof run, 0 = whole cells file
BASE=/mnt/public/cwy/robodojo-x1pro
ROOT=/mnt/public/hhx/Sim/projects/RoboDojo
SCR=/mnt/public/hhx/Sim/v2/takeover_wallx/scripts
RST=/mnt/public/hhx/Sim/v2/takeover_restore
DRV=/mnt/public/hhx/Sim/v2/takeover_vpp2/bin
LOG=/mnt/public/hhx/Sim/v2/takeover_vpp2/logs
mkdir -p "$OUTR" "$LOG"
export RD_ROOT=$ROOT
export HOME=/tmp/rd_bt_g${GPU}; mkdir -p "$HOME/.cache" "$HOME/.config" "$HOME/.local/share"
export XDG_CACHE_HOME=$HOME/.cache XDG_CONFIG_HOME=$HOME/.config XDG_DATA_HOME=$HOME/.local/share
export RD_KIT_ARGS="--/renderer/activeGpu=${GPU} --/physics/cudaDevice=0 --/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false --/renderer/multiGpu/maxGpuCount=1 --/rtx/multiGpu/enabled=false --/app/asyncRendering=false --/app/settings/persistent=false"
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json
export LD_LIBRARY_PATH=$BASE/sysroot/usr/lib/x86_64-linux-gnu
export OMP_NUM_THREADS=8 OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=YES
export CUDA_VISIBLE_DEVICES=$GPU
export PYTHONPATH=$ROOT:$ROOT/XPolicyLab:$SCR:$RST/bin:$DRV
# transport: 2x downscale kept (A/B: 0.55 % mean / 4.2 % max action delta, infer unchanged)
export RD_OBS_SHRINK=${RD_OBS_SHRINK:-2}
export RD_MEDIA_ROOT=/tmp/rd_media_bt_g${GPU}
mkdir -p "$RD_MEDIA_ROOT"
export RD_TKO_SKIP_DONE=1
export RD_TKO_DEPLOY=XPolicyLab.policy.VPP2.deploy
export RD_TKO_EXPERT=VPP2
export ROBODOJO_RUN_ID=vpp2bt_g${GPU}_p${PORT}_$(date +%Y%m%d_%H%M%S)_$$
export RD_TASK=$TASK RD_L=$LTASK
EXTRA=(); [ "$MAXC" -gt 0 ] && EXTRA=(--max-cells "$MAXC")
echo "[vpp2bt-worker $(date -Is)] START gpu=$GPU port=$PORT task=$TASK L=$LTASK cells=$CELLS out=$OUTR shrink=$RD_OBS_SHRINK max_cells=$MAXC"
exec "$BASE/env/bin/python" -u "$DRV/takeover_restore_bt.py" \
    --L "$LTASK" --task "$TASK" --cells-file "$CELLS" --server "$PORT" \
    --out "$OUTR" --headless --enable_cameras --claim "${EXTRA[@]}"
