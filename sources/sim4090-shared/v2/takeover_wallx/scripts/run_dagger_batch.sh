#!/bin/bash
# WallX DAgger data batch: pi0.5 prefix + WallX expert takeover (0.5L or T=0).
# Usage: run_dagger_batch.sh <gpu> <task> <L> <cells_file> <server_port> <out_root>
set -uo pipefail
GPU=${1:?}; TASK=${2:?}; L=${3:?}; CELLS=${4:?}; SRV=${5:?}; OUT=${6:?}
BASE=/mnt/public/cwy/robodojo-x1pro
ROOT=/mnt/public/hhx/Sim/projects/RoboDojo
SCR=/mnt/public/hhx/Sim/v2/takeover_wallx/scripts
MEDIA=${RD_DAGGER_MEDIA:-/mnt/public/hhx/Sim/rd_media_dagger/wallx}
A100="root@113.56.214.18"; A100_PORT=41275

# --- one-line tunnel self-heal (Lead request): recreate if missing ---
ensure_tunnel() {
  local port=$1
  if ss -ltn 2>/dev/null | grep -q ":${port} "; then echo "[tunnel] :$port alive"; return 0; fi
  echo "[tunnel] :$port missing -> recreate"
  setsid nohup ssh -N -L ${port}:127.0.0.1:${port} -o ServerAliveInterval=30 -o ServerAliveCountMax=6 -o ExitOnForwardFailure=yes -o ConnectTimeout=15 -p ${A100_PORT} ${A100} > /tmp/tunnel_${port}.log 2>&1 < /dev/null &
  for i in $(seq 1 20); do sleep 1; ss -ltn 2>/dev/null | grep -q ":${port} " && { echo "[tunnel] :$port recreated"; return 0; }; done
  echo "[tunnel] FAILED :$port (see /tmp/tunnel_${port}.log)" >&2; return 1
}
ensure_tunnel "$SRV" || exit 1
mkdir -p "$OUT" "$MEDIA"

export RD_ROOT=$ROOT
export HOME=/tmp/rd_wallx_home_gpu${GPU}; mkdir -p "$HOME"
export XDG_CACHE_HOME=$HOME/.cache XDG_CONFIG_HOME=$HOME/.config XDG_DATA_HOME=$HOME/.local/share
export RD_KIT_ARGS="--/renderer/activeGpu=${GPU} --/physics/cudaDevice=0 --/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false --/renderer/multiGpu/maxGpuCount=1 --/rtx/multiGpu/enabled=false --/app/asyncRendering=false --/app/settings/persistent=false"
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json
export LD_LIBRARY_PATH=$BASE/sysroot/usr/lib/x86_64-linux-gnu
export OMP_NUM_THREADS=8
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=YES
export CUDA_VISIBLE_DEVICES=$GPU
export PYTHONPATH=$ROOT:$ROOT/XPolicyLab:$SCR
export RD_MEDIA_ROOT=$MEDIA
export RD_OBS_SHRINK=1
export ROBODOJO_RUN_ID=dagger_${TASK}_$(date +%Y%m%d_%H%M%S)
export ROBODOJO_MAX_BASH_RETRIES=1
cd "${RD_WORKDIR:-$SCR}" || exit 1
echo "[dagger] task=$TASK gpu=$GPU server=$SRV L=$L cells=$CELLS out=$OUT start $(date)"
exec "$BASE/env/bin/python" -u "$SCR/takeover_wallx.py" \
  --task "$TASK" --L "$L" --cells-file "$CELLS" --server "$SRV" \
  --out "$OUT" --headless --enable_cameras --claim ${TKO_EXTRA_ARGS:-}
