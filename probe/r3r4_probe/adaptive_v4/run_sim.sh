#!/usr/bin/env bash
set -euo pipefail
umask 077

python=${1:?Supply the simulation Python interpreter}
state=${2:?Supply a private simulator state directory}
shift 2
uuid=${CUDA_VISIBLE_DEVICES:?Select exactly one GPU by UUID}
[[ $uuid =~ ^GPU-[[:xdigit:]-]+$ ]]
mkdir -p "$state"
render_gpu=$(vulkaninfo --summary 2>"$state/vulkaninfo.log" | awk -v wanted="${uuid#GPU-}" '
/^GPU[0-9]+:/ { number=$1; sub(/^GPU/, "", number); sub(/:$/, "", number) }
/deviceUUID/ && tolower($NF) == tolower(wanted) { print number }
')
[[ $render_gpu =~ ^[0-9]+$ ]]
mkdir -p "$state"/{cache,config,data,xdg-runtime,kit,omni-config,omni-logs,structured-logs,tmp}
export XDG_CACHE_HOME="$state/cache" XDG_CONFIG_HOME="$state/config" XDG_DATA_HOME="$state/data"
export XDG_RUNTIME_DIR="$state/xdg-runtime" TMPDIR="$state/tmp"
export PYTHONPYCACHEPREFIX="$state/cache/pycache"
export WARP_CACHE_PATH="$state/cache/warp" CUDA_CACHE_PATH="$state/cache/cuda"
export TORCH_EXTENSIONS_DIR="$state/cache/torch-extensions" __GL_SHADER_DISK_CACHE_PATH="$state/cache/nvidia"
export OMNI_CONFIG_PATH="$state/omni-config"
printf '[paths]\ndata_root = "%s"\ncache_root = "%s"\nlogs_root = "%s"\n' \
    "$state/data" "$state/cache" "$state/omni-logs" >"$OMNI_CONFIG_PATH/omniverse.toml"
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
export VK_DRIVER_FILES="$VK_ICD_FILENAMES"
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=N
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS" MKL_NUM_THREADS="$OMP_NUM_THREADS" PXR_WORK_THREAD_LIMIT="$OMP_NUM_THREADS"
export PYTHONPATH="$RD_ROOT:$RD_ROOT/XPolicyLab:$(dirname -- "$1")"

kit_args="--portable-root $state/kit --/structuredLog/logDirectory=$state/structured-logs --/renderer/activeGpu=$render_gpu --/physics/cudaDevice=0 --/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false --/renderer/multiGpu/maxGpuCount=1 --/rtx/multiGpu/enabled=false --/plugins/carb.tasking.plugin/threadCount=$OMP_NUM_THREADS --/app/settings/persistent=false"
export SIM_KIT_ARGS="$kit_args" RD_KIT_ARGS="$kit_args" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
printf 'V4 simulation GPU=%s Vulkan=%s\n' "$uuid" "$render_gpu"
exec "$python" -Bu "$@"
