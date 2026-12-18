#!/usr/bin/env bash
set -euo pipefail
umask 077
runtime=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$runtime/../.." && pwd)
host=$(hostname -s)
python=$root/.venv-sim/bin/python
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
unset PYTHONPATH
if [[ -n ${SIM_PYTHONPATH:-} ]]; then
    export PYTHONPATH="$SIM_PYTHONPATH"
fi

if [[ ${1:-} == --dev-gpu ]]; then
    if [[ $host != dev || ! ${2:-} =~ ^[0-9]+$ ]]; then
        printf 'Usage on dev: %s --dev-gpu GPU script.py [args...]\n' "$0" >&2
        exit 2
    fi
    device=$2
    shift 2
    uuid=$(nvidia-smi -i "$device" --query-gpu=uuid --format=csv,noheader)
    export CUDA_VISIBLE_DEVICES="$uuid"
    allocation="physical=$device"
elif [[ -n ${SLURM_JOB_ID:-} && -n ${CUDA_VISIBLE_DEVICES:-} && $CUDA_VISIBLE_DEVICES != *,* ]]; then
    uuid=$(PYTHONPATH= "$python" -B "$runtime/cuda_uuid.py")
    allocation="job=$SLURM_JOB_ID"
else
    printf 'Specify --dev-gpu GPU on dev or request one GPU in Slurm.\n' >&2
    exit 2
fi
if [[ $# -eq 0 || ! $uuid =~ ^GPU-[[:xdigit:]-]+$ ]]; then
    printf 'Supply a Python entry point and one matching CUDA device.\n' >&2
    exit 2
fi

gpu_state=${SIM_STATE_ROOT:-$runtime/state}/$host/$uuid
state=$gpu_state/dev
if [[ -n ${SLURM_JOB_ID:-} ]]; then
    state=$gpu_state/job-$SLURM_JOB_ID/step-${SLURM_STEP_ID:-batch}/task-${SLURM_LOCALID:-0}
fi
mkdir -p "$gpu_state/cache"/{warp,cuda,nvidia,torch-extensions}
mkdir -p "$state"/{cache,config,data,xdg-runtime,kit,omni-config,omni-logs,structured-logs,tmp}

export XDG_CACHE_HOME="$state/cache" XDG_CONFIG_HOME="$state/config" XDG_DATA_HOME="$state/data"
export XDG_RUNTIME_DIR="$state/xdg-runtime" TMPDIR="$state/tmp"
export PYTHONPYCACHEPREFIX="$state/cache/pycache"
export WARP_CACHE_PATH="$gpu_state/cache/warp" CUDA_CACHE_PATH="$gpu_state/cache/cuda"
export TORCH_EXTENSIONS_DIR="$gpu_state/cache/torch-extensions" __GL_SHADER_DISK_CACHE_PATH="$gpu_state/cache/nvidia"
export OMNI_CONFIG_PATH="$state/omni-config"
printf '[paths]\ndata_root = "%s"\ncache_root = "%s"\nlogs_root = "%s"\n' \
    "$state/data" "$state/cache" "$state/omni-logs" >"$OMNI_CONFIG_PATH/omniverse.toml"
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
export VK_DRIVER_FILES="$VK_ICD_FILENAMES"
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=N
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-4}}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS" MKL_NUM_THREADS="$OMP_NUM_THREADS" PXR_WORK_THREAD_LIMIT="$OMP_NUM_THREADS"
export RD_ROOT="${RD_ROOT:-$root/projects/RoboDojo}"

render_gpu=$(vulkaninfo --summary 2>"$state/vulkaninfo-stderr.log" | awk -v wanted="${uuid#GPU-}" '''
    /^GPU[0-9]+:/ { number=$1; sub(/^GPU/, "", number); sub(/:$/, "", number) }
    /deviceUUID/ && tolower($NF) == tolower(wanted) { print number }
''')
if [[ ! $render_gpu =~ ^[0-9]+$ ]]; then
    printf 'Unable to map %s to a Vulkan device. See %s/vulkaninfo-stderr.log\n' "$uuid" "$state" >&2
    exit 3
fi
printf 'GPU host=%s %s cuda=%s uuid=%s render=%s\n' "$host" "$allocation" "$CUDA_VISIBLE_DEVICES" "$uuid" "$render_gpu"

export SIM_KIT_ARGS="--portable-root $state/kit --/structuredLog/logDirectory=$state/structured-logs --/renderer/activeGpu=$render_gpu --/physics/cudaDevice=0 --/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false --/renderer/multiGpu/maxGpuCount=1 --/rtx/multiGpu/enabled=false --/plugins/carb.tasking.plugin/threadCount=$OMP_NUM_THREADS --/app/settings/persistent=false"
if [[ -d $runtime/kit-extensions ]]; then
    export SIM_KIT_ARGS="$SIM_KIT_ARGS --ext-folder $runtime/kit-extensions"
fi
export RD_KIT_ARGS="${RD_KIT_ARGS:+$RD_KIT_ARGS }$SIM_KIT_ARGS"
exec "$python" -Bu "$@"
