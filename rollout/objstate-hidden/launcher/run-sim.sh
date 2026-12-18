#!/usr/bin/env bash
set -euo pipefail
umask 077

python=${1:?Supply the simulation Python interpreter}
state=${2:?Supply a private simulator state directory}
shift 2
suite=${RAW_SIM_ROOT:?Supply the Sim project root}
launcher="$suite/runtime/sim"
host=$(hostname -s)
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID

if [[ ${RD_PROBE_WORKSTATION:-0} == 1 ]]; then
    [[ $suite == /media/star/Work/Sim && $host != dev && -z ${SLURM_JOB_ID:-} && $CUDA_VISIBLE_DEVICES == 0 ]]
    uuid=$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)
    render_gpu=0
elif [[ -n ${RAW_DEV_GPU:-} ]]; then
    [[ $host == dev && -z ${SLURM_JOB_ID:-} && $RAW_DEV_GPU =~ ^[0-9]+$ ]]
    CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$RAW_DEV_GPU" --query-gpu=uuid --format=csv,noheader)
    export CUDA_VISIBLE_DEVICES
else
    [[ -n ${SLURM_JOB_ID:-} && -n ${CUDA_VISIBLE_DEVICES:-} && $CUDA_VISIBLE_DEVICES != *,* ]]
fi
if [[ ${RD_PROBE_WORKSTATION:-0} != 1 ]]; then
    uuid=$(PYTHONPATH= "$python" -B "$launcher/cuda_uuid.py")
    render_gpu=$(vulkaninfo --summary 2>"$state/vulkaninfo.log" | awk -v wanted="${uuid#GPU-}" '
    /^GPU[0-9]+:/ { number=$1; sub(/^GPU/, "", number); sub(/:$/, "", number) }
    /deviceUUID/ && tolower($NF) == tolower(wanted) { print number }
')
fi
[[ $uuid =~ ^GPU-[[:xdigit:]-]+$ && $render_gpu =~ ^[0-9]+$ ]]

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

version=$(PYTHONPATH= "$python" -B -c 'from importlib.metadata import version; print(version("isaacsim"))')
kit_args="--portable-root $state/kit --/structuredLog/logDirectory=$state/structured-logs --/renderer/activeGpu=$render_gpu --/physics/cudaDevice=0 --/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false --/renderer/multiGpu/maxGpuCount=1 --/rtx/multiGpu/enabled=false --/plugins/carb.tasking.plugin/threadCount=$OMP_NUM_THREADS --/app/settings/persistent=false"
case $version in
    6.*) ;;
    5.1.*)
        [[ -n ${RAW_DEV_GPU:-} || ${RD_PROBE_WORKSTATION:-0} == 1 ]] || { printf 'Isaac Sim 6.x is required on current Slurm compute nodes\n' >&2; exit 2; }
        if [[ -d $launcher/kit-extensions ]]; then
            kit_args="$kit_args --ext-folder $launcher/kit-extensions"
        fi
        ;;
    *) printf 'Unverified Isaac Sim version: %s\n' "$version" >&2; exit 2 ;;
esac
export SIM_KIT_ARGS="$kit_args" RD_KIT_ARGS="$kit_args"
printf 'Simulation host=%s CUDA=%s GPU=%s Vulkan=%s IsaacSim=%s\n' "$host" "$CUDA_VISIBLE_DEVICES" "$uuid" "$render_gpu" "$version"
exec "$python" -Bu "$@"
