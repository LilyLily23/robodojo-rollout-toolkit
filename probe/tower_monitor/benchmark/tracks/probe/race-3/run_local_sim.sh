#!/usr/bin/env bash
set -euo pipefail
umask 077
entry=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
bench=$(cd -- "$entry/../../.." && pwd -P)
stock="$bench/race3/pairs/tests/cluster-stock"
project=/media/star/Work/Sim
rd="$project/projects/RoboDojo"
sim_python=/home/star/miniconda3/envs/RoboDojo/bin/python
pi_python="$project/pi05_env/bin/python"
driver="$stock/farm_rollout_r1124.py"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export PYTHONPATH="$rd:$rd/XPolicyLab:$stock"
export PATH="$(dirname -- "$sim_python"):$PATH"

if [[ ${1:-} == --preflight ]]; then
    [[ $# == 1 ]]
    "$sim_python" -B "$entry/live_driver.py" --driver "$driver" --preflight
    CUDA_VISIBLE_DEVICES= "$sim_python" -B - <<'PY'
from importlib.util import find_spec
for name in ('isaacsim', 'isaaclab', 'obs_shrink', 'objstate', 'real_verdict'):
    module = find_spec(name)
    if module is None:
        raise RuntimeError(f'Missing local simulator module {name}')
    print(name, module.origin)
PY
    exit 0
fi

[[ $# -ge 8 ]]
[[ ${RACE3_LOCAL_SIM_SLOT_RELEASED:-} == 1 && ${CUDA_VISIBLE_DEVICES:-} == 0 ]]
deadline=${RACE3_LOCAL_SIM_END_UNIX:?Use the coordinated local slot deadline}
[[ $deadline =~ ^[0-9]+$ ]]
(( $(date +%s) < deadline ))
port=$1
out=$(realpath -m -- "$2")
plan=$(realpath -e -- "$3")
cell=$4
archive=$(realpath -e -- "$5")
anchor=$6
replan=$7
shift 7
[[ $port =~ ^[0-9]+$ && $out == "$entry/"* && ! -e $out ]]
[[ ${RACE3_LOCAL_SHADOW_STEPS:-} =~ ^[0-9]+(\ [0-9]+)*$ ]]
read -r -a shadow_steps <<<"$RACE3_LOCAL_SHADOW_STEPS"
read -r gpu_uuid gpu_id < <(nvidia-smi --id=0 --query-gpu=uuid,index --format=csv,noheader | tr -d ',')
[[ $gpu_uuid =~ ^GPU-[[:xdigit:]-]+$ && $gpu_id == 0 ]]
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json VK_DRIVER_FILES=/usr/share/vulkan/icd.d/nvidia_icd.json
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=N RD_OBS_SHRINK=1 RD_ROOT="$rd" RD_SCOPE_TRANSIENT=1
export SIM_PROJECT_ROOT="$project" SIM_DATA_ROOT="$project" PI05_PYTHON="$pi_python"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu_uuid" JAX_PLATFORMS=cuda RACE3_EXPLICIT_NOISE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=6 MKL_NUM_THREADS=1
export XLA_PYTHON_CLIENT_MEM_FRACTION=.32 RACE3_POLICY_CACHE="$out/.policy-cache"
mkdir -p -- "$out"/{kit,config,data,cache,tmp,xdg-runtime,omni-config,omni-logs,structured-logs,warp,nvidia}
export XDG_CACHE_HOME="$out/cache" XDG_CONFIG_HOME="$out/config" XDG_DATA_HOME="$out/data" XDG_RUNTIME_DIR="$out/xdg-runtime"
export TMPDIR="$out/tmp" WARP_CACHE_PATH="$out/warp" OMNI_CONFIG_PATH="$out/omni-config" __GL_SHADER_DISK_CACHE_PATH="$out/nvidia"
printf '[paths]\ndata_root = "%s"\ncache_root = "%s"\nlogs_root = "%s"\n' \
       "$out/data" "$out/cache" "$out/omni-logs" > "$out/omni-config/omniverse.toml"
if command -v vulkaninfo >/dev/null; then
    render=$(vulkaninfo --summary 2>"$out/vulkaninfo.log" | awk -v wanted="${gpu_uuid#GPU-}" '
        /^GPU[0-9]+:/ { slot=$1; sub(/^GPU/, "",slot); sub(/:$/, "",slot) }
        /deviceUUID/ && tolower($NF)==tolower(wanted) { print slot }')
else
    [[ $(nvidia-smi --query-gpu=uuid --format=csv,noheader) == "$gpu_uuid" && -r $VK_ICD_FILENAMES ]]
    render=0
fi
[[ $render =~ ^[0-9]+$ ]]
export RD_KIT_ARGS="--portable-root $out/kit --/structuredLog/logDirectory=$out/structured-logs --/renderer/activeGpu=$render --/physics/cudaDevice=0 --/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false --/renderer/multiGpu/maxGpuCount=1 --/rtx/multiGpu/enabled=false --/plugins/carb.tasking.plugin/threadCount=6 --/app/settings/persistent=false"
extra=()
if [[ -n ${RACE3_CANDIDATE_BUDGET:-} ]]; then
    extra+=(--candidate-budget "$RACE3_CANDIDATE_BUDGET")
fi

left=$((deadline-$(date +%s)))
(( left > 0 ))
timeout --signal=TERM --kill-after=10 "$left" bash "$entry/start_policy.sh" "$port" > "$out/policy.log" 2>&1 &
policy_pid=$!
trap 'kill "$policy_pid" 2>/dev/null || true; wait "$policy_pid" 2>/dev/null || true' EXIT
ready=0
for _ in $(seq 1 55); do
    if bash "$entry/start_policy.sh" ready "$port" > "$out/ready.last" 2>&1; then
        ready=1
        break
    fi
    kill -0 "$policy_pid" 2>/dev/null || break
    sleep 3
done
[[ $ready == 1 ]]
status=0
for mode in "$@"; do
    left=$((deadline-$(date +%s)))
    if (( left <= 0 )); then
        exit 124
    fi
    printf '%s starting %s\n' "$(TZ=Asia/Shanghai date -Iseconds)" "$mode"
    if ! timeout --signal=TERM --kill-after=10 "$left" "$sim_python" -Bu "$entry/live_driver.py" \
         --driver "$driver" --layout-splits "$bench/development/race-2/layout_splits.json" --plan "$plan" \
         --cell "$cell" --mode "$mode" --port "$port" --out "$out/$mode" --archive "$archive" \
         --anchor-chunk-start "$anchor" --replan-after "$replan" --shadow-steps "${shadow_steps[@]}" "${extra[@]}" \
         --code-gate "$entry/code-gate-v1.json" > "$out/$mode.log" 2>&1; then
        status=1
    fi
    kill -0 "$policy_pid" 2>/dev/null || break
done
exit "$status"
