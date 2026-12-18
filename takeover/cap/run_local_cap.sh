#!/usr/bin/env bash
set -euo pipefail
umask 077
ulimit -c 0

repair=/media/star/Work/Sim/.delivery-20261126-stage/repair
cap="$repair/cap-replay"
proof="$cap/local-proof"
repo=/media/star/Work/Sim/projects/RoboDojo
version=${CAP_LOCAL_VERSION:-1}
[[ $version =~ ^[1-9][0-9]*$ ]]
runtime="$cap/runtime-v$version"
case=${1:?Provide one frozen CAP case}
[[ $case =~ ^clean[12]_[a-z_]+_s[0-9]+_l[0-9]+$ ]]
entry="$proof/input/$case.json"
if [[ -s $proof/input/$case-v$version.json ]]; then entry="$proof/input/$case-v$version.json"; fi
if [[ $version == 1 ]]; then
    results="$proof/results"
else
    results="$proof/results-v$version"
fi
out="$results/$case"
[[ -s $entry && -s $runtime/cap_replay.py && $(realpath -m -- "$out") == "$out" ]]
exec 9>"$repair/local-proof-recovery.lock"
flock -n 9
if [[ -s $out/receipt.json ]]; then
    exec python3 -Bu "$cap/cap_verify_receipt.py" "$entry" "$out"
fi
[[ ! -e $out ]]
used=$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)
available=$(awk '$1=="MemAvailable:" {print $2}' /proc/meminfo)
[[ $used =~ ^[0-9]+$ && $available =~ ^[0-9]+$ ]]
if ((used > 26000 || available < 32*1024*1024)); then
    printf 'Local CAP replay deferred. Waiting for its Slurm allocation.\n'
    exit 0
fi

cache="$proof/kit-state"
mkdir -p -- "$proof/logs" "$cache"/{kit,config,data,cache}
export PATH="/home/star/miniconda3/envs/RoboDojo/bin:$PATH"
export PYTHONPATH="$runtime:$repo:$repo/XPolicyLab"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 PXR_WORK_THREAD_LIMIT=3
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=N
export XDG_CONFIG_HOME="$cache/config" XDG_DATA_HOME="$cache/data" XDG_CACHE_HOME="$cache/cache"
export RD_KIT_ARGS="--portable-root $cache/kit --/renderer/activeGpu=0 --/physics/cudaDevice=0 --/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false --/renderer/multiGpu/maxGpuCount=1 --/rtx/multiGpu/enabled=false --/app/asyncRendering=false --/app/settings/persistent=false"
export RD_ROOT="$repo" RD_OBS_SHRINK=1 RD_TKO_CAPTURE=1 RD_TKO_GARMENT_MATCH=strip RD_TKO_WARM_HIDE=0
export RD_REPAIR_RENDER=dlaa_after_restore RD_REPAIR_PROBE=0
export ROBODOJO_RUN_ID="cap1126_local_${case}_$$"
export NO_PROXY="${NO_PROXY:+$NO_PROXY,}omniverse-content-production.s3.us-west-2.amazonaws.com"
export no_proxy="${no_proxy:+$no_proxy,}omniverse-content-production.s3.us-west-2.amazonaws.com"
log="$proof/logs/$case-v$version-$(date +%Y%m%d-%H%M%S).log"
printf 'CAP local replay %s, log %s\n' "$case" "$log"
nice -n 12 timeout --kill-after=30s 3600s python -Bu "$runtime/cap_replay.py" \
    --entry "$entry" --out "$out" --rd-root "$repo" --runtime "$runtime" --headless --enable_cameras >"$log" 2>&1
python -Bu "$cap/cap_verify_receipt.py" "$entry" "$out"
action=$(python -Bu - "$entry" <<'PY'
import json
from pathlib import Path
import sys
print(json.loads(Path(sys.argv[1]).read_bytes())['actions'])
PY
)
review="$proof/$case-review.json"
if [[ $version != 1 ]]; then review="$proof/$case-v$version-review.json"; fi
PYTHONPATH="$repair" python -Bu "$cap/cap_review.py" "$entry" "$out" "$action" >"$review"
