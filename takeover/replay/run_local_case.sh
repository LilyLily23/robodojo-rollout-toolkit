#!/usr/bin/env bash
set -euo pipefail
umask 077
stage=/media/star/Work/Sim/.delivery-20261126-stage
repair="$stage/repair"
repo=/media/star/Work/Sim/projects/RoboDojo
prior=/media/star/Work/Sim/.rd-migration-20261125.8l1QTZ/wallx-b3.8m3bpn2x
workspace="$repair/local-validated"
cache="$repair/local-pour-probe"
key=${1:?Supply a verified replay source SHA-256}
profile=${2:?Supply the render profile}
anchor=${3:-recorded}
[[ $key =~ ^[a-f0-9]{64}$ && $profile =~ ^dlaa_after_restore(_motion)?(_earlier|_exact)?$ ]]
slot=${RD_LOCAL_REPLAY_SLOT:-main}
version=${RD_LOCAL_REPLAY_VERSION:-5}
[[ $version == 5 || $version == 6 ]]
runtime="$repair/runtime-v$version"
logs="$workspace/logs"
checks="$workspace/checks"
lockfile="$repair/local-proof-gpu.lock"
threads=5
if [[ $slot == recovery ]]; then
    cache="$workspace/recovery-kit"
    checks="$workspace/recovery-checks"
    lockfile="$repair/local-proof-recovery.lock"
    threads=3
    used=$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)
    free_ram=$(awk '$1=="MemAvailable:" {print $2}' /proc/meminfo)
    [[ $used =~ ^[0-9]+$ && $free_ram =~ ^[0-9]+$ ]] && ((used < 26000 && free_ram > 32*1024*1024))
else
    [[ $slot == main ]]
fi
exec 9>"$lockfile"
flock -n 9
mkdir -p -- "$logs" "$checks" "$workspace"/{eval,results,locks} "$cache"/{kit,config,data,cache}
exec 8>"$workspace/locks/$profile-$key.lock"
flock -n 8
python3 -B - "$stage" "$checks" "$key" "$anchor" <<'PY'
import json,sys
from pathlib import Path
stage, checks = map(Path,sys.argv[1:3]); key,anchor=sys.argv[3:]
entry=json.loads((stage/'repair/queue'/f'{key}.json').read_bytes())
case=next(json.loads(s) for s in (stage/'catalog/accepted.jsonl').read_text().splitlines() if s.startswith('{') and json.loads(s)['id']==key)
bundle=stage/'bundle'; source=bundle/case['source_relative_dir']
entry.update(traj=str(source/'traj.npz'),objstate=str(source/'objstate.npz'),npz=str(bundle/case['files']['suffix']['relative_dest']))
if anchor!='recorded':
    anchor=int(anchor)
    assert 0 < anchor <= entry['switch_step']
    entry['anchor_step']=anchor
(checks/f'declared-{key}.json').write_text(json.dumps(entry,indent=2)+'\n')
PY
IFS=$'\t' read -r id task limit selector surface outdir <<<"$(python3 -B "$runtime/replay_entry.py" "$checks/declared-$key.json" "$workspace" "$profile" "$checks")"
if [[ -f $outdir/rerender.json ]]; then
    printf 'Existing local replay %s\n' "$outdir"
    exit 0
fi
flags=()
if [[ $surface == 1 ]]; then
    flags=(--estimate-fluid-velocity --refresh-surface)
fi
export PATH="/home/star/miniconda3/envs/RoboDojo/bin:$PATH"
export RD_ROOT="$repo" PYTHONPATH="$runtime:$repo:$repo/XPolicyLab:$prior"
export RD_OBS_SHRINK=1 RD_TKO_CAPTURE=1 RD_TKO_GARMENT_MATCH=order RD_TKO_WARM_HIDE=0 RD_TKO_SKIP_DONE=0
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=N
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS=2
export XDG_CACHE_HOME="$cache/cache" XDG_CONFIG_HOME="$cache/config" XDG_DATA_HOME="$cache/data"
export RD_KIT_ARGS="--portable-root $cache/kit --/renderer/activeGpu=0 --/physics/cudaDevice=0 --/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false --/renderer/multiGpu/maxGpuCount=1 --/rtx/multiGpu/enabled=false --/app/asyncRendering=false --/app/settings/persistent=false"
export ROBODOJO_EVAL_ROOT="$workspace/eval/$profile-$key" ROBODOJO_RUN_ID="repair1126_local_${key:0:12}"
export RD_REPAIR_RENDER="$profile" RD_REPAIR_PROBE=1
export NO_PROXY="${NO_PROXY:+$NO_PROXY,}omniverse-content-production.s3.us-west-2.amazonaws.com"
export no_proxy="${no_proxy:+$no_proxy,}omniverse-content-production.s3.us-west-2.amazonaws.com"
log="$logs/$profile-$key-$(date +%Y%m%d-%H%M%S).log"
printf 'Local replay %s %s at anchor %s on %s slot\n' "$task" "$profile" "$anchor" "$slot"
timeout --kill-after=30s 2100s python -Bu "$runtime/repair_driver.py" --task "$task" --L "$limit" \
  --selector "$selector" --server 1 --mode restore --rerender --cells-file "$checks/$key.cells" \
  --rerender-manifest "$checks/$key.manifest" --out "$outdir/root" --headless --enable_cameras "${flags[@]}" >"$log" 2>&1
python3 -Bu "$runtime/replay_entry.py" --close "$outdir" "$outdir/root/$task/selector$selector" "$key"
