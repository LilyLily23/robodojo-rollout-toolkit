#!/usr/bin/env bash
set -euo pipefail
umask 077
entry=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
pi05_python=/media/star/Work/Sim/pi05_env/bin/python
plan="$entry/mechanisms-plan.json"

case ${1:-} in
    --preflight)
        [[ $# == 1 ]]
        bash "$entry/run_local_sim.sh" --preflight
        ;;
    *)
        [[ $# -ge 1 && $# -le 3 && $1 =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]]
        [[ ${RACE3_LOCAL_SIM_SLOT_RELEASED:-} == 1 && ${CUDA_VISIBLE_DEVICES:-} == 0 ]]
        [[ ${RACE3_LOCAL_SIM_END_UNIX:?Missing coordinated GPU deadline} =~ ^[0-9]+$ ]]
        ;;
esac

readarray -t cases < <("$pi05_python" -B - "$plan" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

plan = json.loads(Path(sys.argv[1]).read_text())
for case in plan['cells']:
    source = Path(case['source'])
    for name in ('acceptance.json', 'episode.json', 'objstate.npz', 'traj.npz', 'record/chunks.npz'):
        assert (source/name).is_file(), f'Missing archive member {name}'
    receipt = json.loads((source/'acceptance.json').read_text())
    assert case['source_traj_sha256'] == receipt['files']['traj.npz']['sha256']
    for name in ('episode.json', 'objstate.npz', 'traj.npz', 'record/chunks.npz'):
        assert hashlib.sha256((source/name).read_bytes()).hexdigest() == receipt['files'][name]['sha256']
    assert all(case[key] == receipt[key] for key in ('selector','layout','steps','policy_seed','verdict'))
    print(source)
PY
)
[[ ${#cases[@]} == 2 ]]
if [[ $1 == --preflight ]]; then
    printf '%s\n' "Matched source acceptances for both pair cases."
    exit 0
fi

name=$1
shift
if [[ $# == 0 ]]; then
    set -- contact recovery
fi
export RACE3_REPLAY_STOCK_NOISE=1 RACE3_BRANCH_STOCK_NOISE=1
status=0
for case in "$@"; do
    deadline=$RACE3_LOCAL_SIM_END_UNIX
    remaining=$((deadline-$(date +%s)))
    if (( remaining <= 0 )); then
        printf 'The coordinated slot ended before starting %s.\n' "$case" >&2
        status=1
        break
    fi
    case $case in
        contact)
            cell=0
            selector=0
            layout=11
            anchor=500
            repl=540
            port=26741
            steps='538 540 541 545 570 574 577 578 579 581 595'
            cap=1050
            ;;
        recovery)
            cell=1
            selector=1
            layout=44
            anchor=200
            repl=237
            port=26742
            steps='215 225 235 237 238 239 241 249 253 265'
            cap=1050
            ;;
        *) exit 2 ;;
    esac
    out="$entry/$name-$case"
    if ! RACE3_LOCAL_SHADOW_STEPS="$steps" RACE3_CANDIDATE_BUDGET="$cap" \
        bash "$entry/run_local_sim.sh" "$port" "$out" "$plan" "$cell" "${cases[$cell]}" "$anchor" "$repl" archive-replay archive-replan; then
        printf 'Simulator exit was incomplete for %s. Inspect the two branch receipts.\n' "$case" >&2
        status=1
    fi
    if ! CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 "$pi05_python" -B "$entry/audit_anchor.py" \
        --root "$out" --plan "$plan" --cell "$cell" --output "$out/paired-audit.json"; then
        status=1
    fi
    scene="build_tower/selector$selector/layout$layout"
    replay="$out/archive-replay/$scene"
    drive="$out/archive-replan/$scene"
    finished=()
    for branch in "$replay" "$drive"; do
        if [[ -s $branch/live-audit.json ]]; then
            finished+=("$branch")
        fi
    done
    if (( ${#finished[@]} )); then
        if ! CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 "$pi05_python" -B "$entry/audit_mechanism_motion.py" \
            --plan "$plan" --cell "$cell" --branches "${finished[@]}" --output "$out/mechanism-motion.json"; then
            status=1
        fi
    fi
    if [[ -s $replay/live-audit.json && -s $drive/live-audit.json ]]; then
        if ! CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 "$pi05_python" -B "$entry/audit_same_noise_pair.py" --shadow-run "$replay" \
            --execution-run "$drive" --q "$repl" --output "$out/same-noise-pair.json"; then
            status=1
        fi
    fi
done
exit "$status"
