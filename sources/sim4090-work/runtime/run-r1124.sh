#!/usr/bin/env bash
set -euo pipefail

runtime=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
project=$(cd -- "$runtime/.." && pwd -P)
data=${SIM_DATA_ROOT:-/shared/public/hehexie/Sim}
sim_args=()
if [[ ${1:-} == --dev-gpu ]]; then
    sim_args=(--dev-gpu "${2:?Supply the dev GPU index}")
    shift 2
fi

mode=${1:-help}
case "$mode" in
    help|-h|--help)
        printf 'Usage: %s [--dev-gpu GPU] {farm|takeover|rerender} [driver arguments]\n' "$0"
        printf '       %s cells FARM_ROOT OUTPUT_DIR [--passes clean1,clean2]\n' "$0"
        printf 'In Slurm, run the same driver without --dev-gpu, with one assigned GPU.\n'
        exit 0
        ;;
esac
shift

export RD_ROOT=${RD_ROOT:-$project/projects/RoboDojo}
export RD_OBS_SHRINK=${RD_OBS_SHRINK:-1}
common_paths="$RD_ROOT:$RD_ROOT/XPolicyLab"
ops="$data/v2/farm_r1124/ops"
objstate="$data/v2/takeover_wallx/scripts"
restore="$data/v2/takeover_restore/bin"
fixed="$data/v2/_verdict_eval/fixed"

case "$mode" in
    farm)
        driver="$ops/farm_rollout_r1124.py"
        export SIM_PYTHONPATH="$common_paths:$ops"
        mode_args=(--objstate --objstate-every 1)
        ;;
    cells)
        export RD_DELIVERY_REF="$data/delivery_20261118/takeover_cells.tsv"
        exec "$project/.venv-sim/bin/python" "$runtime/mk-tko-cells.py" "$@"
        ;;
    takeover)
        driver="$ops/tko/takeover_restore_r1124.py"
        export SIM_PYTHONPATH="$common_paths:$objstate:$restore:$ops/tko"
        export RD_TKO_CAPTURE=${RD_TKO_CAPTURE:-1}
        export RD_TKO_CAPTURE_CHECK4=${RD_TKO_CAPTURE_CHECK4:-1}
        export RD_TKO_GARMENT_MATCH=${RD_TKO_GARMENT_MATCH:-order}
        mode_args=(--mode restore --restore-max-lookback 16)
        ;;
    rerender)
        driver="$fixed/rerender_arm4.py"
        export SIM_PYTHONPATH="$fixed:$objstate:$common_paths:$restore"
        export RD_OBS_INTERVAL=${RD_OBS_INTERVAL:-1}
        export RD_TKO_GARMENT_MATCH=${RD_TKO_GARMENT_MATCH:-order}
        mode_args=(--mode restore --rerender --restore-max-lookback 16 --refresh-surface --estimate-fluid-velocity)
        ;;
    *)
        printf 'Unknown r1124 driver: %s\n' "$mode" >&2
        exit 2
        ;;
esac

if [[ ! -s $driver ]]; then
    printf 'Driver unavailable: %s\n' "$driver" >&2
    exit 2
fi

out=
driver_args=()
while (( $# )); do
    case "$1" in
        --out)
            out=${2:?Supply an output directory}
            shift 2
            continue
            ;;
        --out=*)
            out=${1#--out=}
            shift
            continue
            ;;
        --mode|--mode=*|--cells-file|--cells-file=*|--replay-traj|--replay-traj=*)
            printf 'The r1124 launcher uses the single-cell restore and capture pipeline: %s\n' "$1" >&2
            exit 2
            ;;
    esac
    driver_args+=("$1")
    shift
done
if [[ -z $out ]]; then
    runs=${SIM_RUNS_ROOT:-$data/runs/r1124}
    mkdir -p -- "$runs"
    out=$(mktemp -d -- "$runs/$mode.XXXXXXXX")
fi
out=$(realpath -m -- "$out")
printf 'r1124 output directory %s\n' "$out"
export ROBODOJO_EVAL_ROOT=${ROBODOJO_EVAL_ROOT:-$out/.robodojo-eval}
export ROBODOJO_RUN_ID=${ROBODOJO_RUN_ID:-r1124_${mode}_${SLURM_JOB_ID:-dev}_$(hostname -s)_$$}

exec "$runtime/sim/run.sh" "${sim_args[@]}" "$driver" \
    --headless --enable_cameras --out "$out" "${mode_args[@]}" "${driver_args[@]}"
