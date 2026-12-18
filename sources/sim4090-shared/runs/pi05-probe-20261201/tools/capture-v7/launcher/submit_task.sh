#!/usr/bin/env bash
# Submit one validated task from the two-round probe production plan.
set -euo pipefail
umask 077
run=/shared/public/hehexie/Sim/runs/pi05-probe-20261201
launcher=${1:?Supply the immutable deployed program directory}
task=${2:?Supply a RoboDojo task}
shards=${3:?Supply a measured shard request}
parallelism=${4:?Supply an array concurrency limit}
memory_fraction=${5:-0.40}
canary=${6:-hidden-slurm-canary-v3}
python="$HOME/Projects/Sim/.venv-raw-20261201-sim62/bin/python"
[[ $launcher == "$run/tools/"* && -s $launcher/launcher/worker.sbatch && -x $python ]]
[[ $task != fold_clothes && $task =~ ^(build_tower|pour_liquid_into_cup|put_bottles_into_dustbin|stack_bowls|make_kong)$ ]]
[[ $canary =~ ^hidden-slurm-canary-v[0-9]+$ && $shards =~ ^(1[0-7])$ && $parallelism =~ ^[1-9][0-9]?$ ]]
read -r plan_hash _ < <(sha256sum "$run/plan.jsonl")
[[ $plan_hash == 1be4a4ccb1429ffbdd4b603e7cb2da37fcb04c275f7d19bae39e9dd13aa20931 ]]
mkdir -p "$run/submissions"
exec 8>"$run/submissions/$task.lock"
flock -n 8
if [[ -s $run/submissions/$task.jobid ]]; then
    printf 'Already submitted: %s ' "$task"
    awk 'NR==1' "$run/submissions/$task.jobid"
    exit
fi
indices=$(python3 -Bu - "$run" "$task" "$canary" <<'PY'
from pathlib import Path
import json, sys
root, task, canary = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
receipts = list((root / 'canaries' / canary / '.raw-sync/round-03/cells' / task).glob('selector*/layout*.json'))
assert any(json.loads(path.read_bytes())['files'] for path in receipts), f'No verified canary: {task}'
rows = list(map(json.loads, (root/'plan.jsonl').read_bytes().splitlines()))
indexes = [i for i, row in enumerate(rows) if row['task'] == task]
selected = [rows[i] for i in indexes]
assert {row['round'] for row in selected} == {'round-03', 'round-04'} and all(not row['canary'] for row in selected)
assert sum(len(row['cells']) for row in selected) == (390 if task == 'make_kong' else 330)
print(','.join(map(str, indexes)))
PY
)
job=$(sbatch --parsable --nodelist=node2,node3,node4,node5 --job-name="rd-probe2-${task:0:15}" \
             --gres="shard:$shards" --array="$indices%$parallelism" --time=03:40:00 \
             --output="$run/logs/production-%A_%a.out" "$launcher/launcher/worker.sbatch" "$launcher/launcher" \
             --run "$run" --plan "$run/plan.jsonl" --sim-python "$python" --verify-python "$python" \
             --verifier "$launcher/verify/probe_verify.py" --cell-timeout 1700 --pi05-memory-fraction "$memory_fraction")
printf '%s\n' "$job" > "$run/submissions/$task.jobid"
printf 'Submitted %s, Slurm %s, shard:%s, concurrency %s\n' "$task" "$job" "$shards" "$parallelism"
