#!/usr/bin/env bash
# Audit a quiescent 4090 campaign and publish only the complete supplement.
set -euo pipefail
umask 077
runtime=/shared/public/hehexie/Sim/runs/pi05-dense-replay-20261216
raw=/shared/public/hehexie/Sim/runs/pi05-probe-20261201/raw
final=/shared/public/hehexie/Sim/delivery_20261201/dense_replay_r3r4
python="$HOME/Projects/Sim/.venv-pi05/bin/python"
[[ -O $runtime && $(stat -c %a -- "$runtime") == 700 && $(realpath -e -- "$runtime") == "$runtime" ]]
exec 8>"$runtime/finalize.lock"
flock -n 8
[[ ! -e $final && ! -L $final ]]
"$python" -Bu "$runtime/progress.py" "$runtime" --final "$final" > "$runtime/prepublish-status.json"
"$python" -Bu - "$runtime/prepublish-status.json" <<'PY'
import json
import sys
from pathlib import Path

status = json.loads(Path(sys.argv[1]).read_bytes())
assert not status['published'] and not status['missing_by_shard'] and not status['temporary_episodes'], status
assert sum(row['completed_episodes'] for row in status['rounds'].values()) == 2040
assert sum(row['completed_points'] for row in status['rounds'].values()) == 112195
PY
install -m 600 -- "$runtime/README.md" "$runtime/staging/README.md"
install -m 600 -- "$runtime/cluster-canary-audit.json" "$runtime/staging/canary-audit.json"
if [[ -n ${TMPDIR:-} ]]; then
    [[ -d $TMPDIR ]]
fi
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
"$python" -Bu "$runtime/check_arrays.py" --root "$runtime/staging" --plan "$runtime/replay_plan.jsonl" \
    --workers 8 --deep | tee "$runtime/semantic-audit.json"
"$python" -Bu "$runtime/publish_dense.py" --raw-root "$raw" --plan "$runtime/replay_plan.jsonl" \
    --staging-root "$runtime/staging" --final "$final" --hash-workers 8 --allow-cooperative-rename \
    | tee "$runtime/publish-audit.pending.json"
"$python" -Bu - "$runtime" "$final" <<'PY'
import json
import sys
from hashlib import sha256
from pathlib import Path

runtime, final = map(Path, sys.argv[1:])
result = runtime / 'publish-audit.pending.json'
report = json.loads(result.read_bytes())
assert report['path'] == str(final) and report['mode'] == '0777'
assert report['totals']['episodes'] == 2040 and report['totals']['added_queries'] == 112195
assert sha256((final/'manifest.json').read_bytes()).hexdigest() == report['manifest_sha256']
assert sha256((final/'SHA256SUMS').read_bytes()).hexdigest() == report['sha256sums_sha256']
destination = runtime/'publish-audit.json'
assert result.resolve(strict=True) == result and destination.resolve() == destination and not destination.exists()
result.rename(destination)
PY
