#!/usr/bin/env bash
# Transfer completed workstation cells and publish rounds after the exact grids are complete.
set -euo pipefail
umask 077
base=/media/star/Work/Sim
work="$base/.delivery-20261201-stage/probe-2round"
local_run="$work/workstation/pi05-probe-20261201"
cluster=/shared/public/hehexie/Sim/runs/pi05-probe-20261201
remote_tool="$cluster/tools/capture-v6/verify/probe_verify.py"
local_tool="$work/verify/probe_verify.py"
remote=(ssh -T -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=10 -o ServerAliveInterval=12 -o ServerAliveCountMax=2 gpu)
opts=()
if [[ ${1:-} == --checksum && $# == 1 ]]; then
    opts=(--checksum)
else
    [[ $# == 0 ]]
fi
exec 9>"$work/dual-delivery.lock"
flock -n 9
python3 -Bu "$work/launcher/merge_workstation.py" send --local "$local_run"
status=$("${remote[@]}" "python3 -Bu '$cluster/tools/capture-v3/launcher/status.py' '$cluster' --slurm")
write_status() {
    python3 -Bu -c '
from pathlib import Path
from tempfile import NamedTemporaryFile
import json, sys
root = Path(sys.argv[1]).resolve(strict=True)
report = json.load(sys.stdin)
rounds = ["round-03", "round-04"]
published = [name for name in rounds if (root / f"{name}.published.json").is_file()]
report["published_rounds"] = published
report["sealed_rounds"] = sorted(set(report["sealed_rounds"]) | set(published))
destination = root / "latest-status.json"
if destination.resolve() != destination:
    raise ValueError(f"Unexpected status path {destination}")
with NamedTemporaryFile(dir=root, mode="w", prefix=".latest-status-", delete=False) as stream:
    json.dump(report, stream, sort_keys=True)
    stream.write("\n")
    temporary = Path(stream.name)
temporary.replace(destination)
' "$work" <<<"$status"
}
write_status
printf '%s\n' "$status"
mapfile -t ready < <(python3 -Bu -c '
import json, sys
print(*(name for name, tasks in json.load(sys.stdin)["rounds"].items()
        if len(tasks) == 6 and sum(task.get("complete",0) for task in tasks.values()) == 1020), sep="\n")
' <<<"$status")
for round_name in "${ready[@]}"; do
    [[ $round_name == round-03 || $round_name == round-04 ]] || continue
    receipt="$work/$round_name.published.json"
    if [[ -s $receipt ]]; then
        continue
    fi
    "${remote[@]}" "\"\$HOME/Projects/Sim/.venv-raw-20261201-sim62/bin/python\" -Bu '$remote_tool' seal-round --source-root '$cluster' --round '$round_name' --workers 4" | tee "$work/$round_name.source.json"
    python3 -Bu "$local_tool" sync-round --source slurm --round "$round_name" --workers 4 "${opts[@]}" | tee "$receipt.incoming"
    [[ $(realpath -e -- "$receipt.incoming") == "$receipt.incoming" && $(realpath -m -- "$receipt") == "$receipt" && ! -e $receipt ]]
    python3 -Bu - "$receipt.incoming" "$receipt" <<'PY'
from pathlib import Path
import sys
source, target = map(Path, sys.argv[1:]); source.rename(target)
PY
    write_status
done
