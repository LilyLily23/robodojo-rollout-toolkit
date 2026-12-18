#!/usr/bin/env bash
# Repeat the sealed V1 entry point on the explicitly approved supplemental neutral RGB release.
set -euo pipefail
umask 077
track=$(realpath "$(dirname "$0")")
neutral=$(realpath -e "${1:?Supply the prepared anonymized 216-episode directory}")
output=$(realpath -m "${2:?Supply a new supplemental run directory}")
merged=$(realpath -m "${3:?Supply a new full-panel merge directory}")
prior=$(realpath -e "${4:?Supply the first audited R04 run directory}")
[[ $# -eq 4 && ! -e "$output" && ! -e "$merged" ]]
export TOWER_RACE3_JOB_ID=${TOWER_RACE3_JOB_ID:-$(hostname)-dino-v1-supplement-$$}
candidate="$track/frozen/dense-dual-v1"
(cd "$candidate" && sha256sum -c frozen.sha256)
(cd "$prior" && sha256sum -c receipt.sha256)
PYTHONDONTWRITEBYTECODE=1 python3 -B - "$neutral" <<'PY'
import hashlib, json, sys
from pathlib import Path

root = Path(sys.argv[1]); index = json.loads((root / 'staging-receipt.json').read_text())
for name, count in (('cal', 100), ('blind', 116)):
    source = root / f'{name}-remaining.jsonl'
    data = source.read_bytes()
    if index[name]['remaining_neutral_sha256'] != hashlib.sha256(data).hexdigest():
        raise ValueError('Supplemental neutral inventory changed')
    if len(data.splitlines()) != count:
        raise ValueError('Supplemental neutral inventory size changed')
PY
bash "$track/run_frozen.sh" "$candidate" "$output" "$neutral/cal-remaining.jsonl" "$neutral/blind-remaining.jsonl"
(cd "$output" && sha256sum -c receipt.sha256)
PYTHONDONTWRITEBYTECODE=1 python3 -B "$track/verify_inference_stream.py" "$output" > "$output/channel-coverage.json"
PYTHONDONTWRITEBYTECODE=1 python3 -B "$track/remaining_panel.py" merge "$prior/vision" "$output/vision" "$merged"
(cd "$merged" && sha256sum -- *.jsonl receipt.json > receipt.sha256 && sha256sum -c receipt.sha256)
printf 'Finished 216 + 54 neutral episodes with the original candidate at %s\n' "$(date -Is)"
