#!/usr/bin/env bash
set -euo pipefail

: "${TOWER_FLORA_PYTHON:?Path to the approved FLORA Python interpreter}"
: "${TOWER_FLORA_REWARDER:?Path to the verified FLORA rewarder directory}"
: "${TOWER_FLORA_SNAPSHOT:?Path to the fixed FLORA checkpoint snapshot}"
: "${CUDA_VISIBLE_DEVICES:?Use the leased single GPU mask}"
[[ "$CUDA_VISIBLE_DEVICES" != *,* ]]
[[ "${TOWER_FLORA_SNAPSHOT##*/}" == 031299e46e452fc0cedb4e0975eb9fa95fc37783 ]]
test -f jobs.jsonl
test -f input-provenance.json
[[ ! -e dense.jsonl && ! -e dense-absolute-jobs.jsonl ]]
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$TOWER_FLORA_REWARDER${PYTHONPATH:+:$PYTHONPATH}"
export TMPDIR="$(mktemp -d /tmp/tf3.XXXXXX)"
source_revision="$(git -C "$TOWER_FLORA_REWARDER" rev-parse HEAD)"
[[ "$source_revision" == 129a2ada74c526ee4692f3d1b111bea6ca19d5b7 ]]
printf 'Started %s, host=%s, pid=%s, job=%s, GPU mask=%s, FLORA=%s\n' "$(date -Is)" "$(hostname)" "$$" "${SLURM_JOB_ID:-manual-$$}" "$CUDA_VISIBLE_DEVICES" "$source_revision"
nvidia-smi --query-gpu=index,name,memory.total,memory.used,driver_version --format=csv,noheader
sha256sum -- jobs.jsonl input-provenance.json "$TOWER_FLORA_REWARDER"/batch_utils/{core.py,dense_reward.py,engine.py}
"$TOWER_FLORA_PYTHON" -B - <<'PY'
from hashlib import file_digest
import json
from pathlib import Path

base = Path.cwd()
provenance = {item['id']: item['media_sha256'] for item in json.loads((base / 'input-provenance.json').read_text())['episodes']}
with (base / 'jobs.jsonl').open() as source, (base / 'dense-absolute-jobs.jsonl').open('x') as output:
    for line in source:
        job = json.loads(line)
        files = [Path(path).resolve(strict=True) for path in job['videos']]
        for media in files:
            if media.parent != base / 'episodes' / job['id']:
                raise ValueError(f'Unexpected media source for {job["id"]}')
            with media.open('rb') as handle:
                if file_digest(handle, 'sha256').hexdigest() != provenance[job['id']][media.name]:
                    raise ValueError(f'Changed media for {job["id"]}')
        output.write(json.dumps({**job, 'videos': [str(media) for media in files]}) + '\n')
PY
"$TOWER_FLORA_PYTHON" -B -m batch_utils.dense_reward --model "$TOWER_FLORA_SNAPSHOT" \
  --jobs dense-absolute-jobs.jsonl --output dense.jsonl --frame-scores --gpu-memory-utilization 0.85 --max-num-seqs 1
sha256sum -- dense.jsonl
