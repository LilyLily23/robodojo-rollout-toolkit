#!/usr/bin/env bash
# Apply the sealed consensus to the two already packet-audited V1 feature caches using CPU only.
set -euo pipefail
umask 077
track=$(realpath "$(dirname "$0")")
candidate=$(realpath -e "${1:?Pass the sealed four-vote candidate directory}")
output=$(realpath -m "${2:?Pass a fresh output directory}")
r04=$(realpath -e "${3:?Pass the already audited 54-episode source}")
remaining=$(realpath -e "${4:?Pass the already audited 216-episode source}")
[[ "$r04" != "$remaining" && ! -e "$output" && ! -L "$output" ]]
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
: "${TOWER_DINO_FIT_PYTHON:=/home/star/miniconda3/envs/RoboDojo/bin/python}"
(cd "$candidate" && sha256sum -c frozen.sha256)
(cd "$track" && sha256sum -c "$candidate/source-sha256.txt")
for root in "$r04" "$remaining"; do
    (cd "$root" && sha256sum -c receipt.sha256)
done
"$TOWER_DINO_FIT_PYTHON" -B "$track/consensus_cached.py" check "$candidate" "$r04" "$remaining"
mkdir -- "$output"
printf 'CPU-only replay of previously audited features started %s\n' "$(date -Is)"
for part in r04 remaining; do
    root=${!part}
    "$TOWER_DINO_FIT_PYTHON" -B "$track/consensus_candidate.py" predict "$candidate" "$root/media/mapping.json" "$root/embeddings" "$output/$part"
    "$TOWER_DINO_FIT_PYTHON" -B "$track/audit_consensus_clocks.py" "$candidate" "$output/$part" > "$output/$part/vote-audit.json"
    (cd "$output/$part" && sha256sum -- predictions.jsonl loss-only-predictions.jsonl vote-clocks.jsonl receipt.json vote-audit.json > receipt.sha256)
done
"$TOWER_DINO_FIT_PYTHON" -B "$track/consensus_cached.py" merge "$candidate" "$r04" "$remaining" "$output"
(cd "$output" && sha256sum -- predictions.jsonl loss-only-predictions.jsonl vote-clocks.jsonl receipt.json > receipt.sha256 && sha256sum -c receipt.sha256)
printf 'CPU-only neutral streams and individual vote clocks sealed %s\n' "$(date -Is)"
