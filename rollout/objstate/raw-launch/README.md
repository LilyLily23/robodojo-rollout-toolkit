# Autonomous RoboDojo farm

The historical `v2/queue_clean_r1_all.tsv` and `v2/queue_clean_r2.tsv` agree byte for byte. Each round runs selectors 0–2 with layouts 0–54 for five tasks and layouts 0–64 for `make_kong`. Six rounds produce 990 episodes per task and 1,170 for `make_kong`, 6,120 total. Each cell gets a stable, distinct JAX sampling seed. The historical selector and layout IDs still select the original scene, so successive rounds rerun the same layout grid.

The farm uses `RoboDojo-sim-arx_x5-joint-0/59999` for all six tasks. The policy server binds an OS-assigned loopback port in each job and resets the observation window and JAX sampling key between cells. A job reuses the loaded policy for up to eight serial cells of one task. Each cell launches a fresh simulator for camera and physics stability. Positive and negative task outcomes both qualify when the driver reaches a valid terminal state and the verifier accepts the H.264 videos, trajectory, object state, and metadata.

## Plan and canary

Run the commands on `ssh gpu`. Set `L` to the deployed directory containing these launcher files and set `V` to the absolute path of the matching `raw_sync.py` verifier. Set `PY62` to a private, validated Isaac Sim 6.x interpreter with the corresponding IsaacLab and RoboDojo dependencies. The cluster's current compute-node drivers require Isaac Sim 6.x for rendered camera jobs. `--repo` and `--driver` optionally select compatible private simulation sources without changing the canonical Pi_05 policy source.

```bash
ROOT=/shared/public/hehexie/Sim/runs
C="$ROOT/raw-20261201-canary"
R="$ROOT/raw-20261201"
mkdir -p "$C" "$R"
python3 "$L/raw_rollout.py" plan --canary --plan "$C/plan.jsonl"
python3 "$L/raw_rollout.py" plan --plan "$R/plan.jsonl"

sbatch --test-only --gres=shard:16 --nodelist='node[2-4]' --array=0-5%3 \
  --output="$C/slurm-%A_%a.log" "$L/worker.sbatch" "$L" \
  --canary --run "$C" --plan "$C/plan.jsonl" --sim-python "$PY62" --verifier "$V"
```

To execute the six-task compute canary, run the same `sbatch` command with `--test-only` removed. The canary has two cells for each task. A short dev check of one task also supports the existing Isaac Sim 5.1 venv. Use an explicitly selected available dev GPU and a separate canary output root.

```bash
DEV="$ROOT/raw-20261201-dev-canary"
mkdir -p "$DEV"
python3 "$L/raw_rollout.py" plan --canary --plan "$DEV/plan.jsonl"
python3 -u "$L/raw_rollout.py" run --canary --group 0 --dev-gpu "$GPU" \
  --run "$DEV" --plan "$DEV/plan.jsonl" \
  --sim-python "$HOME/Projects/Sim/.venv-sim/bin/python" --verifier "$V"
```

## Production

The default plan has 780 array entries (`0-779`). Use the shard allocation and concurrency supported by the six-task compute canary. Job 14050 previously passed with `shard:16`, 8 CPUs, and 28 GiB host RAM. The cluster currently counts approximately 2 GiB per shard. The prior Pi_05-only memory sample was 19,822 MiB and omits concurrent Isaac Sim rendering. Gauge both processes on each canary task before changing the request. `--pi05-memory-fraction` defaults to the existing checkpoint service setting of `0.40`.

```bash
sbatch --gres="shard:${SHARDS:?}" --nodelist='node[2-4]' --array="0-779%${CAP:?}" \
  --output="$R/slurm-%A_%a.log" "$L/worker.sbatch" "$L" \
  --run "$R" --plan "$R/plan.jsonl" --sim-python "$PY62" --verifier "$V"
```

Outputs appear at `raw/round-NN/<task>/selectorN/layoutM` after verification and an atomic same-filesystem directory rename. Logs remain under `logs/`. Incomplete attempts remain under `.work/`, outside the raw tree. Retry failed array indices using the same plan, run root, and seed. Each episode holds a filesystem lock through verification and publication, so a retry preserves verified cells and retries missing ones. A round is ready for sync after the matching verifier seals its exact 1,020 cells.
