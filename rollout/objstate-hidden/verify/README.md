# Pi-05 probe verification

The production campaign is `pi05-probe-20261201` and uses `raw/round-03` and `raw/round-04`. Each round contains 1,020 cells across all six tasks and three selectors. Selectors use layouts `0–54`, with `0–64` for `make_kong`. Round IDs and deterministic nonoverlapping policy seeds follow the launcher plan. A canary cell can be verified under its canary dataset and seeds. Sealing requires the complete production dataset.

## Deployment

On Slurm, place `probe_verify.py` under the deployed campaign code's `verify/` directory and copy the unchanged `raw-sync/raw_sync.py` next to it. An existing copy can be used by setting `PI05_PROBE_RAW_SYNC` to its path. Supply `--verifier /absolute/path/to/verify/probe_verify.py` to the staged launcher with the simulation-environment Python as `--verify-python`. Cell verification and source sealing use NumPy, ffprobe, and FFmpeg. The workstation copy in this workspace locates the existing raw helper automatically. A100 needs Python 3 and rsync for streamed verification.

## Validate a worker attempt

```bash
PY="$HOME/Projects/Sim/.venv-sim/bin/python"
TOOL=/path/to/verify/probe_verify.py
"$PY" -B "$TOOL" verify-cell \
  --cell "$ATTEMPT_CELL" --task build_tower --selector 0 --layout 0 \
  --round round-03 --receipt "$TEMP_RECEIPT"
```

The verifier checks the six raw artifacts, preserved simulator verdict, full object state, trajectory and three completely decoded H.264 streams. It checks the `probe/alignment.jsonl` index and exact `probe/hidden/query-NNNNNN/{query.json,arrays.npz}` inventory. Each aligned query must point to an in-range frame in every decoded video, identify the same action RPC and canonical seed, and agree on simulator and client/server timing. The positive, contiguous execution intervals cover the full episode. The exact executed prefix of each 50-action prediction must match the raw trajectory. The full prediction remains available for terminal queries with unexecuted tails.

The four feature arrays use little-endian unsigned 16-bit words containing the exact BF16 bit patterns, with the logical `bfloat16` dtype in each query manifest. Validation checks the stored arrays, token IDs and masks, per-modality token counts, selected layer and step numbers, and diffusion times. Instruction and state mask subsets may be empty when the source span is verified but truncated. Within a query, request, capture and response clocks must agree because the simulator and policy run on the same node.

Place worker receipts in `$CAMPAIGN/.raw-sync/round-03/cells/<task>/selector<N>/layout<M>.json`, outside the canonical round tree. The receipt binds the semantic validation to every file's size and SHA-256. Reuse occurs only after checking the current full inventory and hashes.

## Seal on the source host

```bash
CAMPAIGN=/shared/public/hehexie/Sim/runs/pi05-probe-20261201
"$PY" -B "$TOOL" seal-round --source-root "$CAMPAIGN" --round round-03 --workers 4
```

Seal each round after its writers have completed. The verifier writes `_integrity/SHA256SUMS` and `_integrity/inventory.json` atomically. The printed `seal` is the SHA-256 of the inventory, which binds the checksum manifest and every source artifact. The command uses existing receipts and revalidates cells with missing or outdated receipts. Existing seals are verified by SHA-256. Run the same operation with `--round round-04` when that round is complete.

## Replicate from the workstation

```bash
TOOL=/media/star/Work/Sim/.delivery-20261201-stage/probe-2round/verify/probe_verify.py
python3 -B "$TOOL" sync-round --source slurm --round round-03 --workers 4
```

The default source is `hehexie@112.49.20.163` on port `65301`. The workstation receiver is `/media/star/Work/Sim/delivery_20261201`. The A100 receiver is `root@113.56.214.18` on port `41275`, under `/mnt/public/hhx/Sim/delivery_20261201`. The client uses strict SSH host-key checking. The verifier and unchanged raw helper are streamed for remote checks. Each receiver verifies the complete tree and every file hash against the source seal before publishing its staged copy under `raw/round-03` or `raw/round-04`. An occupied path is checked against the expected seal. Each filesystem publishes by rename. Run the same command with `--round round-04` for the second round.

Use `--checksum` when retrying staged files with misleading size and mtime. To explicitly verify either published filesystem, use `verify-round --tree /absolute/path/to/raw/round-03 --round round-03 --seal SOURCE_DIGEST`.

## Offline regression suite

From the source checkout's `verify/` directory, run `PYTHONDONTWRITEBYTECODE=1 python3 -m unittest -v`. The suite uses the original raw test fixture generator, the staged policy sidecar writer, NumPy, ml_dtypes, FFmpeg, ffprobe and rsync. It decodes real H.264 test media for cell checks and tests both full canonical grids with synthetic data. The transfer exercises both legs with real rsync and a local SSH stand-in.
