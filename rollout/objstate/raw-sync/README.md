# RoboDojo raw sync

The six autonomous rollout rounds use `raw/round-01` through `raw/round-06`. A complete round has all six tasks and all three selectors. Each selector has layouts `0–54`, except `make_kong`, which has `0–64`. Each round has 1,020 episodes, 3,060 videos and 6,120 raw files. Six rounds have 6,120 episodes and 36,720 raw files.

## Verify and commit a cell

Use the Slurm simulation environment for cell verification. The system Python on `dev` lacks NumPy. Keep the attempt and any retry in separate directories outside the canonical round tree.

```bash
PY="$HOME/Projects/Sim/.venv-sim/bin/python"
TOOL=/path/to/raw_sync.py
"$PY" "$TOOL" verify-cell \
  --cell "$ATTEMPT_CELL" --task build_tower --selector 0 --layout 0 \
  --round round-01 --receipt "$TEMP_RECEIPT"
```

The cell must contain exactly `episode.json`, `traj.npz`, `objstate.npz` and one H.264 MP4 for each of `head`, `left_wrist` and `right_wrist`. The validator checks a terminal simulator episode, the π0.5 checkpoint and no-takeover provenance, action/state completeness and finite active values, and complete 640×480 25-fps video decodes with matching frame counts. It preserves the simulator `success` field and its video suffix, and counts task wins and losses from `real_verdict.verdict`. The JSON receipt binds these checks to the six file digests.

After a successful check, the worker can rename the cell into `$CAMPAIGN/raw/round-01/build_tower/selector0/layout0` without changing its bytes. Place the receipt at `$CAMPAIGN/.raw-sync/round-01/cells/build_tower/selector0/layout0.json`. Keep the receipt outside the raw tree. A retry owns a fresh attempt directory and omits stale encodes, even when their suffix matches the latest attempt.

## Seal a ready round from its source host

```bash
CAMPAIGN=/shared/public/hehexie/Sim/runs/raw-20261201
"$PY" "$TOOL" seal-round --source-root "$CAMPAIGN" --round round-01 --workers 4
```

Use a direct campaign directory whose basename is the episode `raw_rollout.dataset`. Run sealing after the canonical round stops receiving writes. Sealing checks the complete layout grid and compares all six file digests per cell against worker receipts. A missing or outdated receipt triggers a fresh cell validation. The seal adds `_integrity/SHA256SUMS` and `_integrity/inventory.json` atomically within the round. The inventory lists relative paths, bytes, SHA-256, seed, steps, decoded frames, and real verdict per cell, along with overall and per-task counts. The `seal` printed by the tool is the SHA-256 of `inventory.json`, which binds the checksum manifest. A repeat seal verifies the published seal and files without decoding the videos again.

## Sync and publish from the workstation

```bash
TOOL=/media/star/Work/Sim/.delivery-20261201-stage/raw-sync/raw_sync.py
python3 "$TOOL" sync-round --source slurm --round round-01 --workers 4
# For a completed local source with the same raw/<round> layout:
python3 "$TOOL" sync-round --source local --source-root /absolute/local/campaign --round round-01
```

The default Slurm endpoint is `hehexie@112.49.20.163`, SSH port `65301`. Its source root is `/shared/public/hehexie/Sim/runs/raw-20261201`. The local delivery root is `/media/star/Work/Sim/delivery_20261201`. The A100 endpoint is `root@113.56.214.18`, SSH port `41275`, with delivery root `/mnt/public/hhx/Sim/delivery_20261201`. Override them with `--source-root`, `--local-root`, `--slurm-host`, `--slurm-port`, `--a100-root`, `--a100-host` and `--a100-port`.

The workstation captures the seal digest from the source before transfer. It transfers into `raw/.incoming-round-01` and independently checks the exact tree and every hash. It sends the verified files to the matching A100 incoming path, and an A100-side Python process performs the same check against the captured digest. After both checks pass, each incoming path is renamed on its own filesystem to `raw/round-01`. The two filesystem renames happen separately. A retry completes an interrupted publish or verifies an already published round against the same seal. The lock is per round, so another completed round can sync while the campaign collects or transfers a different round. Concurrent rounds share network and storage bandwidth.

Transfers resume into the same incoming path and leave the source intact. Use `--checksum` if a staged file has the correct size and mtime but fails SHA-256 on a previous sync. A different seal for an occupied round fails explicitly. Each receiver verifies using standard-library Python and rsync. The tools use the existing SSH host keys in batch mode.

## Independently verify published bytes

```bash
python3 "$TOOL" verify-round \
  --tree /media/star/Work/Sim/delivery_20261201/raw/round-01 \
  --round round-01 --seal '<source seal SHA-256>'
```

`verify-round` checks the exact layout and SHA-256 for all 6,120 raw files. The immutable receipt-to-seal chain allows the receivers to verify bytes without decoding all videos again. The checksum file can also be used directly with `sha256sum --check --strict _integrity/SHA256SUMS` from the round root. Direct `sha256sum` checks listed files only, while `verify-round` also rejects extra files and wrong layout directories.

Run the offline tests with `PYTHONDONTWRITEBYTECODE=1 python3 -m unittest -v` in this directory. They use NumPy, FFmpeg, ffprobe and rsync. The transfer smoke uses isolated local directories and real rsync through a local SSH stand-in.
