# Pi_05 (VLA0) local inference server on the 4090 cluster nodes

Status (2026-10-28 night, by cluster-pi05): **working on node2** (GPU2, port 6011).
Pi_05 is task-agnostic — one instance serves both stack_blocks and insert_tubes.

## What it is
- policy code: `/mnt/public/hhx/Sim/projects/RoboDojo/XPolicyLab/policy/Pi_05` (cluster copy)
- checkpoint (inference subset, params+assets only, no train_state): 
  `/mnt/public/hhx/Sim/pi05_ckpt/RoboDojo-sim-arx_x5-joint-0/59999` (12.44 GB, 18 files)
  canonical symlink: `policy/Pi_05/checkpoints/RoboDojo-sim-arx_x5-joint-0 -> /mnt/public/hhx/Sim/pi05_ckpt/...`
- venv: `/mnt/public/hhx/Sim/pi05_env` (shared by both nodes; plain venv)
  - created with `/mnt/public/cwy/robodojo-x1pro/env/bin/python -m venv --system-site-packages`
    => inherits jax 0.5.3 + jax-cuda12 plugin (verified jax.devices()=8), torch 2.7, numpy 1.26.4.
  - x1pro env is NEVER modified (numpy stays 1.26.4). Do not `pip install` into it.
  - extra pinned deps installed into the venv (pip --no-deps, tsinghua mirror):
    flax 0.10.2, orbax-checkpoint 0.11.13, tensorstore 0.1.74, etils 1.12.2,
    ml_collections 1.0.0, jaxtyping 0.2.36, equinox 0.12.2, augmax 0.4.1, dm-tree 0.1.9,
    numpydantic 1.6.9, sentencepiece 0.2.0, tqdm-loggable 0.2, beartype 0.19.0,
    treescope 0.1.9, flatbuffers 25.2.10, optax 0.2.4, chex 0.1.89, ml-dtypes 0.4.1,
    **transformers 4.53.2, tokenizers 0.21.1, websockets 15.0.1** (x1pro's websockets 12 is
    too old: XPolicyLab uses `websockets.asyncio.server`), polars 1.30.0, humanize, simplejson,
    wadler-lindig, mypy-extensions, accelerate 1.13.0, and lerobot's import-time subset
    (lerobot 0.4.4, datasets 4.8.5, pandas 2.2.3, pyarrow 24.0.0, av 15.1.0, dill, multiprocess).
- openpi cache: `/mnt/public/hhx/Sim/pi05_cache` (OPENPI_DATA_HOME). Contains
  `big_vision/paligemma_tokenizer.model` (4.26 MB, md5 1420adc9856720a559e8a87284b195e2,
  copied from A100). **Required**: gs://big_vision is unreachable from the cluster and
  gcsfs is not installed; without this cache the server dies at model init.

## Start / stop
```bash
# start:  <gpu> <port> [task-label] [log]
bash /mnt/public/hhx/Sim/pi05_start.sh 2 6011 stack_blocks
# stop
bash /mnt/public/hhx/Sim/pi05_stop.sh 6011
```
The launcher sets (see file): PYTHONPATH (bench root + openpi/src + openpi-client/src),
CUDA_VISIBLE_DEVICES, XLA_PYTHON_CLIENT_MEM_FRACTION (default 0.75), OPENPI_DATA_HOME,
then calls `setup_policy_server.py --config_path policy/Pi_05/deploy.yml --overrides ...
checkpoint_path=<ckpt 59999 dir>` directly — **no conda needed** (the official
`setup_eval_policy_server.sh` requires `conda info --base` and hardcodes
XLA_PYTHON_CLIENT_MEM_FRACTION=0.3, tuned for 80G A100 => OOM on a 24G 4090; use our launcher).

## Health / footprint (measured on node2)
- `curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:6011/` -> **426**
- startup ~30-45 s (restore 12.4G from the shared disk + JIT); GPU2 **~18.6 GB** with
  XLA fraction 0.75 (params restored as bf16 by openpi, ~6 GB); process RSS ~7.3 GB.
- first-ever inference call in a fresh server pays a one-off JIT compile (~26 s); do one
  warmup call before timing.

## Throughput / concurrency (probe: pi05_probe.py, synthetic obs that hits the same
## "images"+"state" fast path as a real env obs; no Isaac needed)
- single client steady state: 94.5 ms/step (p50), p95 97.7 ms => **~632 steps/min**
  (vs ~105 steps/min when going over the WAN tunnel to A100 — the local server removes
  the obs-uplink bottleneck entirely).
- two concurrent clients: each slows to ~187 ms/step (321 steps/min each, aggregate ~640/min)
  and **they corrupt each other's observation window**: client A's actions deviate from its
  single-client reference (max_abs_diff 1.79, not allclose) because the server holds ONE
  `Model` with ONE observation_window. Conclusion: **one client per Pi_05 instance**, same
  rule as VPP2. For N farm workers, start N instances on N ports (each needs ~6-8 GB of GPU,
  preallocation configurable) and point each worker at its own port.
- probe logs: logs/pi05_probe_single.log, logs/pi05_probe_dual.log

## Gotchas hit while bringing this up
1. Do not try to copy the 9.4G A100 uv venv or the 12.4G ckpt over SSH *into* node2:
   ingress to the cluster node is ~0.5-0.8 MB/s. node2 *outbound* to ModelScope is ~20 MB/s.
   The ckpt is public: `https://modelscope.cn/datasets/RoboDojo-Benchmark/RoboDojo/resolve/master/ckpt/...`
   (downloader: /mnt/public/hhx/Sim/pi05_dl_ckpt.sh, manifest pi05_ckpt_manifest.txt).
2. `lerobot` is imported unconditionally by openpi's `training/data_loader.py`, so a pure
   inference env still needs lerobot's import-time deps (see list above).
3. websockets>=14 required.
4. openpi tokenizer needs the pre-seeded cache (point 1 above).
5. `conda` does not exist on the cluster; our launcher bypasses it (see Start/stop).
