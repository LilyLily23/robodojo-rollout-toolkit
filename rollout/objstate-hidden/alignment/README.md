# Simulator alignment

`run_aligned_farm.py` is the probe entry for raw-launch or `sim62/run_legacy.py --entry`. Set `RD_PROBE_LEGACY_DRIVER` to the physical historical farm driver with its adjacent `obs_shrink`, `objstate`, and `real_verdict` support files. Set `RD_PROBE_EPISODE` to the launcher’s per-attempt JSON containing `round`, `task`, `selector`, `layout`, `policy_seed`, `dataset`, and absolute `probe_path`. Forward the historical single-layout CLI with an absolute private `--out` and continuous `--objstate --objstate-every 1`. The entry compiles an in-memory overlay and checks each source anchor against the mirrored driver’s structure before starting Kit. Native video work files use the episode attempt’s private `.robodojo-eval` directory.

Keep `RD_USE_INFER=0` for the historical collection path. The existing `update_obs` calls retain their payloads and timing relative to control. Each `get_action` adds a top-level `probe_query` with the five-field query identity. The supported legacy `RD_USE_INFER=1` branch preserves its atomic request and default protocol headers. Both branches receive the captured query identity, timestamps, and relative hidden chunk path as reply metadata. Replay and action hooks are rejected for this autonomous collection.

An accepted episode has `probe/alignment.jsonl`, finalized after the historical video writers close. Each row carries schema version `1`, the five-field identity, policy seed, dataset, RPC type, request ID, simulator and video coordinates, client and server timestamps, relative `probe_chunk`, `predicted_steps`, and the exclusive-end executed interval. `control_step` and `executed_start_step` count actions completed before the query. `executed_end_step` counts actions completed after consuming the chunk up to termination. The policy side keeps the full predicted chunk, including any unexecuted terminal suffix.

Each camera link uses the zero-based presentation-order frame index counted by the actual encoder for the query observation. The native observation writes its RGB to the streams before returning. Adjacent queries can have distinct frame and action strides because the historical loop also captures intermediate and boundary observations. `sim_time_s` uses the Isaac Lab physics tick counter and fixed physics step size with the simulator’s process origin, including the scene warmup ticks counted by Isaac Lab. `response_monotonic_ns` is the client-side time when the response becomes available for control.

From the Sim workspace root, run the CPU regression test with the existing RoboDojo transport dependencies available.

```bash
PYTHONPATH=projects/RoboDojo:projects/RoboDojo/XPolicyLab \
  python3 -B .delivery-20261201-stage/probe-2round/alignment/test_rollout_alignment.py -v
```
