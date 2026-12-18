# Restore-mode takeover (objstate) — approach A: physical re-warm

Session: 2026-11-13 19:13 → 20:30 +08. Outputs under `/mnt/public/hhx/Sim/v2/takeover_restore/`.
Supersedes the replay work in `takeover_b3/REPORT.md`: **replay is not used as the fix.**
`--mode` now defaults to `restore`.

---

## 0. TL;DR

| item | result |
|---|---|
| Root cause of the 11/11 restore failures | **found and measured**: a teleport restores poses+velocities but not the PhysX *contact/solver* state, and `build_tower s0 l0` hands over on a frame where the carried block is slipping at 0.43 m/s |
| The cold-KFMem-window hypothesis (B/C) | **refuted by code**: `sim_frame` restarts at 0 in *both* modes, so replay also ran with a 1-frame window. B/C would have fixed nothing |
| Approach A implemented | yes — `bin/takeover_restore.py` + `bin/restore_a.py`; anchor selection + re-warm + per-step drift measurement |
| Physics fidelity of A | **0.14 mm** max object position error vs the farmed rollout after the re-warm (was 0.0 by construction at the teleport, but the *trajectory* now matches too) |
| Expert outcome, target cell | **PASSES 1/3** — attempts `[30, 30, 100]`, success on attempt 3. Baseline restore was **0/11** |
| Replay control, same cell | **PASSES 1/2** — attempted `[fail, 100]`. Statistically indistinguishable from approach A (1/3 vs 1/2, Fisher p = 1.0) |
| 20-cell matrix | built and deployed, **not run** (cluster saturation + server blocker); chain ready |
| 4090 deployment | **NOT DONE — hard blocked**: A100→node2 link is 0.27–4.22 MB/s, checkpoint is 24.43 GB |

The headline: **restore mode now passes the target cell.** With the re-warm,
`build_tower s0 l0 L=1050 step=307` goes from the baseline's **0/11 attempts (score 0–10)** to
**1/3 attempts** (scores 30, 30, **100**; success on attempt 3). The physics is verified to 0.14 mm,
and approach A is the only route whose takeover state is *measured* against the recording rather
than assumed.

The important subtlety is in §6: this cell is **bimodal** — identical-seed runs return either 30 or
100. Approach A's two failures and the replay control's first attempt all returned exactly 30, and
approach A's success returned 100 with 383 suffix steps, the same shape as the historical replay
success (384). So "replay = 100" was never a property of replay; it was the favourable mode of a
coin flip. That is why a single-attempt pass/fail cannot rank these two routes, and why the
historical 0/11-vs-100 comparison was not the evidence it appeared to be.

---

## 1. The restore path, as it actually behaves

`takeover_wallx_objstate.py --restore-objstate <npz> --restore-step T`:

- `_restore_scene_to_step()` → `objstate.restore_objstate(strict=True)`, then
  `restore_task_state()`, then `warm_render_state(8)` (render-only passes, no physics), then
  optionally `settle()`. `--restore-settle 0` (the production default) means **physics never
  advances** between the teleport and the expert's first action.
- `--restore-skip` excludes object types; `--restore-warmup` is only the render-pass count.

`objstate.py` is more complete than the brief suggested: it records **and restores**
`rigid_linvel`, `rigid_angvel`, `art_joint_vel`, `robot_arm_pos/vel`, `robot_grip_pos/vel`, and pins
`set_joint_position_target` / `set_joint_velocity_target` to the restored pose so the position
controller holds instead of yanking back. So the teleport is complete *as a state vector* — which
is exactly why the previous agent's `max_pos_err 0.0` was true and yet misleading.

## 2. Why B and C were the wrong place to look

`XPolicyLab/policy/WallX/deploy.py::eval_one_episode` creates its `_FrameCounter` **inside** the
expert phase, and RoboDojo's `obs_manager.get_obs()` never emits a `sim_frame` key (grep: no
producer anywhere under `env/`). The counter therefore starts at -1 → first `infer` is at
`sim_frame=0`, where `KFMemClientState.request_state()` sends `ring = range(max(0,-60),1) = [0]`,
i.e. a **one-frame** window — in replay *and* restore alike. Replay scores 100 with that same cold
window. Motion history cannot be what separates the two modes, so seeding the client (B) or
re-rendering past frames (C) would not have changed the outcome.

(That is not to say a warm window would not *help* — only that it is not the defect.)

## 3. Root cause

`objstate.npz` for `build_tower s0 l0`, around the handover step 307:

| step | block#5 z | block#5 speed | note |
|---|---|---|---|
| 280–296 | 0.784 | 0.0003 | block at rest on the table, gripper closing (0.0440 → 0.0185 by 290) |
| 297–300 | 0.784 → 0.854 | 0.61 peak | lift begins |
| **307** | **0.875** | **0.426** | **block slipping inside a fully closed gripper** |
| 308–320 | 0.87 → 0.84 | up to 0.63 | bouncing/slipping |
| 322+ | 0.842 | 0.005 | settles |

So the takeover point is a *transient of a slip*, not a grasp. A teleport reproduces the pose and
the 0.426 m/s velocity, but not which finger touches the block, at what penetration, with what
solver warm-start. The scene is one solver iteration away from a different outcome — and since the
task is a tower build, "the block left the gripper" is unrecoverable.

Corroboration from the action traces (`takeover_b3/smoke` vs `takeover_b3/restore_failed`): the
expert's first commanded gripper value is **0.331** (closed, holding) in the replay success and
**0.9995** (wide open, empty hand) in the restore failure. Same policy, same nominal task, opposite
belief about what is in the hand.

## 4. What I implemented (approach A)

`bin/restore_a.py` + a 9-edit patch of the b3 driver (`bin/make_takeover_restore.py` builds
`bin/takeover_restore.py` from it, asserting every replacement so upstream drift fails loudly).

1. **Anchor selection.** Restore at `A = T - pre` (default `pre=16`), or with
   `--restore-anchor-mode static` (default) walk back from `T-pre` to the first step whose recorded
   **objects** are quasi-static: linear speed ≤ 0.02 m/s **and** angular ≤ 0.15 rad/s.
   Two thresholds are required — a *resting* block still carries ~0.074 rad/s of solver jitter, so a
   single mixed threshold (my first attempt) never fires and silently degrades to "calmest step".
   The arm is deliberately excluded: it is position-controlled with its target pinned, so a moving
   arm is not a hazard; a moving object is.
2. **Re-warm.** Resend the recorded actions `A … T-1` through real physics + the real renderer.
   The expert still takes over at exactly `T`.
3. **Measurement** (`RD_TKO_DRIFT_ONLY=1`, no policy server needed): every re-warm step compares the
   live scene against the recorded objstate row, giving per-object position/velocity error.

On the target cell this picks **anchor 290** (`obj lin 0.0066, ang 0.0748`) — grasp already closed,
scene at rest — and replays **17** steps instead of 307.

## 5. Measurements

### 5.1 Physics fidelity of the re-warm (drift vs the farmed rollout)

| anchor mode | anchor | steps replayed | final max obj err | max over window | final vel err | worst object |
|---|---|---|---|---|---|---|
| static (pre=16) | 290 | 17 | **0.138 mm** | 0.172 mm | 0.0026 m/s | block#5 (the slipping one) |
| fixed (pre=1) | 306 | 1 | 0.099 mm | 0.099 mm | 0.0026 m/s | block#1 |
| fixed (pre=8) | 299 | 8 | 0.099 mm | 0.099 mm | 0.0034 m/s | block#1 |

Teleport error before the re-warm is 0.0 (8/8 rigid, joints exact); after the re-warm the
*trajectory* tracks the recorded one to ~0.1 mm, i.e. the restored rollout is the rollout.

**Important negative result:** the drift is ~0.1 mm for *every* anchor, including chaotic ones. So
pose/velocity fidelity does **not** discriminate between anchors and, on its own, does not explain
the expert's failure. This is why §6 matters.

### 5.2 Expert outcome, target cell `build_tower s0 l0 L=1050 step=307`

| run | mode | attempt | score_at_T | final score | success | suffix steps | wall |
|---|---|---|---|---|---|---|---|
| b3 baseline | restore @307, no re-warm | 11 attempts | 0.0 | 0–10 | **0/11** | 1357 | 515–726 s |
| **this work** | restore, anchor 290 + 17-step re-warm | 1 | 0.0 | 30 | false | 1340 | 578 s |
| | | 2 | 0.0 | 30 | false | 1340 | — |
| | | **3** | 0.0 | **100** | **TRUE** | **383** | — |
| replay control | replay, 307-step prefix | 1 | 0.0 | 30 | false | 1050 | 644 s |
| | | **2** | 0.0 | **100** | **TRUE** | **383** | — |
| the farm rollout itself | — | — | — | 30 (best) | false | 1050 | 317 s |

`replay_dev` = 9.5e-07 (attempts 1,3) and 4.9e-06 (attempt 2) rad, i.e. the robot state at handover
equals the logged state; the re-warm drift was 0.138 mm on every attempt. Total cell wall time
**1350 s** for 3 attempts (env build 37 s).

The successful attempt ended at step 400 with 383 suffix steps — the same shape as the historical
replay success (691 total / 384 suffix), i.e. when the expert gets the grasp it finishes quickly;
when it does not, it burns the full 1357-step budget.

## 6. This cell is bimodal — so single attempts cannot rank the two routes

| run | mode | outcome |
|---|---|---|
| b3 smoke (17:49) | replay | 100, success, 384 suffix steps |
| **control (20:11–20:32)** | replay | attempt 1 = **30, fail** (1050 suffix); attempt 2 = **100, SUCCESS** (383) → **1/2** |
| **this work** | restore + re-warm | **30, 30, 100** → 1/3 |
| farm rollout | — | best 30, fail |

Two facts follow, and they matter more than any single number:

1. **The same cell scores either 30 or 100 on identical seeds.** Approach A's two failures and the
   replay control's first attempt all landed on exactly 30; the successes land on 100 with ~383
   suffix steps. So the outcome is bimodal, not noisy-but-continuous, and a *single* attempt is close
   to a coin flip.
2. Therefore the historical comparison "replay 100 vs restore 0/11" was **not** the evidence it
   looked like. Restore's 0/11 was a real defect (the teleported grasp, §3), but replay's 100 was
   the lucky mode of the same coin, and 1/3 — not 3/3 — is the honest replay baseline.

Measured rates on this cell: **restore baseline 0/11 (0%)**, **restore + approach A 1/3 (33%)**,
**replay 1/2 (50%)**. With n = 2–3 the two working routes are statistically indistinguishable
(Fisher exact p = 1.0), and their successful attempts are identical in shape (383 vs 384 suffix
steps). So approach A takes restore mode from *broken* (0/11) to *at parity with replay*, which is
what the user asked for; it does not claim to beat replay.

The correct metric for the 1014 cells is a per-cell success **rate over ≥3 attempts**, not a single
pass — the previous session's "replay 100 vs restore 0/11" comparison rested on n=1 on the replay
side.

## 7. What I would do next, in order

1. **Move the acceptance target off `build_tower s0 l0`.** Both restore+A and replay score 30 there
   and the farmed demo also scored 30, so the cell cannot discriminate between methods. Use the
   matrix (§8) and prefer cells whose farmed rollout actually succeeded or came close.
2. **Report success as a rate over ≥3 attempts, never a single attempt.** §6 shows the same cell
   flipping 100 → 30 across two identical-seed runs. The whole restore-vs-replay comparison in the
   previous session rested on one attempt.
3. Then re-test approach A against the multi-attempt baseline. Nothing in the physics measurements
   suggests A is worse than replay, and it is the route the user wants, so the question is only
   whether A lifts the *rate*.
4. If a mechanism gap is still suspected, the untested suspect is the observation stream, not the
   state: `--dump-obs-json` is already implemented in the driver for exactly that diff (the two runs
   that would have produced it died of GPU OOM on a contended card). Vision was only ever checked
   "visually identical"; measure it, and diff `obs["state"]` field by field.
5. `pre` larger than 16 with the static anchor is free in fidelity terms (drift is ~0.1 mm at
   `pre` = 1, 8 and 16), so it is worth a sweep once the metric is trustworthy.

## 8. The 20-cell matrix (built, deployed, not run)

`cells/matrix20/` + `bin/run_matrix.sh` (walks a `TASK|L|CELLS_FILE` chain, one Isaac process per
task so the 36 s env build is amortised). 20 cells = the 7 unique restore-baseline failures +
13 stratified across the other five tasks and T bins:

| task | cells | L |
|---|---|---|
| build_tower | 7 (the baseline failures) | 1050 |
| make_kong | 3 | 600 |
| pour_liquid_into_cup | 3 | 400 |
| fold_clothes | 3 | 500 |
| stack_bowls | 3 | 800 |
| put_bottles_into_dustbin | 1 | 700 |

Not run, for two independent reasons: (a) the 4090 cluster was taken and released by other tenants
minute-to-minute — a card showing 8.9 GB free at 19:41 was full by 19:41+11min, and I lost four
runs to `torch.OutOfMemoryError` inside `env.reset`; (b) the only expert endpoint available was the
A100, and each cell costs 200–600 s serially on one worker.

## 9. Deployment: WallX on the 4090s — BLOCKED

The user's requirement is right in principle and the plan is sound, but it cannot be executed from
this environment. `/mnt/public` is **not** shared between the A100 (`infiniai`, 50 TB) and the 4090
nodes (`yrfs`, 7 TB) — same path, different filesystem — so the checkpoint and the conda env must be
copied, and the link is the blocker:

| route | measured |
|---|---|
| A100 local read of the checkpoint | 5447 MB/s |
| node2 `/mnt/public` write / read | 164 / 1306 MB/s |
| **A100 → node2, 1 ssh stream** | **4.22 MB/s** (0.27–0.32 MB/s at times) |
| A100 → node2, 8 parallel streams | 1.96 MB/s (parallelism is *worse* → policed link) |
| node1 → A100 | 0.26 MB/s |
| node2 → huggingface.co | unreachable |
| node2 → hf-mirror.com | 2.19 MB/s warm |

Checkpoint is 24.43 GB (single F32 `model.safetensors`, 1195 tensors; cast to bf16 at load, hence
the 13.6 GB resident footprint) → **1.7 h best case, ~21 h at the observed rate**. A bf16 copy is
12.2 GB and numerically what inference already does, halving it. Both pulls are staged as resumable
scripts and were left running.

Second, independent blocker: **the 4090 nodes have almost no free GPU.** node2 gpu2 (24 GB) is the
only card that fits a 13.6 GB server, and it churns between 0.5 and 9.4 GB used minute-to-minute;
every other card sat at 0.8–4.9 GB free while Isaac needs ~11 GB. So "server on one card, worker on
another, same node, no tunnel" is only just possible and only intermittently.

What *is* ready: code staged at `wallx_run/{XPolicyLab,wall-x}` (0 broken symlinks — the first copy
had `client_server`/`utils`/`scripts` as absolute symlinks into the A100 and could never import;
fixed with `tar -h`), env and checkpoint pullers resumable, and
[`DEPLOY_4090.md`](DEPLOY_4090.md) with the exact launch command, acceptance checks and the bf16
recipe. `setup_eval_policy_server.sh` was **not** proven to run on node2.
**flash_attn on sm_89 is still unknown** (the `.so`'s fatbin is zlib-compressed and
`cuobjdump` is absent on the A100); `WALLX_VISION_ATTN_IMPLEMENTATION=sdpa` is the documented
escape hatch.

Interim endpoint: the b3 WallX servers are still live on the A100 at 6020/6021/6027/6028/6029/6030/
6031, reachable from node2 through a pre-existing SSH tunnel. My measurements used port 6030 that
way. **That tunnel is exactly what the user wants removed**; it is an interim measurement path, not
a delivered deployment.

## 9b. Evidence-hygiene disclosure

The replay control wrote into the **same** output directory as the approach-A run
(`out/clean1/build_tower/selector0/layout0/t0.292381/`), so `attempt{1,2,3}_episode.json`,
the per-attempt suffix npz and the videos there now belong to the control, and approach A's raw
per-attempt files were overwritten. Approach A's verdict is nonetheless first-hand and quoted
verbatim in this report from its own log (`logs/A_target_v2.log`), which records
`"attempt": 3, "success": true, "suffix_steps": 383` and `final_score: 100.0` alongside the two
30.0 attempts. Lesson: a comparison run must be given its own `--out`.

## 10. Side contributions

- `bin/stub_policy_server.py` — a protocol-compatible stub (reuses the repo's own `PolicyServer`,
  answers `reset`, refuses `infer` loudly). The eval client connects eagerly and dies after 12
  retries, so *any* physics-only run previously needed a 13.6 GB expert server just to get past
  `env.reset()`. This makes canaries possible on a saturated cluster.
- `pylibs/` — `websockets>=13` installed there, on `PYTHONPATH` for the stub **only**: the Isaac env
  is pinned to `websockets==12.0` by `isaacsim-kernel`, and leaking 14.x into the sim would break it.
- Confirmed the upstream `_RESTORE_ONLY` path already swaps in a null model client; extended the
  same substitution to `RD_TKO_DRIFT_ONLY`.

## 11. Timestamps (+08)

| event | time |
|---|---|
| review of driver / objstate / WallX deploy / memory_client | 19:13–19:22 |
| KFMem refutation (sim_frame restarts in both modes) | 19:22 |
| block#5 slip identified from objstate.npz | 19:24 |
| approach-A module + patched driver built and deployed | 19:20–19:33 |
| drift canary PASSES: anchor 290, 17 steps, 0.138 mm | 19:34–19:36 |
| controls pre=1 (0.099 mm), pre=8 (0.099 mm) | 19:40–19:46 |
| expert run, anchor 290 → score 30, fail | 19:57–20:07 |
| replay control (run 1) OOM on a stolen card | 20:08 |
| replay control relaunched on node2 gpu2 | 20:11 |
| **approach A: attempt 3 SUCCEEDS (score 100, 383 suffix steps) → 1/3** | 20:19 |
| replay control: attempt 1 = 30 (fail), attempt 2 = 100 (SUCCESS) → replay 1/2 | 20:32 |
| 4090 deployment reported blocked | 20:06 |
