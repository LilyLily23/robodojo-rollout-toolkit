# objstate — takeover without replay (object-state snapshot / restore)

**Problem.** Takeover used to be `env.reset(seed=[layout])` → replay the logged
VLA prefix actions → expert. But `reset()` **re-instantiates the scene** on this
backend (CPU physics): every non-articulation object is deleted and re-spawned
(`scene_manager.py:230-253`), which re-rolls mass/density/material
randomisation and `make_kong`'s `np.random.choice(4)`, then lets everything
settle for 340 physics steps. The replayed prefix therefore starts from
*different object poses* than the rollout it replays — measured on the old
pipeline: 92.8 % of frames match, 7.2 % do not (concentrated in make_kong /
pour). Robot joints are fine (~6e-3 rad); the objects are not.

**Fix.** Record every object's full physics state per step during the rollout
(`objstate.npz`), and in the takeover process *teleport* the freshly built
scene to that exact state instead of replaying the prefix.

* recorder: `timing_value_rd/objstate.py` (`ObjStateRecorder`) + `farm_rollout.py --objstate`
* restore:  `timing_value_rd/objstate.py` (`restore_objstate` / `restore_task_state`) + `takeover_wallx.py --restore-objstate`

---

## 1. Files / entry points

| file | change |
|---|---|
| `timing_value_rd/objstate.py` | **new** — recorder, npz format, stable object keys, restore, task-state fast-forward |
| `timing_value_rd/farm_rollout.py` | `--objstate --objstate-every --objstate-particles-every --objstate-steps --snap-steps --replay-traj`, writes `<ep>/objstate.npz` |
| `timing_value_rd/takeover_wallx.py` | `--restore-objstate --restore-step --restore-settle --dump-frames`, restore mode skips prefix replay; `RD_TKO_RESTORE_ONLY=1` = build+restore+dump+exit (canary) |
| `_objstate_wip/` | canary driver (`canary.sh`), frame gate (`gate.py`), API probe (`probe.py`), shared env bootstrap (`boot.py`) |

Existing behaviour is untouched unless the new flags are used:
`farm_rollout.py` without `--objstate` writes exactly the same files as before,
`takeover_wallx.py` without `--restore-objstate` replays the prefix as before.

## 2. `objstate.npz` format

One file per episode, next to `traj.npz`. `K` = recorded rows, `n` = number of
posed objects, `P` = particles per cloth / fluid.

```
step_idx              int32  (K,)              step k == state AFTER k env steps
rigid_names           json   list[str]         stable keys, order matches the arrays
rigid_inst_names      json   list[str]         raw prim leaf names (debug only)
rigid_pos             f32    (K, n, 3)         WORLD position
rigid_quat            f32    (K, n, 4)         WORLD quaternion, scalar-first (w, x, y, z)
rigid_linvel          f32    (K, n, 3)         world-frame linear velocity
rigid_angvel          f32    (K, n, 3)         world-frame angular velocity
art_names             json   list[str]
art_joint_pos         f32    (K, m, max_dof)   NaN-padded
art_joint_vel         f32    (K, m, max_dof)   NaN-padded
art_root              f32    (K, m, 7)         pos(3) + quat(4, wxyz)
garment_names         json   list[str]
garment_<i>_points    f32    (K, P, 3)         cloth particle positions, LOCAL (cloth-centre) frame
garment_root          f32    (K, g, 7)         pos(3) + quat(4, wxyz)
fluid_names           json   list[str]
fluid_<i>_particles   f32    (Kp, P, 3)        world particle positions
fluid_step_idx        int32  (Kp,)             particle rows are sampled every N steps
robot_names           json   list[str]         one entry per recorded arm
robot_arm_pos         f32    (K, r, max_arm)   arm joint positions   (NaN padded)
robot_arm_vel         f32    (K, r, max_arm)   arm joint velocities
robot_grip_pos        f32    (K, r, max_grip)  gripper joint positions
robot_grip_vel        f32    (K, r, max_grip)  gripper joint velocities
task_support_qlen     int32  (K,)              support-arm queue length (scripted tasks)
task_support_qtimes   int32  (K,)
task_support_checked  int32  (K,)
meta                  json   str               task/selector/layout/quat convention/...
```

**Quaternion convention: scalar-first `wxyz` everywhere** — the same thing
Isaac's `get_world_pose()` returns and `set_world_pose()` expects
(`isaacsim.core.prims` docs: "quaternion is scalar-first (w, x, y, z)"). No
conversion happens on the round-trip. `meta["quat_convention"] == "wxyz"`.

`rigid_*` holds both dynamic rigid bodies **and** kinematic `DynamicObject`s
(the latter with zero velocities). Tables are static fixtures and are not
recorded.

### Object identity (important)
`LayoutManager._object_id_counters` is a *process-global* counter, so the last
component of `inst_name` (`<cat>_<model_idx>_<counter>`) differs between
processes and **must not be used as a key**. Objects are keyed by

```
"<type>/<category>/<model>#<occurrence>"
```

built from the deterministic spawn order of the layout config, e.g.
`rigid/mahjong/mahjong_0#0`, `garment/Top_Long/Top_Long_4#0`. `restore` rebuilds
the same keys from the live scene and reports any recorded key it cannot find
(`missing`) — with `strict=True` (used by production) that raises instead of
silently producing a half-restored scene.

## 3. Restore semantics

Order: rigid poses+velocities → articulation joints+root → cloth particles+root
→ fluid particles → robots (joint state **and** joint targets, so the position
controller holds the restored pose) → task-side counters.

* `--restore-settle N` (default **0**). The restored state is already a legal
  rollout state, so no settling is needed; `N>0` advances physics by N steps and
  therefore makes suffix frame 0 correspond to rollout frame `switch+N`, which
  breaks the data-side alignment requirement. Keep 0 in production.
* Target-arm **and** scripted support-arm joints are restored: `make_kong`'s
  support franka is driven by a pre-recorded trajectory whose queue is drained
  10 entries per `take_action`, so `restore_task_state()` refills and drains the
  queue to the recorded length (otherwise the support arm restarts at step 0).
* `strict=True` raises if anything could not be restored. This is deliberate: a
  silent partial restore (e.g. cloth restored, arms not) yields frames that look
  plausible and are wrong.

## 3b. Two rendering gotchas that decide success (both fixed)

1. **The renderer reads USD, and PhysX only writes its state to USD while
   simulating.** A teleport done through the tensor API (`set_world_pose`,
   `write_joint_state_to_sim`, cloth `points`) only changes the *simulation*; the
   frame rendered right after it still shows the pre-teleport scene. Measured on
   make_kong: 9.6 % strong-diff even though every restore error was exactly 0.0.
   Fix: `PhysX.update_transformations(updateToFastCache=True, updateToUsd=True)`
   (`objstate.sync_sim_to_usd`) writes the state back to USD **without** stepping
   physics -> 0.31 %.
2. **Temporal denoising/TAA history.** The reference rollout frame comes from a
   steady render stream; the frame right after a teleport starts from a history
   recorded on the pre-teleport scene and carries a ghost. Fix:
   `objstate.warm_render_state(env, N)` renders N times (no physics, no video
   frames) after the teleport -> 0.31 % -> 0.18 % -> 0.11 % -> **0.04 %**
   (`--restore-warmup`, default 8).

Both keep `--restore-settle 0`, so suffix frame 0 stays aligned with the
rollout's switch frame.

## 4. Cost (measured on this 4090, CPU physics backend, headless)

| task | objects recorded | capture cost | `objstate.npz` |
|---|---|---|---|
| `fold_clothes` s1 l0 | 1 cloth (9487 particles) + 2 x5 arms | **0.83 ms/step** (cloth 0.75) | **51 MB / 500 steps** (102 KB/step) |
| `make_kong` s0 l3 | 22 mahjong rigid + 2 x5 + 1 franka | **1.18 ms/step** (p95 1.22) | **0.49 MB / 600 steps** (0.8 KB/step) |

Capture is a handful of tensor reads, so it does not slow the rollout
meaningfully (the 500-step fold episode ran in 143 s = 0.29 s/step, unchanged).

**Production size control:** only the takeover-grid steps are needed. Use
`--objstate-steps 180,270,360,450` (the exact `round(T*L)` grid) instead of
recording every step — e.g. 6 rows × 100 KB ≈ 0.6 MB/episode for fold_clothes
instead of 51 MB. `--objstate-every 2` is also supported.

## 5. 生产用法（复制粘贴即可跑）

先准备环境（每个新 shell 都要一次）:

```bash
export OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate RoboDojo
cd /media/star/Work/Sim/timing_value_rd          # 两个入口脚本都在这里
```

变量约定（下文命令统一用这几个变量，按实际格替换）:

```bash
TASK=stack_blocks; SEL=0; LAY=0; TT=0.6; L=550   # L = episode.json 里的 "steps"（nominal 步数）
TRAJ=/path/to/<task>/selector${SEL}/layout${LAY}/traj.npz   # 原始 rollout 的 traj.npz
EP=/path/to/<task>/selector${SEL}/layout${LAY}              # objstate.npz 写在这个目录
SWITCH=$(python3 -c "print(int(round($TT * $L)))")          # 接管步 = round(T*L)
```

### A. 给**已有** rollout 补录 objstate（不需要 VLA，最快 —— 全量补录用这个）

```bash
python farm_rollout.py --task "$TASK" --selector "$SEL" --layouts "$LAY" --server 1 \
  --out /tmp/objstate_rec --replay-traj "$TRAJ" \
  --objstate --objstate-steps "$SWITCH" \
  --headless --enable_cameras
# 产物: /tmp/objstate_rec/$TASK/selector$SEL/layout$LAY/{objstate.npz, traj.npz}
```
* `--replay-traj` = 纯动作 replay（bit-exact），**不需要 policy server**，也不需要 VLA。
* `--objstate-steps "$SWITCH"` 只存接管步（磁盘最省：布料 ~0.1 MB、刚性 ~1 KB/格）。
  一次覆盖多个 T 写成 `--objstate-steps 330,385,440`（`round(T*L)` 网格，**必须精确**）。
  想每步都存就去掉它、改用 `--objstate-every 1`（布料 ~100 KB/步，500 步 ≈ 50 MB/格）。
* `--out` 必须是本地目录（不要写进 `/mnt/public` 的 dataset）。补录只需要
  `objstate.npz` / `traj.npz` / `episode.json`；如果 `--out` 和仓库的
  `projects/RoboDojo/eval_result` 不在同一个文件系统（例如 `/tmp` 是 tmpfs），
  日志里会出现 `save_video failed: Invalid cross-device link` —— **对补录无害**
  （视频本来就不需要）。需要视频时把 `--out` 放到仓库同盘，或设 `RD_MEDIA_ROOT`。

### B. 正常 farm rollout 时直接录（policy 在线；objstate 与 traj 同目录）

```bash
python farm_rollout.py --task "$TASK" --selector "$SEL" --layouts 0-29 --server 6011 \
  --objstate --objstate-steps 330,385,440 \
  --headless --enable_cameras
# 每集多写 <out>/$TASK/selector$SEL/layout$LAY/objstate.npz
```

### C. 接管（生产 · restore 模式 · 完整 expert 流程）

```bash
python takeover_wallx.py --task "$TASK" --selector "$SEL" --layout "$LAY" --t "$TT" --L "$L" \
  --traj "$EP/traj.npz" \
  --restore-objstate "$EP/objstate.npz" --restore-step "$SWITCH" \
  --restore-settle 0 --restore-warmup 8 \
  --server <EXPERT_PORT> --headless --enable_cameras
# 产物: <out>/$TASK/selector$SEL/layout$LAY/t$TT/attempt*_episode.json
#       （"mode": "restore" + restore_report）+ 视频
```
* **`--restore-settle 0` 不要改**：suffix 第 0 帧必须等于 rollout 的 switch 帧。
* `--restore-warmup 8` 不要改：只渲染、不推进物理，消掉 denoiser 残影。
* batch 模式（`--cells-file`）照旧，每行仍是 `selector layout t traj`；同 task 下所有格都要有 objstate。

### C2. ⚠️ 重要：生产必须 **1 格 1 进程**（环境层 bug，与 objstate 无关）

实测：**同一个 Kit 进程里，第 2 次及以后的 `env.reset()` 渲染亮度会稳定 +20.6 灰阶**
（`env.obs_manager.capture_manager.reset()` 每次重建 tiled render product 却不销毁旧的，
HydraTexture prim 17 → 32 → 47，每次 reset +15；第 1 次 reset 的亮度才是与 rollout 录制一致的状态）。
`reload_background/room/table/lights` 单独调用都只 +0.0~0.17，与 dome/光照配置无关；
相机曝光/tonemap 属性两状态下完全相同。复现脚本：`_objstate_wip/probe_capture_reset.py`。

**后果与要求**：
1. **接管：1 格 1 进程**（`--cells-file` 每行单独起进程，或单格模式）。批量的第 2 格起会比 rollout 亮 ~20 灰阶，
   对象状态仍然精确，但 hist/NCC 会崩（hist≈0.48）。
2. **参考帧必须用"单 layout 新录制"的帧**（`--replay-traj --layouts <单个>` 或 `--snap-steps` 出的 PNG）。
   **不要拿旧的 batch farm media 当参考**：旧 farm 一个进程跑 30 个 layout，layout#1 起是"+21 亮"态，
   与新接管（暗/正确）比必然大偏差 → 会误判 FAIL。
3. **根因已修（2026-11-06，env 侧两个文件，见 §C2c）**：修完后同一格在不同 reset 次数下
   首帧灰度差从 **+20.6/次** 降到 **≤1.5**（1/3/5 次 reset 分别为 −1.49 / −0.71 / −0.24 灰阶），
   且单 layout 录制首帧与修前**完全一致**（ncc 0.999953 / strong 0.0000%）。
   → **批量模式现在也可以用了**（第 2 格亮度差 +0.45 灰阶），但仍建议 1 格 1 进程更稳。
4. 候选 patch 备选（**未采用**，会报错）：
   `projects/RoboDojo/env/camera_manager/capture/tiled_capture_manager.py` 的
   `TiledCaptureManager.reset()` 目前只调 `self.init_cameras()`，旧 tiled render products /
   cameras 全部泄漏 → 每次 reset 多 15 个 HydraTexture prim，第 2 次起切到 +20.6 灰阶的 product。
   建议改为**先 destroy 旧 `tiled_render_products` 再 `init_cameras()`**：
   ```python
   def reset(self):
       for rp in getattr(self, "tiled_render_products", []):
           try: rp.destroy()
           except Exception: pass
       self.tiled_render_products = []
       for attr in ("tiled_cameras", "cameras", "camera_names", "camera_prim_paths"):
           obj = getattr(self, attr, None)
           if isinstance(obj, (list, dict)): obj.clear()
       self.init_cameras()
   ```
   替代方案：创建后立刻把 `omni:rtx:post:aa:autoExposureMode` / `exposure` /
   `exposureMultiplier` 固定成第 1 个 product 的值；验收标准 = 连续两次
   `capture_manager.reset()` 渲染亮度相同（`_objstate_wip/probe_capture_reset.py`）。
   > **实测说明**：这个"先 destroy 再 init"的版本在本机 Isaac 5.1 上**会崩**：
   > detach+destroy 之后再 attach 时 `rep.AnnotatorRegistry` 抛
   > `AnnotatorRegistryError: Annotator rgb is not attached to any render products`。
   > 实际采用的修法是等价但安全的：**soft reset 时若 camera prims 未变就不重建**
   > （`_cameras_need_rebuild()`），见下面 §C2c。

### C2c. 已应用的 env 侧修复（2026-11-06）

| 文件 | 改动 | 效果 |
|---|---|---|
| `env/camera_manager/capture/tiled_capture_manager.py` | 新增 `_cameras_need_rebuild()`；`reset()` 在 camera prims 未变时直接 return（不再重复 `init_cameras()` 追加 render product） | 去掉"第 2 次 reset 起画面 +20.6 灰阶" |
| `env/scene_manager/scene_manager.py` | `delete_fixture_prims("Room")` 现在同时尝试 `<env>/Room` 和 `<env>/Rooms`（实际 prim 是复数 `Rooms`，原来删除是 no-op） | 去掉"每次 reset 多叠一个可见房间"（+118 prims，约 +5.6 灰阶/reset） |

两个文件都做了备份（`/tmp/tiled_capture_manager.py.bak_*`、`/tmp/scene_manager.py.bak_*`）。
验证（insert_tubes s0 l10 switch=300，参考帧=单 layout 录制）：

| 进程内 reset 次数 | 首帧均值灰度 | 与参考帧差 | ncc | strong |
|---|---|---|---|---|
| 录制进程（修前/修后） | 104.25 / 104.26 | +0.01 | 0.999953 | 0.0000 % |
| 接管 1 次 | 102.76 | **−1.49** | 0.99758 | 0.0221 % |
| 接管 3 次 | 103.54 | **−0.71** | 0.99761 | 0.0156 % |
| 接管 5 次 | 104.01 | **−0.24** | 0.99757 | 0.0156 % |

修前：每次额外 reset +20.6 灰阶（试点看到 +40 = 约 2 次额外 reset）。
复现/回归脚本：`_objstate_wip/probe_capture_reset.py`、`probe_reset2.py`；
`RD_TKO_EXTRA_RESETS=N` 可在接管进程里模拟"已经 reset 过 N 次"。

> 仍存在（不影响画面亮度）：CPU 分支 `RigidObject.destroy()/GeometryObject.destroy()` 只把 prim
> 隐藏而不删除，`rigid`/`geometry` prim 数仍每次 reset 增长（3 次后 68→134→200 / 72→141→210）。
> 可见性为 invisible，实测不影响亮度；30+ layout 的长进程内存/速度可能受影响，属遗留项。

### C2b. 批量接管（**仅在根因修复后可用**）—— `--restore-objstate-dir`

```bash
python takeover_wallx.py --task "$TASK" --L "$L" --server <EXPERT_PORT> \
  --cells-file cells.txt --restore-objstate-dir <OBJSTATE_ROOT> \
  --restore-settle 0 --restore-warmup 8 \
  --out <OUT>  --headless --enable_cameras
```
* `cells.txt` 每行仍是 `selector layout t traj`（与旧 batch 完全一样，不用加字段）。
* **不要传 `--restore-step`**：batch 每个格 T 不同，`switch_step` 会**按该格的 `t` 和 `--L` 自动算** `round(t*L)`。
* objstate 路径自动拼，支持两种目录约定（先找后者不存在时用前者）：
  1. `<OBJSTATE_ROOT>/<task>/selector<S>/layout<L>/t<t>/objstate.npz`
  2. `<OBJSTATE_ROOT>/<task>/selector<S>/layout<L>/objstate.npz`  ← `farm_rollout.py --out` 直接产出的就是这个
* 单格时也可以用 `--restore-objstate auto --restore-step -1`：从 `--traj` 同目录找 `objstate.npz`。
* 缺 objstate 的格**会报错并跳过该格**（`CELLFAIL`，batch 继续跑后面的格），日志里有 `objstate lookup ... MISSING`。

### D. 只验证 restore（无 expert server，gate/抽查用）

```bash
RD_TKO_RESTORE_ONLY=1 python takeover_wallx.py --task "$TASK" --selector "$SEL" --layout "$LAY" \
  --t "$TT" --L "$L" --traj "$EP/traj.npz" --server 1 \
  --restore-objstate "$EP/objstate.npz" --restore-step "$SWITCH" \
  --restore-settle 0 --dump-frames /tmp/frames \
  --headless --enable_cameras
# /tmp/frames/selector${SEL}_layout${LAY}/t${TT}/attempt1_step${SWITCH}_restored.png
```

### E. 一条龙最小示例（录 + restore + gate；已在本机用 stack_blocks 验证）

```bash
_objstate_wip/minimal.sh stack_blocks 0 0 0.6 550 \
  /media/star/Work/Sim/timing_value_rd/farm/stack_blocks/selector0/layout0/traj.npz
# 最后一行: restored  ncc=0.99xx  strong=0.0x%  verdict PASS/border/FAIL
# 完整 canary（含旧 replay 基线 + settle 诊断）: _objstate_wip/canary.sh <同样参数>
```

### F. 已逐条实测过的命令（本机）

| 命令 | 实测格 | 结果 |
|---|---|---|
| A（replay 补录） | insert_tubes s2 l0 switch=300 | 99 s、objstate.npz **4.8 KB**（3 rigid + 2 臂，只存 1 步） |
| D（restore-only） | insert_tubes s2 l0 switch=300 | 3/3 rigid `0.000 m`、2 臂 `0.000 rad`、USD sync + warmup 8、PNG 已导出 |
| E（minimal.sh 一条龙） | stack_blocks s0 l0 switch=330 | objstate **8 KB**；gate **ncc 0.998698 / strong 0.0130 %** |
| C2（batch + `--restore-objstate-dir`，不传 `--restore-step`） | insert_tubes s2 l0 t0.6 | 自动 `switch_step=300`、路径查找命中、restore `3/3 rigid 0.000 m`；**但第 2 格起亮度 +21（见 C2），生产禁用批量** |
| `--restore-objstate auto --restore-step -1` | insert_tubes s2 l0 t0.6 | 从 traj 同目录命中 objstate、restore 同前 |
| C（完整 expert 接管） | — | 本机连不到 expert server，**未实测**；结构风险点（控制队列 / prev_control）已由 `RD_TKO_REPLAY_NEXT` continuation probe 覆盖（mk 3 步：0.026/0.018 %；fold 2 步：0.052/0.018 %） |

### G. 常见错误 → 排查

| 现象 | 原因 / 处理 |
|---|---|
| `KeyError: objstate: step 330 not recorded; available 1..550` | 录制网格里没这个 step。`--objstate-steps` 必须精确等于 `round(T*L)`；或改成每步录 |
| `RuntimeError: objstate restore incomplete for row ...` | **strict 保护触发**（有东西没恢复成功）。看上一行 `WARN n objects not found`：常见是 record/restore 的 (task, selector, layout) 不一致，或该 layout 在 reset 时不稳定被重试成了别的场景 → 重录这一格 |
| `ConnectionError: failed to connect after N attempts ... policy server` | 无 expert server 时忘了 `RD_TKO_RESTORE_ONLY=1`；或 `--server` 端口不对 |
| 帧全黑 / 没有 vision | 少了 `--headless --enable_cameras`（两个都要） |
| 强差异 2~10%（和旧法一样） | 用的是旧版 takeover：确认日志里有 `[objstate] PhysX -> USD transformation sync done` 和 `render warm-up`；缺任一条就是没走修复路径 |
| 首帧比 ref 晚一帧 | `--restore-settle` 不是 0 |
| `KeyError: 'support_arm0_joint_state'`（make_kong） | 旧版 restore 调了 `control_manager.reset()`；本版只清队列，升级脚本即可 |
| restore 后物体在原位 / 手臂在新位（画面半对半错） | PhysX→USD 没同步（或自己写 `set_world_pose` 却没调 `update_transformations`） |
| reset 抛 `All scene Unstable Error!` | 与 objstate 无关的既有行为：换 layout，或依赖 farm 的 `UNSTABLE_FAILS` 跳过 |

> 小抄：**"只改了物理、画面没变" → 查 `PhysX.update_transformations(True, True)`；
> "差一点点灰（ncc 0.99x / strong <0.2%）" → 是外观随机化残差，查 `--restore-warmup`（默认 8、只渲染不推进物理）。**

## 6. Canary gate (`_objstate_wip/canary.sh`, `gate.py`)

The canary re-records a rollout with `--replay-traj` (bit-exact action replay,
so the recorded objstate belongs to the same trajectory) and compares the
takeover frame against a **lossless PNG** of the rollout frame at the switch
step (video frames are H.264 — never use them for this gate).

* record  : `--snap-steps switch,switch+1,switch+2` → `frame_stepNNNN_ref.png`
* baseline: old replay mode in a fresh process → `..._replay.png`
* restore : `--restore-objstate --restore-settle 0` → `..._restored.png`
* gate    : NCC (160×120 grey) and *strong diff* = fraction of pixels with
  |Δ|>30 after each frame is downscaled to 320×240 grey and normalised to
  `(x-mean)/std*45+128`

Production gate: `restored vs ref[switch]` → **NCC ≥ 0.999, strong ≤ 0.2 %**.
Diagnostic: `settled(N) vs ref[switch+N]` checks that velocities really reached
PhysX (a bad velocity restore would show up as a much larger strong diff).

## 7. Known caveats

* CPU backend only for cloth: cloth state is written through the USD `points`
  attribute (that is what `GarmentObject.reset()` writes and what
  `SingleClothPrim._get_points_pose()` reads). OnGPU the code falls back to
  `_cloth_prim_view.set_world_positions()` with world positions — untested here
  (this project runs physics on CPU).
* `FluidObject` is disabled when physics runs on CUDA
  (`scene_manager.py:344`), and the canary tasks have no fluid. The fluid path
  is implemented (`get_particle_positions` / `set_particle_positions`) but
  unexercised.
* `GarmentObject.get_state()` returns only the root pose (7 values) — the
  particle array has to be read separately; do not confuse the two.
* The recorder does not store randomized *appearance* (light/background/object
  colour). This is the residual after a perfect state restore: the canary
  diff-images show only faint edges and the remaining gap is a ~1.3 grey-level
  global brightness/colour offset (NCC 0.9959-0.9979 instead of 0.999, while the
  strong-diff stays at 0.02-0.10 %). Recording the resolved light/background
  parameters would be the next step if NCC >= 0.999 is a hard requirement.
* Do **not** call `control_manager.reset()` after `env.reset()` in the restore
  path: it wipes `prev_control`, and the first `take_action` then raises
  `KeyError: 'support_arm0_joint_state'` on make_kong. The restore path only
  drains the control queues.
* The full expert takeover path (restore -> WallX policy) has not been exercised
  here because no expert policy server was reachable from this machine: the
  canary uses `RD_TKO_RESTORE_ONLY=1` (build + restore + dump frames + exit) and
  a `RD_TKO_REPLAY_NEXT=k` continuation probe (restore + resend k recorded
  actions). Do one live end-to-end smoke cell before switching a production
  queue over.
