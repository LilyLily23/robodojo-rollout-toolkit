# OBJSTATE —— `objstate.npz` 的录制、加载与恢复

> 目标：让接管进程**不用 replay 前缀**，直接把新搭好的场景"传送"到 rollout 的第 k 步状态，
> 使专家看到的第一帧就和录制视频的第 k 帧对得上。
>
> [历史源码](scripts/objstate.py)包含刚体渲染同步修复，MD5 为 `6f2d8fe1e6703c28de1d410d7b04ef58`。后期实际回放还包含渲染预热后恢复刚体速度的补步，见 [1126 v6 运行材料](scripts/replay_1126_v6/README.md)。

r1 倒液 `selector2/layout31` 的原始 `objstate.npz` 存在固有的 ZIP CRC 错误，影响 `rigid_pos.npy`。文件原样保留，SHA256 为 `0ea5f7fbad3009874708bd5a168c85ef34cb73726ab3982edf6ca6bda23bc6d5`。恢复候选应排除这一文件。 [原始状态文件](data/farm_clean_r1/pour_liquid_into_cup/selector2/layout31/objstate.npz)

---

## 0. 30 秒版本

```python
import numpy as np
z = np.load("data/farm_clean_r1/build_tower/selector0/layout0/objstate.npz", allow_pickle=False)
k = int(np.flatnonzero(z["step_idx"] == 307)[0])      # 找 step 307 这一行
print("robot L arm joints:", z["robot_arm_pos"][k, 0]) # (6,)
print("block#5 xyz      :", z["rigid_pos"][k, 5])      # (3,)
```

```bash
python3 scripts/objstate_demo.py data/farm_clean_r1/build_tower/selector0/layout0/objstate.npz 307
```

---

## 1. `objstate.npz` 里有什么

### 1.1 历史样例（`data/farm_clean_r1/build_tower/selector1/layout35`，1050 步）

```
step_idx          (1050,)        int32     采样的 step 号，1..L
meta              ()             <U293     JSON 字符串
rigid_names       ()             <U184     JSON list[str]，与数组行序对齐
rigid_inst_names  ()             <U104     JSON list[str]，原始 inst_name（仅供调试）
art_names         ()             <U2       JSON list[str]，articulation
art_inst_names    ()             <U2       JSON list[str]
art_max_dof       ()             int32     最宽 articulation 的 dof 数（其余 NaN 补齐）
garment_names     ()             <U2       JSON list[str]
fluid_names       ()             <U2       JSON list[str]
robot_names       ()             <U49      JSON list[str]，如 ["left_arm_joint_state","right_arm_joint_state"]
robot_arm_width   ()             int32     每条臂的关节数（本 cell = 6）
robot_grip_width  ()             int32     每个夹爪的自由度数（本 cell = 2）
rigid_pos         (1050, 8, 3)   float32   世界位置
rigid_quat        (1050, 8, 4)   float32   世界四元数，**scalar-first wxyz**
rigid_linvel      (1050, 8, 3)   float32   线速度 m/s
rigid_angvel      (1050, 8, 3)   float32   角速度 rad/s
robot_arm_pos     (1050, 2, 6)   float32   2 条臂 × 6 关节位置
robot_arm_vel     (1050, 2, 6)   float32   2 条臂 × 6 关节速度
robot_grip_pos    (1050, 2, 2)   float32   2 个夹爪 × 2 指位置
robot_grip_vel    (1050, 2, 2)   float32   2 个夹爪 × 2 指速度
appearance        ()             <U202     JSON：光照/材质快照（restore_appearance 用）
```

**没有 `art_*` / `garment_*` / `fluid_*` 数组**，因为 build_tower 既没有 articulation、也没有布料和液体。
这些键是**按需出现**的（见 §1.3），**不要假设键固定**。

### 1.2 `meta` 解码后

```json
{"quat_convention": "wxyz",
 "n_steps": 1050,
 "particle_every": 1,
 "task": "build_tower", "selector": 1, "layout": 35,
 "replay_traj": null,
 "record_every": 1,
 "objstate_steps": null,
 "robot_keys": ["left_arm_joint_state", "right_arm_joint_state",
                "left_ee_joint_state", "right_ee_joint_state"]}
```

`robot_keys` 里有 4 个但 `robot_names` 只有 2 个：`*_ee_joint_state` 是末端夹爪，被拆到
`robot_grip_*` 数组里了。

### 1.3 schema 随任务变（实测，每任务抽 1 个 cell）

| task | 步数 | 文件大小 | rigid | articulation | garment | fluid | robot |
|---|---:|---:|---:|---:|---|---|---:|
| `build_tower` | 1050 | 0.4 MB | 8 (block) | — | — | — | 2 |
| `fold_clothes` | 454 | **47.9 MB** | 0 | — | 1 件（9665 点） | — | 2 |
| `make_kong` | 600 | 0.5 MB | 22 (mahjong) | — | — | — | **3**（2 臂 + support_arm0） |
| `put_bottles_into_dustbin` | 477 | 0.1 MB | 4 (bottle) | — | — | — | 2 |
| `stack_bowls` | 416 | 0.1 MB | 3 (bowl) | — | — | — | 2 |
| `pour_liquid_into_cup` | 400 | **25.1 MB** | 2 (bottle+goblet) | — | — | 1 池（6072 粒子） | 2 |

- **布料**：多出 `garment_0_points (K, 9665, 3)` + `garment_root (K, n, 7)`
- **液体**：多出 `fluid_0_particles (Kp, 6072, 3)` + `fluid_step_idx (Kp,)`（`Kp` 可能 ≠ `K`，用 `particle_step_index()` 查）
- **make_kong**：多出 `task_support_qlen` / `task_support_qtimes` / `task_support_checked`（支撑臂轨迹），
  且 `robot_arm_pos` 是 `(K, 3, 7)`（3 条臂 × 7 关节）

> 这就是为什么 fold_clothes 的 objstate 是 48 MB 而 putb 只有 0.1 MB —— **布料和液体是主要体积来源**。

### 1.4 语义要点

- **`rigid_*` 同时覆盖 rigid 和 kinematic dynamic**：两者共用一对数组，靠 `rigid_names` 区分（`rigid/...` vs `dynamic/...`）。
- **`rigid_quat` 是 wxyz**（scalar-first），和 Isaac `get_world_pose()` / `set_world_pose()` 一致，**恢复时不需要转换**。
- **object 的 key 不是 `inst_name`**。`LayoutManager` 里有个进程级计数器，`inst_name` 最后一段 `<cat>_<model_idx>_<counter>` 每个进程都不一样。
  所以 key 用的是 **`"<type>/<category>/<model>#<occurrence>"`**（按 layout 的 spawn 顺序生成，对给定 `(task, selector, layout)` 是确定的）。
  `rigid_inst_names` 只用来 debug，**千万别拿它当主键**。
- **桌子（table）不录**：静态夹具，reset 不动。

---

## 2. 录制

### 2.1 farm 脚本怎么产生它

```bash
python farm_rollout_objstate.py \
    --task build_tower --selector 0 --layout 0 --L 1050 \
    --server <port> \
    --objstate --objstate-every 1
```

| flag | 默认 | 含义 |
|---|---|---|
| `--objstate` | off | 打开录制，写 `<ep>/objstate.npz`（和 `traj.npz` 同级） |
| `--objstate-every` | `1` | **每个 env step 都录一行** |
| `--objstate-particles-every` | `1` | 液体粒子每几步抽一帧 |
| `--objstate-steps` | 空 | 稀疏录制（如 `"180,270,360,450"`），生产上用这个压体积 |

r1/r2 的原始采集使用 `--objstate --objstate-every 1` 逐步录制。该命令为历史采集驱动用法。

### 2.2 索引约定（很重要）

- `step_idx` 是 **1..L**，**不是 0..L−1**。实测 `step_idx[0] == 1`，`step_idx[-1] == L`。
- 语义：`step_idx = k` 表示**执行完 k 个 env step 之后**的状态。
- 可恢复的最早一步是 step 1，对应历史标签的 `T_step = max(1, E−25)`。
- 逐步录制时 `len(step_idx)` 等于 `episode.json.steps`。视频可额外记录首尾帧，读取时应分别使用实际视频帧数和 `step_idx`。

`load_objstate()` + `step_index()` 是官方查行方式：

```python
data = objstate.load_objstate("objstate.npz")
row  = objstate.step_index(data, 307)     # -> 数组下标；不存在会 KeyError 并打印可用范围
```

不要自己 `np.searchsorted` / `k-1` —— 稀疏录制时行号 ≠ step 号。

---

## 3. 加载（最小可运行，不需要 Isaac）

[命令行示例](scripts/objstate_demo.py)只依赖 NumPy。也可直接读取对应的状态数组：

```python
import numpy as np, json

def load(path):
    z = np.load(path, allow_pickle=False)
    d = {k: z[k] for k in z.files}
    for k in ("rigid_names", "rigid_inst_names", "art_names", "art_inst_names",
              "garment_names", "fluid_names", "robot_names"):
        if k in d:
            d[k] = json.loads(str(d[k]))
    if "meta" in d:
        d["meta"] = json.loads(str(d["meta"]))
    return d

d = load("data/farm_clean_r1/build_tower/selector1/layout35/objstate.npz")
k = int(np.flatnonzero(d["step_idx"] == 307)[0])

print("step", int(d["step_idx"][k]))
for i, name in enumerate(d["rigid_names"]):
    p = d["rigid_pos"][k, i]; q = d["rigid_quat"][k, i]
    v = d["rigid_linvel"][k, i]
    print(f"  {name:32} pos={p.round(4)} quat={q.round(4)} |v|={np.linalg.norm(v):.4f}")
for i, name in enumerate(d["robot_names"]):
    print(f"  {name:32} q={d['robot_arm_pos'][k, i].round(4)}")
    print(f"  {name+' (grip)':32} g={d['robot_grip_pos'][k, i].round(4)}")
```

输出示例（build_tower s1 l35，step 307）：

```
step 307
  rigid/block/block#0              pos=[...] quat=[...] |v|=0.0000
  ...
  left_arm_joint_state             q=[...]
  right_arm_joint_state            q=[...]
```

---

## 4. 恢复进 Isaac

### 4.1 历史 Isaac 驱动参数

下面的参数用于原始 Isaac 环境中的历史驱动。交付提供了 [后期 v6 运行材料](scripts/replay_1126_v6/README.md)。

```bash
python takeover_wallx_objstate.py \
    --task build_tower --selector 0 --layout 0 \
    --restore-objstate data/farm_clean_r1/build_tower/selector0/layout0/objstate.npz \
    --restore-step 307 \
    --restore-settle 0 \
    [--restore-skip garment,fluid] \
    [--restore-warmup 8]
```

| flag | 默认 | 含义 |
|---|---|---|
| `--restore-objstate` | — | npz 路径 |
| `--restore-step` | — | 恢复到第几步（**必须 ≥ 1**；不给会 `SystemExit`） |
| `--restore-settle` | **0** | 传送后推进几步物理。**生产必须是 0** |
| `--restore-skip` | 空 | 跳过某些类型（如 `garment`） |
| `--restore-warmup` | 8 | **纯渲染**预热遍数（不推进物理） |

### 4.2 内部流程（`_restore_scene_to_step`）

1. `load_objstate()` → `step_index(step)` 定位行
2. 清空 `control_queue`（**不要**调 `control_manager.reset()`：它会把 `prev_control` 也清掉，
   `update_current_missing_ctrl_info` 在 make_kong 上会 `KeyError: 'support_arm0_joint_state'`）
3. `restore_objstate(..., strict=True)` —— 先写 pose 再写 velocity（这样运动中的物体保留速度），
   然后 articulation、布料粒子，最后机器人关节 + **关节 target 一起钉住**（否则位置控制器会把臂拽回初始位）
4. `restore_task_state()` —— 任务私有状态（make_kong 的支撑臂轨迹）
5. `warm_render_state(env, 8)` —— 纯渲染 8 遍，让渲染流的时间历史收敛（实测 strong-diff 0.31 % → 0.18 % → 0.11 %）
6. `--restore-settle 0` ⇒ **物理一步都不走**

`strict=True` 是**必须**的：半恢复（布料对了、臂没对）产生的后缀"看起来合理但全错"，正是这个模块要消灭的失败模式。

### 4.3 渲染同步修复（关键）

**症状**：restore 之后 `get_world_pose()` 回读**误差 0.000000**，但**画面不动**——第一帧还是 reset 后的初始场景。

**根因**：`restore_objstate()` 用的是 `isaacsim.core.prims.RigidPrim.set_world_pose()`，
它**只写 PhysX tensor view**，写完直接 `return`，**不写 USD prim**
（源码 `isaacsim/core/prims/impl/rigid_prim.py:249-303`）。
本项目 `use_fabric=False`（运行期实测 `/physics/fabricEnabled=false`、`_fabric_iface=None`），
Hydra 渲染读的是 **USD**，而 USD 只在 `simulate()`（物理 step）里由 PhysX 回写。
`--restore-settle 0` ⇒ 传送后到第一次渲染之间**没有任何物理 step** ⇒ 画面停在旧位置。

`sync_sim_to_usd()` 里那句 `physx_interface.update_transformations(True, True)`
在这个 build（CPU 后端 + 关 fabric）**静默无效**：不抛异常、返回值也是成功，但 USD 误差和渲染帧都不变。

**修复**：在 `restore_objstate()` 里，把刚写进物理的 `(position, quat)` **同时直接写进 USD xform**
（`xformOp:translate` / `xformOp:orient`，按父级世界变换换算成 local）。新增 `write_render_pose()`。
不推进物理，第 0 帧即对齐。

**实测证据**（`put_bottles s1/l41` · step 200 · `cam_head`）：

| 指标 | 修复前 | 修复后 |
|---|---:|---:|
| NCC（峰值，±20 帧窗，vs 录制 frame 204） | 0.9252 | **0.9963** |
| 强差异像素占比（\|Δgray\|>30） | 2.976 % | **0.100 %** |
| 物理 `get_world_pose()` 误差 | 0.000000 m | 0.000000 m |
| **USD prim 世界位置误差** | **0.569547 m** | **0.000000 m** |

两个"0.000000"并存的阶段正是这个 bug 的全部迷惑性：物理**是**对的，USD **是**错的。

**只镜像刚性体**。布料和 articulation **不要**镜像：

- 布料走 `_set_cloth_points()` 直接写 USD `points`（渲染源），本来就对；再叠一层 root xform 会**更差**
  （实测 `fold_clothes s0/l0 step 200`：ncc 0.9958 → 0.9890，strong-diff 0.28 % → 2.53 %）。
- 机械臂 restore 后 USD 已经是对的（实测左臂区域 strong-diff vs 视频 f0 = 0.2503、vs f204 = 0.0402）。

### 4.4 代码版本和后期速度恢复

[历史补丁](scripts/objstate_fix.diff)描述从较早基线增加刚体渲染镜像的改动，[历史源码](scripts/objstate.py)已包含这项改动。在较早基线的 `objstate.py` 所在目录可用 `patch --dry-run -p1 < /path/to/objstate_fix.diff` 检查适用性。该版本先写刚体速度，再同步渲染位姿。后期已验收回放在渲染预热后再写一次刚体线速度和角速度，以保留恢复点的运动状态。实际调用顺序和运行依赖见 [1126 v6 运行材料](scripts/replay_1126_v6/README.md)。

---

## 5. 🔴 最重要的坑：teleport 恢复不了接触/求解器状态

### 5.1 现象

`build_tower s0 l0`、`L=1050`、`T=307`：restore 到 step 307 再让专家接管，
**11 次尝试 0 次成功**（score 0–10）。而 replay 同一 cell 能到 100。

### 5.2 根因

`objstate.npz` 记的是**状态向量**：pose + 线速度 + 角速度 + 关节位置/速度。
teleport 能把这些**逐位**写回去（所以 `max_pos_err = 0.0`，看起来完美）。

但 **PhysX 的接触/求解器状态不在状态向量里**：哪根手指在接触、穿透多深、solver warm-start 的累积冲量、约束图——**全都没有**。
teleport 之后场景只是"看起来一样"，物理上是**一次冷启动**。

而 step 307 恰好是一个**暴力的瞬态**：

| step | block#5 z | block#5 速度 | 说明 |
|---|---|---|---|
| 280–296 | 0.784 | 0.0003 | 块静置在桌上，夹爪闭合中（0.0440 → 0.0185） |
| 297–300 | 0.784 → 0.854 | 峰值 0.61 | 开始抬升 |
| **307** | **0.875** | **0.426** | **块在完全闭合的夹爪里打滑** |
| 308–320 | 0.87 → 0.84 | 最高 0.63 | 弹跳/继续滑 |
| 322+ | 0.842 | 0.005 | 稳定下来 |

接管点落在一个"打滑瞬态"上，不是"抓稳"上。teleport 复现了 pose 和 0.426 m/s 的速度，
但复现不了"哪根手指贴着块、穿透多少、solver 从什么状态 warm-start"。
差一次 solver 迭代，结果就不同——而这是搭塔任务，"块掉了"就**不可恢复**。

旁证（动作轨迹）：专家第一步的夹爪指令，replay 成功时是 **0.331**（闭合、以为手上有东西），
restore 失败时是 **0.9995**（全开、以为手上是空的）。同一个策略，对"手里有没有东西"的判断相反。

### 5.3 修法：从 `T−16` 往回找第一个**准静态**步

1. 从 `A = T − 16` 开始**往回走**，找第一个满足**准静态**的步：
   - **物体**线速度 ≤ **0.02 m/s**
   - **且** 角速度 ≤ **0.15 rad/s**
2. 在 `A` 处 restore
3. 把录制好的动作 `A … T−1` **通过真实物理**重新发一遍（re-warm）
4. 专家仍然在 **`T`** 精确接管

**为什么是两个分开的阈值**：一个**静止**的块仍然带着 ~0.074 rad/s 的 solver 抖动。
用单一混合阈值（作者的第一次尝试）**永远不会触发**，会静默退化成"选最平静的一步"。

**为什么只约束物体、不约束机械臂**：臂是位置控制的、target 被钉住了，臂在动不是危险；
**物体在动才是**。

这个 cell 上选出的是 **anchor 290**（`obj lin 0.0066, ang 0.0748`）——夹爪已闭合、场景静止——**只重放 17 步**，而不是 307 步。

### 5.4 实测

| anchor 模式 | anchor | 重放步数 | 最终最大物体误差 | 窗口内最大 | 末速度误差 | 最差物体 |
|---|---:|---:|---:|---:|---:|---|
| **static（pre=16）** | **290** | **17** | **0.138 mm** | 0.172 mm | 0.0026 m/s | block#5（打滑那个） |
| fixed（pre=1） | 306 | 1 | 0.099 mm | 0.099 mm | 0.0026 m/s | block#1 |
| fixed（pre=8） | 299 | 8 | 0.099 mm | 0.099 mm | 0.0034 m/s | block#1 |

**漂移 0.138 mm** —— 恢复出来的 rollout **就是**那条 rollout。

> 📌 **一个重要的负面结果**：漂移对**所有** anchor 都是 ~0.1 mm，包括混乱的 anchor。
> 所以 **pose/速度保真度并不能区分 anchor 好坏**，它单独也解释不了专家为什么失败。
> anchor 的价值不在"漂移更小"，而在"接触状态更接近可复现"。

### 5.5 结果与它的边界

| 跑法 | 结果 |
|---|---|
| b3 baseline（restore @307，无 re-warm） | **0/11** |
| **restore + anchor 290 + 17 步 re-warm** | **1/3**（30, 30, **100**） |
| replay 对照（307 步前缀） | **1/2**（30, **100**） |
| farm rollout 本身 | 30，fail |

**但这个 cell 是双峰的**：同 seed 下结果只会是 30 或 100。approach A 的两次失败和 replay 的第一次失败都正好是 30，
成功都是 100 且后缀 383 步（历史 replay 成功是 384 步）。所以：

- "restore 0/11 vs replay 100" **不是**它看起来的那个证据 —— replay 的 100 是同一枚硬币的幸运面；
- 诚实的 replay baseline 是 **1/2**，不是 1/1；
- 两者统计上**无法区分**（Fisher exact p = 1.0）；
- **正确的指标是每 cell ≥3 次尝试的成功率，不是单次 pass/fail。**

### 5.6 anchor 查找代码

```python
import numpy as np

def find_anchor(z, T, pre=16, v_lin=0.02, v_ang=0.15, start=None):
    """从 T-pre 往回找第一个准静态步（只看物体，不看机械臂）。

    v_lin / v_ang 必须是两个独立阈值：静置的块仍有 ~0.074 rad/s 的 solver 抖动，
    用单一混合阈值永远不会触发。
    """
    steps = z["step_idx"]
    lin = np.linalg.norm(z["rigid_linvel"], axis=-1)      # (K, n)
    ang = np.linalg.norm(z["rigid_angvel"], axis=-1)      # (K, n)
    lin_max = lin.max(axis=1)                             # (K,)
    ang_max = ang.max(axis=1)

    a = int(T - pre) if start is None else int(start)
    for s in range(a, 0, -1):
        k = int(np.flatnonzero(steps == s)[0])
        if lin_max[k] <= v_lin and ang_max[k] <= v_ang:
            return s, float(lin_max[k]), float(ang_max[k])
    return 1, float(lin_max[0]), float(ang_max[0])
```

```bash
# 历史驱动接口示例
# 用法：restore 到 anchor，再把 anchor..T-1 的动作重放一遍
RD_TKO_DRIFT_ONLY=1 python takeover_restore.py \
    --task build_tower --selector 0 --layout 0 \
    --restore-objstate data/farm_clean_r1/build_tower/selector0/layout0/objstate.npz --restore-step 307 \
    --restore-anchor-mode static \
    --restore-pre 16 \
    --restore-vel-thr 0.02 \
    --restore-ang-thr 0.15 \
    --restore-max-lookback 64
```

| flag | 默认 | 含义 |
|---|---|---|
| `--restore-anchor-mode` | `static` | `static` = 往回找第一个准静态步；其它值 = 固定 `T−pre` |
| `--restore-pre` | `16` | 从 `T` 往回走多少步开始找 |
| `--restore-vel-thr` | `0.02` | 物体线速度阈值 m/s |
| `--restore-ang-thr` | `0.15` | 物体角速度阈值 rad/s |
| `--restore-max-lookback` | — | 最多往回找多少步 |

> `RD_TKO_DRIFT_ONLY=1` 只做"恢复 + re-warm + 量漂移"，**不连策略服务器**，用来单独验证物理保真度。

---

## 6. ❌ 不要用"从 step 0 replay"

**仿真是有随机性的**（`env.reset(seed=[layout])` 会重新实例化场景：质量/密度/材质随机化、
`make_kong` 的 `np.random.choice(4)`、布料的 `rotate_rand`）。所以：

> **replay 出来的"接管点"不是真的那个接管点。**

即使关节能对到 ~6e-3 rad，**物体位姿是另一套**。你在 step 307 看到的画面、专家看到的状态，
都不是 arm2 录制时的那一个。这也是 `objstate` 这个模块存在的全部理由（模块 docstring 第一段就写了）。

**17 步 re-warm 不是 replay**：它从**一个被精确恢复的状态**出发，只补 17 步让接触/求解器收敛，
然后交接到 `T`。它和"从 0 replay 307 步"是两件完全不同的事。

---

## 7. 检查清单

- [ ] `--restore-step` **≥ 1**（0 不存在）
- [ ] `objstate.py` 是 **`6f2d8fe1e6703c28de1d410d7b04ef58`**（有 `write_render_pose`）
- [ ] `restore_objstate(..., strict=True)`
- [ ] `--restore-settle 0`（除非你明确要推进物理）
- [ ] 接管点不要落在暴力瞬态上 → 用 `--restore-anchor-mode static` 往回找静步
- [ ] 布料/articulation **不要**做 USD 镜像；只有刚性体要
- [ ] 判断 cell 好坏用 **≥3 次尝试的成功率**，不是单次
- [ ] 别用 `rigid_inst_names` 当主键
- [ ] 原始视频按 `episode.json.success` 的后缀读取，FLORA 对齐视频按索引中非空的 `video_*` 读取
