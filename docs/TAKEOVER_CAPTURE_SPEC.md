# 接管采集规范（Takeover Capture Spec）

> 版本 v1 · 2026-11-21
> 起因：203 格接管数据无法逐帧重渲，因为**接管时刻的物体状态从未被记录**。
> 这是一个**录制规范**缺口，不是算法问题。按本规范采集后，所有任务都可逐帧重渲。

---

## 0. 一句话

**在接管开始的那一刻（restore 之后、专家第一条动作执行之前），dump 一份完整物体状态；
之后每一帧不必存（可以用动作重放推出来），但**接管起始状态必须存**。**

---

## 1. 为什么必须存

接管 rollout 的 suffix 里只有：动作、机械臂关节、末端位姿。
**没有**液体粒子、布料粒子、刚体位姿。

而 farm 里现成的 `objstate.npz` 是**原策略**轨迹的逐帧状态 ——
按接管后相同的控制步对齐，两条轨迹在 >0.1 rad 的关节角上就分叉了，
所以用现有归档逐帧重渲只能复现**原策略分支**，复现不出专家接管画面。

**结论：接管画面要么用当时录的 mp4（有幽灵），要么必须有当时的物体状态。**
存一次状态（约几百 KB/格）就能解决全部 620 格的逐帧重渲问题。

---

## 2. 采集什么

在 restore 完成、专家动作开始前，dump 一个 **`objstate_takeover.npz`**：

```
必需的（与现有 objstate.npz 同 schema，但只存 1 帧 + 速度）:
  rigid_names / rigid_inst_names      JSON list[str]
  rigid_pos       (n, 3)   f32   世界位置
  rigid_quat      (n, 4)   f32   世界四元数（scalar-first wxyz）
  rigid_linvel    (n, 3)   f32   ★ 必须有
  rigid_angvel    (n, 3)   f32   ★ 必须有

  art_names / art_max_dof
  art_pos         (a, dof) f32
  art_vel         (a, dof) f32   ★ 必须有

  garment_names / garment_root (g, 7)
  garment_<i>_points (P, 3) f32
  garment_<i>_vel    (P, 3) f32  ★ 新增（现有 schema 没有）
  ★ 布料速度可由相邻帧差分估，但**直接存更快更准**

  fluid_names
  fluid_<i>_particles (P, 3) f32
  fluid_<i>_vel       (P, 3) f32  ★ 新增（现有 schema 没有）
  ★ 实测: (P[k]−P[k−1])/0.04 可把下一步位置误差 8.12mm → 4.33mm RMS
    直接存比差分更准（差分在 40ms 间隔内的碰撞/加速会有瞬时误差）

  robot_names / robot_arm_width / robot_grip_width
  robot_arm_pos / robot_arm_vel / robot_grip_pos / robot_grip_vel

  meta: switch_step · anchor_step · task_L · E_frame · policy · seed · utc
```

**倒液额外必须存（关键，实测发现）**
```
fluid_<i>_isosurface_points      (V, 3)  f32   ★ 渲染用的液面网格顶点
fluid_<i>_isosurface_faces       (F, 3)  int32 ★ 面索引
```
原因：粒子位置换了，但**渲染仍在用上一帧的 Isosurface 网格缓存**。
只走一个 4ms 物理子步就能刷新，但会引入 0.038–0.154 mm RMS 位移。
**冻结状态直接渲染**必须有自己的网格，才能做到零位移。

**叠衣额外建议**
```
garment_<i>_isosurface_*  若该 SDK 版本有布料等值面，同样存
```
实测：USD `points` 能逐点读回，但零步进截图的布形与原 rollout 在三机位对照中仍有差异。

---

## 3. 存在哪、怎么命名

```
<out>/<policy>/<pass>/<task>/selector<N>/layout<M>/t<T>/
    attempt<N>_objstate_takeover.npz     ★ 本规范新增
    attempt<N>_suffix.npz                （已有：动作 + 机械臂状态）
    attempt<N>_episode.json              （已有）
    attempt<N>_drift.json                （已有）
    attempt<N>_cam_{head,left_wrist,right_wrist}_success.mp4  （已有）
```

在 `attempt<N>_episode.json` 里加一行引用，便于校验：
```json
"objstate_takeover": {"path": "attempt2_objstate_takeover.npz",
                      "sha256": "…", "n_rigid": 8, "n_fluid": 1,
                      "n_particles": 6072, "has_velocities": true,
                      "has_isosurface": true}
```

---

## 4. 校验（采集时刻就该做，失败就重采）

```
① 位置回读一致: restore 后立刻从 PointInstancer / USD 回读，
   与 objstate_takeover.npz 逐点比较，要求 max|Δ| == 0
② 速度被采用:   注入后走 1 个 4ms 物理子步，检查粒子位移方向与量级
   （实测: X 方向 +1 m/s → 首个子步推进 3.699 mm）
③ Isosurface:   恢复后第一次截图必须与归档网格一致（不能是上一轮的缓存）
④ 一步一致性:   P0 == 归档；步进 1 步后 P1 与 objstate 的 k+1 行比较
   （这是判断"恢复对不对"的最强判据）
```

---

## 5. 有了这份状态之后，接管数据怎么用

```
逐帧重渲流程（无需 policy server）:
  restore(objstate_takeover.npz)      <- 刚体+articulation+布料+流体+机器人 全部含速度
  → 一次性刷新渲染（FXAA 全程 · 走 1 个物理子步刷 Isosurface）
  → **重放录好的专家 suffix 动作**（真物理，不用模型）
  → 逐帧采集 3 机位
  → 用 RoboDojo 判定器评估

★ 若重放通过 RoboDojo 判定 => 这一段就是**合法的接管 rollout**，
  画面正确、物理自洽，可以直接用（相当于把老数据"重生成"一遍）
★ 若不通过 => 说明 restore 仍不忠实，该格标记待查
```

**实测已支持这条路**：
- 刚体类（build_tower / stack / putb / make_kong）：重放复现 `success=True`、`steps` 一致，画面干净
- 倒液：重放本身就能判 success（已观察到），加入速度与液面刷新后画面显著改善
- 叠衣：USD points 能逐点读回

---

## 6. 存量数据怎么办

```
刚性任务（build_tower / stack_bowls / put_bottles / make_kong）:
  已经用 restore+replay 重渲完毕，画面可用（FXAA 全程 · gate 通过）

倒液 / 叠衣（203 格）:
  接管起始物体状态**从未记录** → 无法忠实重渲
  -> 保留原片
  -> 或按 §5 重放 + RoboDojo 判定，把"通过判定的重放"当作新生成的合法 rollout
     （注意：这是**新数据**，不是原数据的忠实复现，必须标注区分）
```

---

## 7. 改动清单（实施时）

```
1. objstate.py
   - 给 garment / fluid 增加 *_vel 记录（差分即可，或直接读求解器）
   - 新增 fluid_<i>_isosurface_points / _faces 记录
   - 新增 snapshot_takeover(env, step, path) 便捷函数（只存 1 帧 + 速度 + 等值面）

2. takeover_restore.py（及 vpp2 / bt / wallx 三个 driver）
   - restore 之后、第一条专家动作之前调用 snapshot_takeover()
   - 把路径与 sha256 写进 episode.json
   - 校验 §4 四条，任一失败则 episode 标记 capture_invalid

3. 交付 README
   - 增补 §采集规范指针
   - 下次交付的数据集说明里写明 has_objstate_takeover 的比例
```
