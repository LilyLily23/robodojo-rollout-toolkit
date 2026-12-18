
## 11. arm4 · pour + fold 全量重放重生成（2026-11-23 · `regenerated_replay`）

**一句话**：把 `pour_liquid_into_cup`（145）+ `fold_clothes`（127）= **272 格**全部用「恢复接管状态 → 重放录制的专家 suffix → 真判定 → FXAA 全程采集」重跑了一遍，**发布 224 格**、扣下 48 格。发布格的原片已 move 到 `_old/`，`meta.json` 新增 `rerender` 块，标签 **`regenerated_replay`**。

### 11.1 这是**新生成的合法 rollout**，不是原 episode 的忠实复现

切换帧（switch frame）之后**没有 ground truth**：接管时刻的物体状态从未按`TAKEOVER_CAPTURE_SPEC.md` 采集过。本次重放从 farm 归档 `objstate.npz` 的第 `switch_step` 行恢复（刚体位置/速度、机器人关节精确），**唯一估计量是液体速度** —— 用归档 40 ms 采样的后向差分`(P[k]−P[k−1])/0.04` 估计（实测把下一步位置误差 8.124 mm 降到 4.329 mm）。所以这段视频是**物理自洽、挣到了真判定、画面干净的新数据**，不能当成「把原录像修好了」。

- 真判定来自 `run_reward()` 谓词（`_verdict_eval/fixed/real_verdict.py`），不是 `episode.json.success` 那个「没触发失败条件」的假标志。
- 与重跑前的台账相比，真判定**翻转**：pass→fail 14 格、fail→pass 29 格（后者里有的因为画面不过而未发布）。翻转集中在 pour 的液体谓词与 fold 的布料几何这两类（台账里本来就标 medium/low confidence）。

### 11.2 配方（`meta.json` → `rerender.recipe`）

| 项 | 值 |
|---|---|
| recipe | `fxaa_full_clip + estimated_fluid_velocity + surface_refresh` |
| 抗锯齿 | 全程 FXAA（DLAA 有时域历史，会把幽灵带回来） |
| 液体速度 | `--estimate-fluid-velocity`（归档后向差分，**估计值**） |
| 液面网格 | `--refresh-surface`（1 个 4 ms 无动作子步刷新 Isosurface 缓存） |
| 动作 | 重放录制的专家 suffix；**不重放 π0.5 prefix** |
| 起点 | 恢复 cell 记录的 `anchor_step`，按录制动作 rewarm 到 `switch_step`，再重放 suffix |
| 规格 | 640×480 · 25 fps · 3 机位，帧数 == `suffix_steps` |

### 11.3 结果

| | n |
|---|---:|
| 重跑 | **272** |
| **发布** | **224** |
| 扣下：重放后真判定 fail | 46 |
| 扣下：画面不过（dFrac > 0.05 / 帧数或解码问题） | 2 |

按任务 × pass：

| task | pass | 重跑 | 发布 | 扣下 |
|---|---|---:|---:|---:|
| fold_clothes | clean1 | 65 | 54 | 11 |
| fold_clothes | clean2 | 62 | 57 | 5 |
| pour_liquid_into_cup | clean1 | 70 | 56 | 14 |
| pour_liquid_into_cup | clean2 | 75 | 57 | 18 |

**画面**（发布格，头相机 box x240-420 / y264-300，frac(grey>150)）：

```
新片 f0        mean 0.243   max 0.9386
参考 rollout 帧 mean 0.2485   max 0.9381
原片 @switch帧  mean 0.2433
delta(新-参考)  mean -0.0055  min -0.14  max 0.034
frames_to_clean mean 0.43 median 0.0 max 25  (f0 即清零 214/220)
f0..f40 仍高于参考的帧数 mean 3.69/41
f0 全画面 NCC mean 0.9388 min 0.5785 · MAD mean 7.22
```

> 注意：多数 fold 格 box 里本来就没有亮像素（f0 = 0），所以 **delta 才是判据**；`ncc_f0`/`mad_f0` 是本次新增的描述性指标（f0 是唯一有等价参考的帧）。

**关节跟踪**：median 0.00019979476928710938 rad · p90 0.0008068084716796875 · max 0.0902719497680664（n=272）。
**驱动耗时**：median 55.150000000000006 s · mean 62.6 s（n=272，不含每格 45–56 s 的 Kit/env 构建）。

**接管状态采集**：`capture_state` = present 0 · absent 272。

本次**没有**任何一格的 `capture_state: present`：`objstate.py` 已在 2026-11-22 23:48 加入 `RD_TKO_CAPTURE` / `snapshot_takeover()`，但**离线重放驱动 `_verdict_eval/fixed/rerender_arm4.py` 没有调用点**，所以重放路径采不到。接管状态采集仍是未完成项（需要在驱动里加一个 env-gated 调用点）。

### 11.4 每个 cell 的改动范围

```
<cell>/attempt<N>_cam_{head,left_wrist,right_wrist}_success.mp4   <- 新片（同名）
<cell>/_old/attempt<N>_cam_*_success.mp4                          <- 原片（move，从未删除）
<cell>/meta.json                                                  <- 新增/更新 rerender 块
best_of_3.json / *_suffix.npz / *_episode.json / *_drift.json     <- **未改动**
```

`rerender` 块新增字段：`capture_state`（`present|absent`）· `attempt` · `ghost_metric.ncc_f0` / `mad_f0` · `provenance`（明写「不是忠实复现」）。

### 11.5 复算口径

```
ghost: 串行/随机访问逐帧 seek+read（4 路并行解码曾误解码 13 格）
  new f0 = 新片第 0 帧；ref = 原 rollout 的对齐帧 round(switch * nf/sr)
  gate: delta <= 0.05（<=0.02 = pass，否则 pass_relaxed）且真判定 pass 且无帧数/解码问题
真判定: _verdict_eval/fixed/real_verdict.py（run_reward 谓词，reward > 1-1e-3）
台账: RERENDER.tsv（gate, ghost before/after, note=regenerated_replay）
      REAL_VERDICT.tsv（old_gate, real_reward, real_verdict, note）
      CHECKSUMS.sha256（620 个 meta.json）
```
