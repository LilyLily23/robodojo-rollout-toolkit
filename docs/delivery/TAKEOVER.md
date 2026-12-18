# 历史 arm2 接管点与当前数据入口

本文记录历史 FLORA 分析的接管点口径。当前人接管、VLA 和 CAP 的发布条目见 [接管数据索引](TAKEOVER_DATASETS.json)。当前 VLA 以 [VLA 交付说明](arm4/vla/README.md)和随数据发布的索引、源轨迹 SHA256 及执行记录为准。CAP 的相机、动作和状态语义见 [CAP 交付说明](arm4/cap/README.md)。

---

## 1. 历史接管点定义

对有 `E_frame` 的历史 arm2 记录，恢复步数按以下公式计算。共有 1,014 条有历史标签，其中一条标记为 `historical_only`。

```
T_step = max(1, E_frame − 25)
```

即**比估计的失败起点 E 早 25 步**。仿真 25 fps，所以 **25 步 = 1 秒**，也就是「失败发生前 1 秒接手」。

换算成归一化时间：

```
T_fraction = T_step / L_task
```

### 1.1 为什么 `max(1, …)` 而不是 `max(0, …)`

`objstate.npz` 的 `step_idx` 是 **1..L**（第一行是 step 1，没有 step 0），见 `OBJSTATE.md` §2。
所以**能恢复的最早 step 就是 1**。`T = 1` 表示恢复到执行完第一步后的状态。

> 📌 **JSON 字段与执行用的 T 有一个刻意的差别**：
> `flora_web_v3.json` 里 `switch_frame = max(0, E_frame − 25)`（E 规则原文就是这样，允许 0）；
> 而真正传给 `--restore-step` 的 `T_step = max(1, E_frame − 25)`。
> 两者**只在 `E_frame ≤ 25` 时不同**（0 vs 1）。做标签用 `switch_frame`，做恢复用 `T_step`。

### 1.2 `L_task`（任务预算）

| task | `L_task` |
|---|---:|
| `pour_liquid_into_cup` | **400** |
| `put_bottles_into_dustbin` | **700** |
| `build_tower` | **1050** |
| `make_kong` | **600** |
| `fold_clothes` | **500** |
| `stack_bowls` | **800** |

这 6 个值在 2034 条记录里**各自唯一、无冲突**（实测：每个 task 只对应一个 `task_L`）。
`L_task` 是原始任务的步数预算。历史驱动的专家步数预算见 §5。

---

## 2. E 的定义

```
1. switch = max(0, E − 25)
2. E_flora: 前 3 s（75 帧）内只接受「连续 > 2 s（> 50 帧）」的 failure；3 s 之后接受第一个 score ≤ 2
3. E_drop : 仿真 score_curve 里第一个比前一个点低的台阶，换算成帧
4. E = min(E_flora, E_drop)
```

对应到 `flora_web_v3.json` 的字段：

| 规则 | 字段 |
|---|---|
| 规则 2 | `E_flora`，使用修复后的 `frame_scores` |
| 规则 3 | `E_drop` |
| 规则 4 | `E_frame`，并记录来源 `E_source ∈ {both, flora, drop, none}` |
| 规则 1 | `switch_frame` |

实测一致性（2026-11-13）：

- `E_frame == min(E_flora, E_drop)`：**1085 / 1085** ✅（两者都有值的记录全部成立）
- `switch_frame == max(0, E_frame − 25)`：**1840 / 1840** ✅（`E_frame` 非 null 的全部成立）

`E_source` 分布（2034 条）：

| E_source | n |
|---|---:|
| `both`（flora 和 drop 都有，取小） | 1085 |
| `flora`（只有 flora 给得出） | 675 |
| `drop`（只有 drop 给得出） | 80 |
| `none`（整条都没测出失败） | 194 |

---

## 3. E/L 分布（arm2）

**总体（arm2 = 1036 条，`E_frame` 为 null 的 22 条计入第一档）**：

| E/L | n | 占比 | 累计 |
|---|---:|---:|---:|
| 0–20 % | 434 | **41.9 %** | 41.9 % |
| 20–40 % | 319 | **30.8 %** | 72.7 % |
| 40–60 % | 122 | **11.8 %** | 84.5 % |
| 60–80 % | 122 | **11.8 %** | 96.2 % |
| 80–100 % | 39 | **3.8 %** | 100 % |
| 合计 | 1036 | 100 % | |

**关键分位数**：

| 指标 | 值 |
|---|---|
| median **E/L** | **0.3162** |
| median **E_frame** | **210 帧 = 8.40 s** |

这两个中位数按有 E 的历史 arm2 记录计算（n = 1,014）。

### 3.1 分任务的 E 中位数（arm2，`E_frame` 为 null 计 0）

| task | n (arm2) | median E | median E/L |
|---|---:|---:|---:|
| `make_kong` | 260 | **13.88 s** | 0.578 |
| `build_tower` | 216 | **13.28 s** | 0.316 |
| `fold_clothes` | 169 | **7.92 s** | 0.396 |
| `stack_bowls` | 113 | **5.92 s** | 0.185 |
| `pour_liquid_into_cup` | 219 | **2.36 s** | 0.147 |
| `put_bottles_into_dustbin` | 59 | **2.36 s** | 0.084 |

在这一历史 arm2 样本中，麻将做杠、搭塔的 E 中位数均超过 13 秒。倒液和丢瓶的 E 中位数均为 2.36 秒。

---

## 4. `switch_frame / task_L` 分布

**在有定义的 1014 条 arm2 上**（`switch_frame` 非 null）：

| T/L | n | 占比 |
|---|---:|---:|
| 0–20 % | 429 | **42.3 %** |
| 20–40 % | 368 | **36.3 %** |
| 40–60 % | 99 | **9.8 %** |
| 60–80 % | 111 | **10.9 %** |
| 80–100 % | 7 | **0.7 %** |
| 合计 | 1014 | 100 % |

| 指标 | 值 |
|---|---|
| median **T** | **185 帧 = 7.40 s** |
| median **T/L** | **0.2924** |

若把 22 条没有 E 的也塞进第一档（n = 1036）：`43.5 / 35.5 / 9.6 / 10.7 / 0.7`。

### 4.1 `switch_frame = 0` 的 104 条记录

**104 条 arm2 的 `E_frame ≤ 25`**，因此 `switch_frame = 0`、`T_step = 1`：

| 情况 | n |
|---|---:|
| `E_frame == 0`（一开局就算失败） | 65 |
| `0 < E_frame ≤ 25` | 39 |
| **合计** | **104** |

按历史公式，这些记录对应原始执行的第一步之后。逐帧对照时请先检查 `media_alignment`。

### 4.2 22 条 arm2 没有接管点

`E_frame = null`（`E_source = none`）的 arm2 有 **22 条**：π0.5 跑完了整个预算、`rollout_success = false`，
但 FLORA 打分和 `score_curve` 都没测出"从好变坏"的台阶，所以**给不出 E**。

1,036 条历史 arm2 中，22 条 `E_frame` 和 `switch_frame` 为空。

---

## 5. 读取历史标签与执行记录

[历史分析索引](flora_web_v3.json)按 `id` 定位原始录制，筛选 `rollout_success == false` 可得到历史 arm2。逐帧分析还需筛选 `video_head != null`。从有值的 `E_frame` 直接计算 `max(1, E_frame - 25)` 可得历史恢复步。`switch_over_L` 是便于分桶的归一化标签。

旧版 `takeover_wallx_objstate.py` 从接管位置开始给专家分配完整的 `L_task` 步预算。当前发布的 VLA 拓扑与时间基请按随数据发布的执行记录读取，区分 `requested_switch_step` 与实际 `switch_step`。源轨迹的精确关联以轨迹 SHA256 为准。

历史运行环境和后期修复参考见 [1126 v6 运行材料](scripts/replay_1126_v6/README.md)及 [物体状态说明](OBJSTATE.md)。

---

## 6. 复算脚本

```python
import json, statistics
d = json.load(open("flora_web_v3.json"))
eps = d["episodes"]
arm2 = [e for e in eps if not e["rollout_success"]]
with_e = [e for e in arm2 if e["E_frame"] is not None]

def bins(vals):
    c = [0]*5
    for v in vals:
        c[0 if v < 0.2 else 1 if v < 0.4 else 2 if v < 0.6 else 3 if v < 0.8 else 4] += 1
    return c

print("E/L", bins([e["E_over_L"] or 0.0 for e in arm2]))
print("T/L", bins([e["switch_over_L"] for e in with_e]))
print("median E/L", statistics.median([e["E_over_L"] for e in with_e]))
print("median E s ", statistics.median([e["E_frame"] for e in with_e]) / 25)
print("switch==0 ", sum(1 for e in arm2 if e["switch_frame"] == 0))
print("no E      ", sum(1 for e in arm2 if e["E_frame"] is None))
```
