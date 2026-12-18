# ARMS —— arm1 / arm2 的构成

> 表中统计以 [2,034 条 FLORA 历史记录](flora_web_v3.json)为总体。原始 r1/r2 的 2,040 条录制及两条 `historical_only` 的差异见 [r1/r2 说明](R1_R2.md)。

---

## 1. 四个 arm 是什么

| arm | 定义 | 数据来源 | 交付入口 |
|---|---|---|---|
| **arm1** | π0.5 **自己跑成功**的 rollout（`rollout_success == true`） | π0.5 策略 + 仿真 | ✅ **有**（998 条） |
| **arm2** | π0.5 **自己跑失败**的 rollout（`rollout_success == false`），即接管的**恢复目标** | π0.5 策略 + 仿真 | ✅ **有**（1036 条） |
| **arm3** | 专家从初始状态自主执行 | 专家策略 | 历史实验定义 |
| **arm4** | 专家在接管点后继续执行 | 接管后缀 | [当前发布索引](TAKEOVER_DATASETS.json) |

一句话区分：

- **arm1** 是模型自主成功的录制。
- **arm2** = 「模型做错了」的样子 → 接管的**输入**（恢复任务的起点）。
- **arm3** 是专家从初始状态独立执行的对照。
- 历史 VLA **arm4** 设计从 π0.5 的接管状态继续执行。当前 arm4 范围和准入以发布索引为准。

> 历史打分记录中有 998 条 arm1 和 1,036 条 arm2。当前接管数据另见 [接管说明](TAKEOVER.md)。

---

## 2. 总量（实测）

| | n | 占比 |
|---|---:|---:|
| 总计 | **2034** | 100 % |
| **arm1**（`rollout_success == true`） | **998** | **49.1 %** |
| **arm2**（`rollout_success == false`） | **1036** | **50.9 %** |

`rollout_success` 没有缺失值（既不是 true 也不是 false 的：**0 条**）。

---

## 3. 分任务构成（实测，与参考值逐项一致 ✅）

| task | 总数 | arm1 | arm1 % | arm2 | arm2 % |
|---|---:|---:|---:|---:|---:|
| `put_bottles_into_dustbin` | 329 | **270** | **82.1 %** | **59** | **17.9 %** |
| `stack_bowls` | 330 | **217** | **65.8 %** | **113** | **34.2 %** |
| `fold_clothes` | 329 | **160** | **48.6 %** | **169** | **51.4 %** |
| `build_tower` | 329 | **113** | **34.3 %** | **216** | **65.7 %** |
| `pour_liquid_into_cup` | 329 | **110** | **33.4 %** | **219** | **66.6 %** |
| `make_kong` | 388 | **128** | **33.0 %** | **260** | **67.0 %** |
| **合计** | **2034** | **998** | 49.1 % | **1036** | 50.9 % |

趋势很干净：**`put_bottles_into_dustbin` 最好（82 % 成功）**，`stack_bowls` 次之（66 %），
**`build_tower` / `pour_liquid_into_cup` / `make_kong` 最难（成功 33–34 %）**。
`make_kong` 的 cell 数多（388）是因为它每个 pass 有 195 个 layout（其它任务 165 个）。

### 3.1 按 pass 拆

| pass | 总数 | arm1 | arm2 | arm1 % |
|---|---:|---:|---:|---:|
| `clean1` | 1017 | 511 | 506 | 50.2 % |
| `clean2` | 1017 | 487 | 530 | 47.9 % |

打分子集的两轮成功率相差 2.3 个百分点。

### 3.2 为什么是 2034 而不是 2040

2,040 个 cell 中有 6 个未打分，清单见 [r1/r2 说明](R1_R2.md)。
分任务看，被扣掉的正好是：`fold_clothes` −1（→329）、`make_kong` −2（→388）、
`pour_liquid_into_cup` −1（→329）、`build_tower` −1（→329）、`put_bottles_into_dustbin` −1（→329）、
`stack_bowls` −0（→330）。

---

## 4. 视频/标签的对应关系

可与原始录制关联的 2,032 条中，`video_head` 后缀与历史 arm 标签均一致。

| 后缀 | 含义 | 条数 |
|---|---|---:|
| `rollout_cam_*_success.mp4` | arm1 | 997 |
| `rollout_cam_*_fail.mp4` | arm2 | 1035 |

历史 arm 以 `rollout_success` 为准。原始 r1/r2 的实际结果以各 cell 的 `episode.json.success` 为准。

---

## 5. 每个 arm 的用途（给下游）

| 用途 | 用哪个 arm |
|---|---|
| 正样本 / SFT / 成功率统计 | arm1 |
| 恢复策略训练（给定失败前缀 → 救回来） | arm2（前缀）+ 已验收且来源匹配的 arm4 后缀 |
| 接管点标注 / 时机价值（timing value）研究 | arm2（`E_frame` / `switch_frame`） |
| upper bound 对照 | arm3（不在本数据集） |
| 「接管到底有没有用」的 A/B | arm2 vs arm4 |

1,036 条历史 arm2 中，1,014 条有 `E_frame` 和 `switch_frame`，22 条为空。使用原始录像做逐帧分析时请筛选可对齐记录。

---

## 6. 复算脚本

```python
import json, collections
d = json.load(open("flora_web_v3.json"))
eps = d["episodes"]
arm1 = [e for e in eps if e["rollout_success"]]
arm2 = [e for e in eps if not e["rollout_success"]]

print(len(eps), len(arm1), len(arm2))
for t, c in sorted(collections.Counter(e["task"] for e in eps).items()):
    a1 = sum(1 for e in eps if e["task"] == t and e["rollout_success"])
    print(f"{t:26} {c:4d} {a1:4d} {a1/c*100:5.1f}% {c-a1:4d} {(c-a1)/c*100:5.1f}%")
```
