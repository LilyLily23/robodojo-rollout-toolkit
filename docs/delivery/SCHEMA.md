# SCHEMA —— `flora_web_v3.json` 字段说明

> 顶层结构：`{"generated": str, "stats": {...}, "episodes": [ ... 2034 ... ]}`
> `generated` = `"2026-11-13"`；`episodes` = **2034** 条；id **无重复**。
> 本文统计覆盖全部 2,034 条历史 FLORA 打分。原始 r1/r2 有 2,040 个 cell，其中 2,032 条可与打分关联，2 条只保留历史打分，另有 6 条无 FLORA 打分。详见 [r1/r2 说明](R1_R2.md)。

---

## 1. 顶层

| key | 类型 | 值 |
|---|---|---|
| `generated` | str | `"2026-11-13"` |
| `stats` | dict | 见 §4 |
| `episodes` | list[dict] | 2034 条，每条见 §2 |

---

## 2. 单条 episode

### 2.1 标识

| 字段 | 类型 | 示例 | 说明 |
|---|---|---|---|
| `id` | str | `"clean1_build_tower_s0_l0"` | `"{pass}_{task}_s{selector}_l{layout}"`，**全局唯一**，就是主键 |
| `pass` | str | `"clean1"` / `"clean2"` | 第几遍采集；对应 `farm_clean_r1` / `farm_clean_r2` |
| `task` | str | `"build_tower"` | 6 个任务之一 |
| `selector` | int | `0` / `1` / `2` | 3 个 selector |
| `layout` | int | `0..64` | 每个 selector 下，麻将做杠有 65 个 layout，其余任务各有 55 个。 |

### 2.2 视频 / 帧

| 字段 | 类型 | 说明 |
|---|---|---|
| `num_frames` | int | 历史打分录制的帧数，等于 `len(frame_scores)`；有视频链接的 2,032 条也等于所链接的三路视频帧数。 |
| `fps` | float | **全部为 25.0**（2034/2034 ✅） |
| `video_head` | str \| null | 头部相机 mp4 的交付相对路径 |
| `video_left_wrist` | str \| null | 左腕相机 mp4 的交付相对路径 |
| `video_right_wrist` | str \| null | 右腕相机 mp4 的交付相对路径 |
| `media_alignment` | str，可省略 | `historical_only` 表示录制与 Slurm 原始视频不同，三路路径均为 `null`。省略表示可与所链接的原始视频对齐。 |

视频路径格式为 `data/farm_clean_r{1,2}/<task>/selector<k>/layout<n>/rollout_cam_<view>_<fail|success>.mp4`。路径相对于交付根目录。

> 三路视频**时长完全一致**：抽样 120 个 cell（每任务每 pass 10 个）× 3 路 = 360 个 mp4，
> `ffprobe -count_frames` 结果 **120/120 三路帧数相同**。

### 2.3 打分

| 字段 | 类型 | 说明 |
|---|---|---|
| `mean_score` | float | `frame_scores` 的均值，四舍五入至四位小数，范围 1–3 |
| `worst_score` | int | `min(frame_scores)`，取值为 1、2 或 3 |
| `frac_failure` | float | `mean(frame_scores == 1)`，四舍五入至四位小数 |
| `frame_scores` | list[int] | 长度 == `num_frames`；取值 ⊂ {1,2,3}。**已修复版**（见 §3） |
| `frame_scores_raw` | list[int] | 同上长度；官方 FLORA 原始输出，**带拼接瑕疵**（见 §3） |
| `stitch_fixed` | bool | **2034/2034 全为 `true`**：该条已做拼接修复 |
| `frames_changed` | int | `frame_scores` 相对 `frame_scores_raw` 改了多少帧 |

`frames_changed` 实测：总 **46,640** 帧被改，占全部 **1,124,471** 帧的 **4.15 %**；
**1328 / 2034** 条被改过；单条最多改 **122** 帧；均值 22.9；有 706 条一帧没改。

全局：`mean_score` 均值 **2.4154**，`frac_failure` 均值 **0.2735**，`worst_score` 分布 `{1: 1530, 2: 237, 3: 267}`。

### 2.4 失败点 E 与接管点

| 字段 | 类型 | 空值数 | 说明 |
|---|---|---:|---|
| `E_frame` | int \| null | **194** | 最终失败起点（帧）= `min(E_flora, E_drop)`。null = 整条没测出失败 |
| `E_over_L` | float \| null | 194 | `E_frame / task_L` |
| `E_flora` | int \| null | **274** | 规则 2 给出的 E |
| `E_drop` | int \| null | **869** | 规则 3 给出的 E（`score_curve` 第一个下降台阶） |
| `E_source` | str | 0 | `both`（两种方法均有候选，1085）/ `flora`（仅 FLORA，675）/ `drop`（仅模拟器，80）/ `none`（均为空，194） |
| `switch_frame` | int \| null | 194 | **`max(0, E_frame − 25)`**（= 接管点标签；执行时用 `max(1, ·)`，见 `TAKEOVER.md` §1.1） |
| `switch_over_L` | float \| null | 194 | `switch_frame / task_L` |
| `task_L` | int | 0 | 任务预算：pour 400 · putb 700 · build_tower 1050 · make_kong 600 · fold_clothes 500 · stack_bowls 800 |
| `E_frame_flora_only` | int \| null | **71** | 对修复前 `frame_scores_raw` 应用规则 2 的诊断结果 |

`E_frame_flora_only` 与 `E_flora`：都在的 1760 条里 **1348 条完全相等**，其余差值中位数 0、平均绝对差 **13 帧**。
`E_frame_flora_only` 覆盖更全（只有 71 个 null），但**最终 E 用的是 `E_frame`**，不要拿它替代。

### 2.5 标签

| 字段 | 类型 | 说明 |
|---|---|---|
| `rollout_success` | bool | **true = arm1（998）**，**false = arm2（1036）**。无缺失 |

`rollout_success` 来自历史打分录制。可关联的 2,032 条均与 `video_*` 的后缀一致。原始数据的成功与失败以 `episode.json.success` 为准。

---

## 3. `frame_scores` vs `frame_scores_raw` —— 拼接瑕疵

### 3.1 现象

官方 FLORA 的 `stitch_dense` 在**最后一段 clip 的 anchor 不落在 10 s 采样格点上**时，会把相邻段的分数错位拼接，
导致相邻帧分数**剧烈抖动**：一条本来平稳的曲线出现大量 3→1→3→1 的锯齿。

用「相邻帧分数变化次数 / 分钟」量化：

| 序列 | flips | flips/min |
|---|---:|---:|
| `frame_scores_raw`（官方） | **33,184** | **44.27** |
| `frame_scores`（修复后） | **4,147** | **5.53** |

**降了 8.00 倍**。总时长 749.6 分钟（1,124,471 帧 @ 25 fps）。

### 3.2 修复方法

`rescore_stitch.py --method tail`：**纯后处理**，不重新跑模型、不重新看视频——
只把**最后一段 clip 的 tail** 按正确 anchor 重新对齐，再重算该段覆盖的帧分数。

- `stitch_fixed = true` 标在**全部 2034 条**上；
- `frames_changed` 记录该条实际改动的帧数（706 条为 0）；
- 交付的 `flora_raw_v3.jsonl` 中 `frame_scores` 与分析索引的 2,034 条修复后分数逐位一致。

### 3.3 该用哪个

**用 `frame_scores`。** `frame_scores_raw` 只用于复现/审计。
`E_flora` 使用修复后的 `frame_scores`，`E_frame_flora_only` 保存修复前诊断结果，`E_drop` 使用模拟器的 `score_curve`。

---

## 4. `stats` 块

```json
{"total": 2034, "with_E": 1840, "criterion": "...", "by_pass": {...},
 "E_source": {...}, "by_task": {...}}
```

| key | 含义 | 实测 |
|---|---|---|
| `total` | episode 总数 | 2034 == `len(episodes)` ✅ |
| `with_E` | `E_frame` 非 null 的条数 | **1840**（= 2034 − 194） ✅ |
| `criterion` | 中文说明：E 规则原文 + 拼接修复说明 | 字符串 |
| `by_pass` | `{"clean1": 1017, "clean2": 1017}` | 合计 2034 ✅ |
| `E_source` | `{"both":1085,"flora":675,"drop":80,"none":194}` | 合计 2034 ✅ |
| `by_task` | 每任务 `{total, with_E, mean_score, E_buckets}` | 见下 |

`by_task` 逐任务（`total` 与 `episodes` 实数一致 ✅）：

| task | total | with_E | mean_score |
|---|---:|---:|---:|
| `build_tower` | 329 | 328 | 2.691 |
| `fold_clothes` | 329 | 321 | 2.498 |
| `make_kong` | 388 | 270 | 2.489 |
| `pour_liquid_into_cup` | 329 | 264 | 1.903 |
| `put_bottles_into_dustbin` | 329 | 327 | 2.478 |
| `stack_bowls` | 330 | 330 | 2.420 |

`E_buckets` 是每任务内 `E_over_L` 的五档直方图（`0-0.2 / 0.2-0.4 / 0.4-0.6 / 0.6-0.8 / 0.8-1.0`）。
`pour_liquid_into_cup` 的 `mean_score` 最低（**1.903**），和它 66.6 % 的失败率一致。

> `stats.by_task[*].total` 统计该任务 FLORA 的全部打分录制，包含成功与失败。按 `rollout_success` 可筛选历史 arm1 或 arm2。

---

## 5. 快速自检

```python
import json, numpy as np
d = json.load(open("flora_web_v3.json")); eps = d["episodes"]
assert len(eps) == 2034 and len({e["id"] for e in eps}) == 2034
for e in eps:
    fs = np.array(e["frame_scores"])
    assert len(fs) == e["num_frames"]
    assert abs(fs.mean() - e["mean_score"]) < 2e-3
    assert int(fs.min()) == e["worst_score"]
    assert abs(float((fs == 1).mean()) - e["frac_failure"]) < 2e-3
    assert e["stitch_fixed"] is True
    if e["E_frame"] is not None:
        assert e["switch_frame"] == max(0, e["E_frame"] - 25)
        assert abs(e["E_over_L"] - e["E_frame"] / e["task_L"]) < 1e-4
print("ok", len(eps))
```
