# E_RULES —— E 点是如何计算的

> E 使用 FLORA 的逐帧分数和模拟器的 `score_curve` 离线计算，发布值保存在 [分析索引](flora_web_v3.json)。[计算脚本](scripts/compute_E.py)可从交付文件复算。

---

## 1. 为什么 episode.json 里没有 E

`episode.json` 是**仿真器写的**，它只知道仿真自己的事：

```
episode.json 字段: task selector layout steps success final_score
                   score_curve episode_end wall_s server_port
```

仿真结束后离线生成 FLORA 逐帧打分（`frame_scores`），再生成 `flora_web_v3.json` 中的 E 字段。

**`score_curve` 是有的** —— 这是 E_drop 那一半的输入，就在 episode.json 里。

---

## 2. 四个公式（用户原话，逐字实现于 `scripts/compute_E.py`）

```
1  switch_frame = max(0, E_frame − 25)          # 25 帧 = 1 秒，提前 1 秒交接
2  E_flora : 前 3 秒（75 帧）只接受「从这里开始连续 >2 秒（>50 帧）score≤1」的起点；
             3 秒之后，第一个 score≤2 就被接受
3  E_drop  : 模拟器 score_curve 里第一个「比前一个点低」的 step，
             换算成帧 = round(step × num_frames / steps)
4  E_frame = min(E_flora, E_drop)               # 真 E
```

**关键点**：`score≤2` 就是 `suboptimal`，`score≤1` 就是 `failure`。
（这是用户定的规则，`score∈{1,2} 等价于 S`，不要改。）

### 代码（`scripts/compute_E.py`）

```python
def e_flora_user_rule(scores, fps):
    n = len(scores)
    t3 = int(round(3 * fps))              # 75
    need_open = int(round(2 * fps)) + 1   # >2s == >50 帧
    for i in range(min(t3, n)):           # 前 3 秒
        if scores[i] <= 1:
            j = i
            while j < n and scores[j] <= 1:
                j += 1
            if j - i >= need_open:
                return i                  # 连续 failure 够长，才接受
    for i in range(t3, n):                # 3 秒之后
        if scores[i] <= 2:
            return i                      # 第一个 suboptimal 就接受
    return None

def first_drop_step(curve):
    prev = None
    for step, value in curve:
        if value is None:
            continue
        if prev is not None and value < prev:
            return step
        prev = value
    return None
```

---

## 3. `flora_web_v3.json` 里与 E 有关的字段

| 字段 | 含义 |
|---|---|
| `E_frame` | **真 E** = min(E_flora, E_drop)，单位帧 |
| `E_over_L` | `E_frame / task_L`，以任务预算步数为分母|
| `E_flora` | 只用 FLORA 规则算出的 E |
| `E_drop` | 只用 score_curve 算出的 E |
| `E_source` | 真 E 来自哪一边：`flora` / `drop` / `both`（两种方法都有候选，取较早者）/ `none` |
| `switch_frame` | `max(0, E_frame − 25)` ← **接管点** |
| `switch_over_L` | switch_frame / L_task |
| `task_L` | 任务预算步数（pour 400 · putb 700 · bt 1050 · mk 600 · fold 500 · stack 800）|
| `E_frame_flora_only` | 诊断字段，对修复前逐帧分数应用 FLORA 规则的结果 |
| `frame_scores` | 修复后的逐帧分（E_flora 的输入）|
| `frame_scores_raw` | 未修复的逐帧分（诊断用）|

---

## 4. `E_source = none` 是什么意思

`E_frame is None`，即**这条 episode 没有可用的失败起点**。共 194 条：

```
172 条 rollout_success = True
 22 条 rollout_success = False
```

这 22 条历史失败记录的 `E_frame` 和 `switch_frame` 为 `null`。历史上有 E 的成功记录也保留 E。

---

## 5. 6 个任务的 E 分布（n=1840 有 E 的 episode）

### 总览

| 任务 | n | E 中位(帧) | E 均值 | E/L 中位 | E/L 均值 | switch/L 中位 |
|---|---:|---:|---:|---:|---:|---:|
| stack_bowls | 330 | 135 | 149.4 | 0.169 | 0.187 | 0.138 |
| build_tower | 328 | 332 | 292.6 | 0.316 | 0.279 | 0.292 |
| put_bottles_into_dustbin | 327 | 97 | 109.7 | 0.139 | 0.157 | 0.103 |
| fold_clothes | 321 | 210 | 198.0 | 0.420 | 0.396 | 0.370 |
| make_kong | 270 | 347 | 271.9 | **0.578** | 0.453 | 0.537 |
| pour_liquid_into_cup | 264 | **59** | 85.1 | 0.147 | 0.213 | 0.085 |

### 归一化时间分桶（E/L）

| 任务 | 0-20% | 20-40% | 40-60% | 60-80% | 80-100% |
|---|---:|---:|---:|---:|---:|
| make_kong | 28% | 13% | 13% | **33%** | 13% |
| stack_bowls | **56%** | 39% | 5% | 0% | 0% |
| build_tower | 13% | **84%** | 2% | 0% | 1% |
| fold_clothes | 24% | 16% | **59%** | 1% | 1% |
| pour_liquid_into_cup | **78%** | 3% | 8% | 11% | 0% |
| put_bottles_into_dustbin | **64%** | 29% | 7% | 0% | 0% |

### 真 E 来自哪条规则

| 任务 | both | flora only | drop only | none |
|---|---:|---:|---:|---:|
| make_kong | — | **70%** | — | 30% |
| stack_bowls | **87%** | 8% | 4% | — |
| build_tower | **93%** | 6% | 1% | 0% |
| fold_clothes | 60% | 25% | 12% | 2% |
| pour_liquid_into_cup | — | **80%** | — | 20% |
| put_bottles_into_dustbin | **89%** | 4% | 7% | 1% |

> `make_kong` 和 `pour_liquid_into_cup` 的 `E_source` 里没有 `both`/`drop`，
> 因为这两个任务的 `score_curve` 全程不下降（`first_drop_step` 返回 None），
> 所以 E 完全由 FLORA 决定。

---

## 6. 怎么复算

```bash
python3 scripts/compute_E.py --output /tmp/flora_web_v3.rebuilt.json
```

脚本读取 `flora_raw_v3.jsonl` 和 `data/farm_clean_r*/…/episode.json`。两条 `historical_only` 记录的 `E_drop` 和 `rollout_success` 从发布的历史索引读取，因为对应的 Slurm 录制不同。脚本在写入前比对全部字段，可用 `--root` 指定其它原始农场目录。`switch_frame` 的标签与执行步数换算见 [接管约定](TAKEOVER.md)。

---

## 7. FLORA 的完整输出在哪

数据集里给了**两份** FLORA 输出，互为校验：

### 7.1 `flora_raw_v3.jsonl`（8.2 MB · 2034 行）—— **原始完整输出**

这是 FLORA 打分 + stitch 修复之后的原始记录，一行一条 episode。字段最全：

| 字段 | 含义 |
|---|---|
| `frame_scores` | **修复后**的逐帧分（list[num_frames]）← E_flora 的输入 |
| `frame_scores_orig` | 修复前的逐帧分 |
| `per_second` | 按秒汇总的分数列表 |
| `fraction` | `{failure, suboptimal, normal}` 三类的帧占比 |
| `mean_score` / `worst_score` | 整集均值 / 最差分 |
| `flips` / `flips_orig` | 分数翻转次数（修复后 / 修复前）|
| `frames_changed` / `pct_frames_changed` | stitch 修复改了多少帧 |
| `method` | 修复方法（`tail`）|
| `tail_trim_s` | 尾部裁掉多少秒 |
| `E_flora_orig` / `E_flora_fixed_same_rule` / `E_flora_recommended` | E_flora 的三种口径 |
| `runs_sub_group` / `runs_sub_group_orig` | 连续段统计 |
| `fps` / `num_frames` / `duration_s` | 时间基 |
| `verified_against_shipped` | 是否与随视频发布的帧数核对过 |
| `source` | 历史打分来源路径，仅作溯源 |

### 7.2 `flora_web_v3.json` 的 `frame_scores` —— **精简后的权威副本**

2034 条，逐位与 `flora_raw_v3.jsonl` 的 `frame_scores` **完全一致**（已校验）：
```
frame_scores 逐位一致: 2034 · 不一致: 0
```

保留这个精简副本是为了让消费方**不用加载 8 MB 的 jsonl** 就能直接算 E。

### 7.3 复算链

```
视频 (3 路 mp4)
  -> FLORA 逐帧打分            (A100 · nvidia/Flora-Rewarder)
  -> stitch 修复（合并分段）    -> frame_scores_orig -> frame_scores
  -> 写入 flora_raw_v3.jsonl
  -> compute_E.py 生成 flora_web_v3.json:
       E_flora = e_flora_user_rule(frame_scores, fps)
       E_drop  = round(first_drop_step(score_curve) * num_frames / steps)
       E_frame = min(E_flora, E_drop)
       switch_frame = max(0, E_frame - 25)
```

如无下降台阶，`E_drop` 为空。最终 E 从有值的候选中取最早值，两项均为空时 `E_frame` 与 `switch_frame` 也为空。
