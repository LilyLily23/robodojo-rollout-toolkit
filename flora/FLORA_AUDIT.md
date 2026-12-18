# FLORA 用法审计（E 点定位 / pour 漏判 / 原版对齐）

日期：2026-11-03 · 审计员：flora-audit · 数据：`flora_campaign_814.jsonl`（814 episode / 6 任务 / 全部 π0.5 失败）

---

## 0. 结论摘要（TL;DR）

用户先验「原版更好、我们的 E 太靠后」——**部分成立，但真正的病根不在 FLORA，也不在中值滤波本身**。

| # | 结论 | 证据 |
|---|---|---|
| **1** | **我们实际用的 E 定义 ≠ 任务书里写的定义。** 生产脚本 `build_E_cells_campaign.py` 用的是「medfilt(25) + 首个 **score∈{1,2}** 连续块(≥5帧)」，只有 put_bottles 才只认 failure。我用该定义**逐格复现了生产 600 个 cells 的 E（598/600 完全相同）**，确认无疑。 | §2.1 |
| **2** | **中值滤波不移动中位数，但在少数 episode 上系统性延后**：pour **22%** 的 episode 被延后 >0.5 s（p90 **+114 步**，max **+144 步 = 5.8 s**）、make_kong **19%**（max +144）。且在 make_kong/stack/bt 上会让 E **直接消失**（filter 后无 ≥5 帧块），而 FLORA 原生是判得出来的。**这正是"漏判"的真实来源。** | §2.3 |
| **3** | **pour 根本没有漏判。** 144/144 个 pour 失败 episode 的 `segments` 里都有 `score==1` 段；其中 **34/144（24%）** 的 rationale 明确写了洒水（"the liquid is spilled on the table…"），且全部判 1。**"水洒出来要判 fail" FLORA 是判出来的。** | §3.1 |
| **4** | ★ **pour「E 太晚」是我们自己的选格规则造出来的假象。** 全部 142 个 pour episode 的 E/L 中位数 = **0.143**；但我们按「0–20% 早格占比 ≤45%」规则选出的 59 个 cell 的 E/L 中位数 = **0.484**。FLORA 没变，变的是我们挑了后 40% 的格子。 | §2.4 |
| **5** | **build_tower 的 E 是真的晚**，但换成原版 `segments` **也救不了**：原生 E 仍比真实 score drop 晚 **+193 步（88% 的格）**。bt 只能靠 score-drop 锚定（用户已给的 `drop-40` 是对的）。 | §2.2 |
| **6** | ★★ **"episode 级成败用 terminal_reward" 被实测推翻。** 20 例 pour 失败片：dense 判出 **20/20**，terminal 只判出 **7/20（35%）**；其中 rationale **自己写了"liquid spilled onto the table"的 10 例，terminal 全给 4~5 分（0/10 判失败）**。terminal 是进度回归器，不是成败判据，**不能做 pour 的闸门**。 | §3.4 |

**推荐（详见 §5）**：E 改用 **FLORA 原生 `segments` 首个 score≤2 段的 `start_frame`**（put_bottles 仍只认 `==1`），用 episode.json 的 **真 L** 换算，去掉中值滤波；pour 用 `E-20`（新 cells 中位 switch=91 步，t=0.228，比旧的 0.484 早一半）；build_tower 用 `min(E-40, drop-40)`；make_kong 用 `E-40`。**时序与成败都靠 dense**，terminal 只作进度参考。**FLORA 打分不需要重跑**（`segments` 已经在 jsonl 里），只需重算 cells。

---

## 1. 数据与方法（先把可信度立住）

### 1.1 视频→episode 的正确配对（关键前置）

镜像树 `/mnt/public/_flora_scratch/fail2403/` 里 2442 个 mp4（814 episode × 3 机位）。同一个 `(task,selector,layout)` 在 11 个 farm 源里最多有 **9 次重跑**，`score_curve`/`success` 各不相同，配对错了整份 Q1 就废。

做法：**字节大小指纹**。对 8 个本地 media 根（`/media/star/Work/Sim/data/media{,_r2.._r7}`，9477 个 mp4）建 `(task,sel,layout,cam,size)` 索引，再用 fail2403 的 2442 个文件去匹配：

```
unique 匹配 2442/2442（100%），no-match 0，multi 0
→ media 615 episode / media_r2 148 / media_r3 51
→ 每个 episode 的 3 个机位全部落在同一个源（0 例外）
```

独立校验：`num_frames − steps` 在每任务内是**常数**（bt 21 / fold 10 / kong 12 / pour 8 / putb 14 / stack 16）。若是错配，这个差值会散开。**789/814 精确落在这个常数上**，剩下 25 个是已知的"陈旧媒体"（见 §4.9）。

### 1.2 生产 E 的复现（证明我读懂了我们的用法）

用 `_source_cells_E_campaign.tsv` 的 600 个 cell 回算：

```
598/600 与生产 E 完全相等（逐格）；1 个生产有 E 我算 None；1 个差 >2 步
按任务：fold 142/142、mk 150/150、pour 59/59、putb 32/32、stack 67/67、bt 148/149 精确
```

→ 生产定义 = `medfilt(k=25)` → 取首个 `score∈{1,2}`（putb: `{1}`）且长度 ≥5 帧的块起点；`L = num_frames − 1`。

### 1.3 我们后处理的真实代价（"L 也估错了"）

生产脚本没有 `episode.json`，用 `L = nf − 1` 近似。真实 `L` 在 episode.json 的 `steps` 里，偏差：

| task | nf−L | 用 nf−1 高估 L | 对 E 的绝对偏差 |
|---|---|---|---|
| build_tower | +21 | +1.9% | ≈ +9 步 |
| fold_clothes | +10 | +1.8% | ≈ +3 步 |
| make_kong | +12 | +1.9% | ≈ +7 步 |
| pour | +8 | +1.7% | ≈ +7 步 |
| put_bottles | +14 | +1.9% | ≈ +4 步 |
| stack_bowls | +16 | +1.9% | ≈ +3 步 |

小但非零，而且在"E 减 20 步"这种量级上占三分之一。修正脚本已改用真 `L`。

---

## 2. Q1：E 点应该怎么定义

### 2.1 四种定义（含"我们真正跑的那个"）

| 代号 | 定义 |
|---|---|
| **a** | 任务书描述的：`medfilt(25)` + 首个 **failure(1)** 块，≥5 帧 |
| **a′** | **生产实际用的**：`medfilt(25)` + 首个 **≤2** 块（putb 用 ==1），≥5 帧 |
| **b** | FLORA 原生 `segments` 中首个 `score==1` 段的 `start_frame` |
| **c** | FLORA 原生 `segments` 中首个 `score<=2` 段的 `start_frame` |

### 2.2 E 与真实 score drop 的差（只用有 score_curve 的 4 个任务；已剔除 25 个错配 episode）

单位=step；`E−drop<0` 表示 E 早于真实回退（我们想要的）。

| task | n(drop) | **a** med | **a′** med | **b** med | **c** med | c 的 E<drop | a 的 E<drop | E 变 None (a/b/c) |
|---|---|---|---|---|---|---|---|---|
| build_tower | 122 | **+272** | +198 | **+272** | **+193** | **15/122 (12%)** | 14/122 (11%) | 1 / 0 / 0 |
| fold_clothes | 80 | −69 | −69 | −69 | −69 | **77/80 (96%)** | 76/80 (95%) | 0 / 0 / 0 |
| stack_bowls | 93 | −356 | −355 | −356 | −355 | **87/93 (94%)** | 76/93 (82%) | 5 / 5 / 0 |
| put_bottles | 57 | −175 | −175 | −175 | −175 | **47/57 (82%)** | 47/57 (82%) | 0 / 0 / 0 |
| make_kong | 0 | — | — | — | — | score_curve 全为 None | | |
| pour | 0 | — | — | — | — | score_curve 全为 None | | |

> 本表是**剔除 25 个"陈旧媒体"错配 episode 后的干净子集**（§4.9）。用全 814 算几乎相同（bt a′ +200 / c +197、stack −355、fold −69、putb −154），结论不随子集变化。

**读法**：

1. **bt 的 E 慢 193~272 步** —— 这是真问题。但注意 **b 比 a′ 更晚（+272 vs +198）**，b 与 a 同为 +272：换成"原版 segments[0]（只看 failure）"在 bt 上**并没有改善**。▲ 推翻了「用 segments[0] 就能解决 E 太晚」的假设。真正把 bt 拉回来的是 **c（≤2）** 与 **score-drop 锚定**。
2. fold/stack/putb 的 E **本来就早于**真实回退（−69 / −355 / −175），不存在"太晚"。
3. **make_kong 与 pour 没有 score_curve**（全 None）→ 这两个任务的 E 质量**无法用 drop 验证**，任何"E 太晚"的说法在这两个任务上都缺证据（见 §2.4 的真实原因）。

### 2.3 中值滤波的代价：a′ − c（= 我们后处理造成的净延后）

| task | 中位 | p90 | max | 延后 >12 步（0.5 s） | 占比 | E 变 None 的 episode |
|---|---|---|---|---|---|---|
| **pour** | 0 | **+114** | **+144** | 31/142 | **22%** | 2 |
| **make_kong** | 0 | **+82** | **+144** | 33/173 | **19%** | 5 |
| fold_clothes | 0 | +8 | +137 | 13/142 | 9% | 5 |
| build_tower | 0 | 0 | +319 | 6/154 | 4% | 1 |
| put_bottles | 0 | 0 | +206 | 2/64 | 3% | 0 |
| stack_bowls | 0 | 0 | +2 | 0/126 | 0% | 9 |

**中位数没变**（阶跃边沿被中值滤波保留），但**尾部很糟**，而且恰好集中在 **pour / make_kong —— 也就是 E 点接管失败、被迫改成固定 T 的那两个任务**。同时 filter 会让 E **消失**（make_kong 5、stack 9、fold 5、bt 1、pour 2），这就是任务书里"漏判"的真实机制：**不是 FLORA 没判，是我们把它过滤掉了。**

### 2.4 ★ 选格规则才是 pour「E 太晚」的元凶

`build_E_cells_campaign.py` 规则④：`0–20% 的早期 E 占比 ≤ 45%`，且**优先选 later**。pour 的 E 大多落在 0–20%，于是这条规则**主动把晚期 E 的 episode 挑进了 cells**：

| task | 全部 episode E/L 中位 | 选中的 cells E/L 中位 | 早格占比 E<0.20 |
|---|---|---|---|
| **pour_liquid_into_cup** | **0.143** | **0.484** | 26/59 |
| put_bottles | 0.081 | 0.232 | 14/32 |
| stack_bowls | 0.148 | 0.211 | 30/67 |
| build_tower | 0.470 | 0.481 | 9/150 |
| make_kong | 0.610 | 0.622 | 18/150 |
| fold_clothes | 0.387 | 0.387 | 41/142 |

→ `TAKEOVER_TIMING_CURRENT.md` 里"pour E 中位 0.48 太晚 → 改固定 T=0.15"的推理链**前提是错的**：FLORA 的 pour E 中位是 **0.143**，本来就≈0.15。**T=0.15 之所以有效，正是因为它约等于 FLORA 的 E。** 换句话说：pour 的失败不是"FLORA 判晚了"，是"我们挑了晚的格子"。

### 2.5 Q1 结论：推荐 **(c)**（put_bottles 用 `==1`）

理由按重要性排序：

1. **不漏**：c 在所有任务上 undefined=0（全库仅 1 例），b 在 make_kong 漏 27、stack 漏 9、pour 漏 2、bt 漏 1、fold 漏 1。
2. **不晚**：c 恒 ≤ b（更宽松阈值 ⇒ 起点不可能更晚）。
3. **不用我们自己的任何滤镜**：直接消费 FLORA 的文档化输出（README: "A score every 0.5 s with reasons"），去掉 medfilt 与 ≥5 帧门槛，消灭 §2.3 的尾部延后与漏判。
4. **符合用户规则①**（"第一个次优/失败块"）与规则②（putb 只认失败块）。
5. bt 的"晚"**不是定义问题**（b 比 a 更晚），必须靠 `drop-40` 锚定解决 —— 见 §5。

唯一代价：c 可能把 E 放在"次优"而非"真失败"处（更保守、更早）。对 takeover 而言早=状态更干净=成功率更高（与 `STATUS_2035` 的因果结论一致）。

---

## 3. Q2：pour 的「水洒出来要判 fail」，FLORA 判出来了吗？

### 3.1 全量结论：**没有漏判**

```
pour 失败 episode（π0.5 success=false）: 144/144
  有 >=1 个 score==1 段              : 144/144  (100%)
  有 >=1 个 score<=2 段              : 144/144  (100%)
  完全没有 failure 段                : 0
  带 rationale 的段                  : 531 条
  首个 failure 段位置                 : 中位 step 58 (=0.145·L)，min 0，max 160
```

**洒水专项**：rationale 中出现 spill/spilt/spilled/overflow/… 的 episode = **34/144（24%）**，命中段**全部是 score==1**。原文举例：

- `pour s0_l5`  step 58 — *"the liquid is spilled on the table as the red cup is not able to hold the liquid from the bottle"*
- `pour s2_l52` step 46 — *"the liquid from the white bottle was spilled on the table instead of being poured into the cup"*
- `pour s1_l11` step 46 — *"the left arm is unable to pour the liquid into the red cup due to misalignment and spills it on the surface"*

其余 76% 不是"没判失败"，而是**失败模式不是洒水**：抓取失败（"failed to grasp the bottle due to poor grip"）、瓶子掉落（"the bottle fell down on the surface"）、对位错误（"unable to pour … due to misalignment"）。它们同样被判 score==1。**所以"洒水判不出来"不成立。**

### 3.2 对照：真正漏判的是 make_kong，不是 pour

| task | 无 `score==1` 段 | 无 `score<=2` 段 |
|---|---|---|
| **make_kong** | **27/178（15%）** | 0 |
| stack_bowls | 9/126（7%） | 0 |
| pour | 0/144 | 0 |
| put_bottles / fold / bt | 0 / 1 / 1 | 0 / 1 / 0 |

任务书里"s0_l10 / s0_l29 两个 make_kong 0 failure"是抽样偏差，但**make_kong 确实是唯一有系统性"只判次优、不判失败"倾向的任务（15%）**——这与 make_kong 的 E 接管 0/9 全挂相互印证。make_kong 建议**用 c（≤2）而不是 b**，这正好也被 §2.5 的推荐覆盖。

### 3.3 抽样 20 例（按首个 failure 位置分层 + 含 4 个"被滤镜延后"最严重的）

π0.5 全部 success=false。`spill` 列 = 该 episode 是否有洒水措辞段。

| # | episode | π0.5 | segs | fail 段 | 首个 fail @step(frac) | spill | 首个 failure rationale（截断） |
|---|---|---|---|---|---|---|---|
| 1 | s0_l25 | False | 2 | 1 | 0 (0.00) | | right hand failed to grasp the bottle due to poor grip… |
| 2 | s2_l16 | False | 2 | 1 | 9 (0.02) | | left hand has a poor grasp on the bottle causing it to drop on the table |
| 3 | s0_l2 | False | 2 | 1 | 46 (0.12) | | left arm fails to pour the liquid into the cup due to incorrect positioning |
| 4 | s1_l44 | False | 2 | 1 | 46 (0.12) | ✔ | unable to pour into the white cup due to misalignment, liquid is spilled |
| 5 | s2_l37 | False | 2 | 1 | 46 (0.12) | ✔ | fails to pour into the white cup due to misalignment, spills onto surface |
| 6 | s1_l1 | False | 2 | 1 | 46 (0.12) | | fails to pour the liquid due to misalignment of the bottle |
| 7 | s2_l52 | False | 16 | 8 | 46 (0.12) | ✔ | liquid was spilled on the table instead of being poured into the cup |
| 8 | s0_l45 | False | 2 | 1 | 46 (0.12) | | the bottle fell down on the surface with the right arm |
| 9 | s2_l2 | False | 2 | 1 | 46 (0.12) | | right hand is jerky and the liquid is not poured properly |
| 10 | s1_l5 | False | 3 | 1 | 58 (0.14) | ✔ | liquid is spilled on the table as the red cup cannot hold it |
| 11 | s0_l47 | False | 2 | 1 | 58 (0.14) | | failed to grasp the bottle due to poor grip |
| 12 | s2_l25 | False | 2 | 1 | 58 (0.14) | | failed to pick up the bottle due to poor grip |
| 13 | s1_l31 | False | 2 | 1 | 58 (0.14) | | poor grasp on the bottle |
| 14 | s0_l46 | False | 3 | 1 | 71 (0.18) | | could not grasp the bottle due to improper grip |
| 15 | s2_l35 | False | 2 | 1 | 71 (0.18) | | failed to pour due to misalignment |
| 16 | s0_l49 | False | 12 | 6 | 111 (0.28) | ✔ | unable to place the bottle on the surface due to incorrect pose |
| 17 | s0_l44 | False | 22 | 11 | 111 (0.28) | | unable to pour the liquid from the bottle into the cup |
| 18 | s2_l29 | False | 22 | 11 | 111 (0.28) | | unable to pour the liquid from the bottle into the cup |
| 19 | s0_l7 | False | 22 | 11 | 111 (0.28) | ✔ | bottle fell down on the surface while tilting, poor grip |
| 20 | s0_l33 | False | 22 | 11 | 111 (0.28) | ✔ | bottle is not placed on the surface, arm still holding it |

> 生产 E（medfilt+≥5帧）对 #17–#20 这类会把 E 从 111 推到 228（+117 步 ≈ 4.7 s），这就是 §2.3 的 max 延后。

### 3.4 ★ terminal_reward 对照实验 —— **跑通了，结论与预期相反**

原本的假设是"episode 级成败用 terminal_reward，时序用 dense"。20 例实测**推翻**了它。

**先说跑通的过程**（记下来免得下次再踩）：Flora-Rewarder 权重 **51.75 GiB**，所以 `--gpu-memory-utilization 0.72`（=57G）不是随便写的默认值；`0.55` 必然装不下。前三次尝试全失败：

```
17:19 GPU0 free 50.4G + util 0.55  → 权重 51.75GiB 装不进 45G
17:23 GPU2+GPU3 TP=2 (util 0.39)   → GPU3 在 37 秒内被产线吃掉 14G，init 只剩 17.05G
17:30 抓到 GPU2 free 66G           → 启动瞬间被产线抢到 42.93G，仍失败
17:32 自适应监视器等到 GPU2 free 62G+ → util 0.72 单卡成功，20/20 跑完（约 4 分钟）
```

用 `/root/flora_work/watch_terminal2.sh` 等空窗，全程未动任何产线进程（那 8 张卡上是 policy servers + Isaac sim）。

**结果（20 例，全部 π0.5 success=false）**：

```
dense  判失败（有 score==1 段）      : 20/20   (100%)
terminal 判失败（score<=2）          :  7/20   ( 35%)
两者一致判失败                       :  7/20
terminal score 分布                  : 5→6, 4→6, 3→1, 2→7
```

| terminal 分组 | n | dense 首个 failure 位置(中位) | terminal `progress` 中位 | 判失败数 |
|---|---|---|---|---|
| score=5（判成功） | 6 | step 111 | 0.871 | 0 |
| score=4 | 6 | step 46 | 0.782 | 0 |
| score=3 | 1 | step 71 | 0.438 | 0 |
| score=2（判失败） | 7 | step 58 | 0.269 | 7 |

**最要命的是洒水那批**：

| terminal rationale 是否提 spill | n | terminal score 分布 | 判失败 |
|---|---|---|---|
| **提到 spill** | **10** | **4→6, 5→4** | **0 / 10** |
| 没提 spill（抓取/对位失败） | 10 | 2→7, 3→1, 5→2 | 7 / 10 |

原文对照（同一批 episode）：

```
dense      : s1_l44  score=1  "unable to pour into the white cup … the liquid is spilled"
terminal   : s1_l44  score=5  "The robot poured the liquid from the bottle into the cup, but some
                               liquid spilled onto the table …"        ← 自己写了洒了，还给 5 分
dense      : s0_l33  score=1  "bottle is not placed on the surface, arm still holding it"
terminal   : s0_l33  score=5  "… but the liquid spilled onto the table"
```

**结论：terminal_reward 对"洒水"是宽容的** —— 它会明确写出"spilled onto the table"，然后给 4~5 分（成功/接近成功）。它本质上是**进度评估器**，`terminal_reward.py` 自己的注释就写着 `progress` 是 "a progress value, **not a success probability**"。而 RoboDojo 的成功条件是严格的（洒了就是 fail），所以 **terminal 与仿真真值系统性不一致，不能拿来做 pour 的成败闸门**。

反面：**dense 的 1/2/3 判据与仿真真值高度一致**（20/20、144/144）。所以正确的用法是**反过来**：

```
时序 + 成败都靠 dense（原生 segments，score<=2 即失败起点）
terminal 只适合做"整条进度"回归量（0~1 的 progress），不适合做二值成败
```

这同时说明任务书里"如果 terminal_reward 能判对而 dense 不能"这个条件**前提不成立**：dense 判对了，terminal 反而判错了。

---

## 4. Q3：其余偏离原版的项，逐条核查

| # | 检查项 | 我们的做法 | 原版 | 判定 |
|---|---|---|---|---|
| 1 | **视频 fps/分辨率/预处理** | 25.0 fps，640×480，与 farm 原始 media **字节级同源** | 无要求（任意 mp4） | ✅ **无偏离**。2442/2442 文件按 `(task,sel,layout,cam,size)` 唯一匹配本地原始 media，无转码/缩放/裁剪 |
| 2 | **视频顺序** | `[left_wrist, head, right_wrist]` | README: `[left_wrist, top, right_wrist]` | ✅ **一致**。`head`=第三人称/top 机位；`core.Collage()` 严格按入参顺序拼贴，`_row_cells` 左→中→右 |
| 3 | **`--max-model-len 16384` 是否截断** | 16384 | 默认 16384 | ✅ **不截断**。单个 dense clip = 64 帧 × 3 视角 → 拼贴 1152×288；`patch 16 × merge 2` ⇒ 每 32×32 像素 1 token，`32 个时间组 × 36 × 9 = ` **10 368 视觉 token = 预算的 63%**，余 ~6000 给 prompt + 640 输出 |
| 4 | **`--tail-trim 4.0` 是否吃掉尾部失败段** | 默认 4.0 s | 默认 4.0 s | ✅ **设计上安全**。最后一个窗口 `is_last=True` **不裁剪**，尾部永远被完整打分；中间窗口裁掉的 4 s 由下一个重叠窗口（anchor+10s，覆盖 anchor+8s 起）重新打分。实测 **814/814 的 segments 都完整覆盖 `[0, nf)`**，且有 **174/814** 个 episode 的 failure 段就起始于最后 4 s 内 —— 都被正常记录 |
| 5 | **是否漏了 `robot`/`cameras` 描述字段** | 没传 | — | ✅ **没漏**。`grep` 确认这两个字段只被 `rubric_header()`（`rubric_reward`）使用；**dense 与 terminal 的 prompt 都不含 robot/cameras**（dense 只有 task + 视频 + 时间戳） |
| 6 | **`--frame-scores --overwrite`** | 有 | `--frame-scores` 非默认 | ✅ 正确且必要（我们要 per-frame 分数）；`--overwrite` 只影响重复运行 |
| 7 | **E 的帧→step 换算** | `L = num_frames − 1` | — | ❌ **偏离**。真 L 在第 `steps`；高估 1.7–2.0%（§1.3）。修正脚本已改用真 L |
| 8 | **E 的后处理** | medfilt(25) + 首个{1,2}块 ≥5 帧 | FLORA 原生 `segments` | ❌ **偏离**。导致 pour 22% / mk 19% 延后，及 2–9 例 E 消失（§2.3） |
| 9 | **视频/元数据错配（数据质量）** | — | — | ⚠️ **25/814 个 episode 的 `nf − L` 不在任务常数上**（fold 20、putb 4、bt 1），即 `**fail.mp4` 与当前 `episode.json` 不是同一次 rollout（`audit_report.md` §4.3 的"陈旧媒体"）。Q1 已剔除后复算，结论不变 |
| 10 | **jsonl 有重复记录** | `flora_campaign_814.jsonl` 842 行 / 814 唯一 id | — | ⚠️ 28 条重复（分两次写入）。按 id 去重（后者优先）后处理，无影响。修正脚本已内置去重 |
| 11 | **★ cell 选择规则** | 0–20% 早格 ≤45%，later 优先 | — | ❌ **偏离最严重的一项**。对 pour/stack/putb 系统性偏晚（pour 0.143→0.484），并直接导致"E 太晚"的错误结论（§2.4） |

---

## 5. 推荐（明确的行动项）

### 5.1 E 点定义

```
E_frame = FLORA segments 中第一个 score<=2 段的 start_frame
          （put_bottles_into_dustbin 例外：第一个 score==1 段，沿用用户规则②）
E_step  = round(E_frame / num_frames * L)          # L 用 episode.json 的 steps，不要用 nf-1
```

- 不要再用 medfilt / ≥5 帧门槛。
- 不需要重跑 FLORA：`segments` 已在 `flora_campaign_814.jsonl` 里。

### 5.2 各任务 switch_step

| task | 规则 | cells | 新 switch_step 中位 | 新 t 中位 | 旧 t 中位 |
|---|---|---|---|---|---|
| **pour_liquid_into_cup** | `E − 20` | 59 | **91**（q25=26, max=140） | **0.228** | 0.484 |
| **build_tower** | `min(E − 40, drop − 40)` | 150 | **285**（108/150 由 drop 锚定） | **0.271** | 0.481 |
| **make_kong** | `E − 40` | 150 | **318** | **0.530** | 0.622 |
| fold_clothes（参考，策略不变） | `E` | 142 | 194 | 0.388 | 0.387 |
| stack_bowls（参考） | `E` | 67 | 170 | 0.212 | 0.211 |
| put_bottles（参考） | `E` | 32 | 164 | 0.234 | 0.232 |

分布注解：

- **pour**：新 `switch_step` 双峰 —— 26 个格 <60 步（≈旧 T=0.15 的甜点区），中位 91。**3 个格 =0**（E≤20 被 clamp 到 0，等于全程重跑，建议这类格从 arm4 里剔除或改用 `E−10`）。
- **build_tower**：`drop−40` 中位 285，比 `STATUS_2035` 里已验证的 `drop−25`（switch 300/306，67%）**更早 15–21 步**，是更安全的方向；`E−40` 单独用中位 = 459（仍偏晚）。**6 个格 clamp 到 0**，同样建议剔除。
- **make_kong**：E（c 定义）中位 358，`−40` 后 318，仍 >0.5·L。mk 也是**唯一 15% 只判次优不判失败**的任务，建议 (i) 用 c 定义、(ii) 配 b3 重试（用户已说"取能用的就行"）。

### 5.3 pour 该用什么流程

```
时序（在哪接管）: 用 dense 的 segments（c 定义）→ E−20       ← FLORA 对 pour 判得很准，不用改
成败（判 fail）  : 也用 dense —— 有 score==1 段即失败          ← 144/144、20/20，与仿真真值一致
                  ✗ 不要用 terminal_reward 做闸门：它把"洒了"判成 4~5 分（0/10 判失败，§3.4）
terminal 的正确用途: 只当 0~1 的"进度"回归量（progress），不当二值成败
不要再做 : 固定 T=0.15。它并不比 E−20 更有信息量 —— 它就是"E 的近似"，只是丢掉了 per-episode 差异
不要再做 : 45% 早格上限。它把 pour 的 E 从 0.143 推到 0.484，是"E 太晚"结论的直接成因
```

> 如果确实需要一个"整条 episode 是否失败"的二值标签，用 **dense 的 `fraction.failure > 0`**（现成字段）或
> "存在 score==1 段"，而不是 terminal 的 1–5 分。

### 5.4 需要重跑哪些 FLORA 打分

**结论：不需要重跑 dense。** 现有 jsonl 的 `segments` 足以重算所有 E。

需要做的只有三件（都不占 GPU）：

1. ✅ 用 `recompute_E_from_segments.py` 重算 cells（已生成到 `cells_v2/`）。
2. 重新评审选格规则④（45% 早格上限）——建议对 pour/stack/putb **放开或按 E 分层抽样**，否则 E 仍然偏晚。
3. 清理 25 个"陈旧媒体"episode（或补跑其 rollout），让 `fail.mp4` 与 `episode.json` 同源。
4. ~~（可选）terminal_reward 做 episode 级闸门~~ → **不要做**（§3.4 实测它把洒水判成 4~5 分）。terminal 只留作进度回归量。
5. 若后续还要用 terminal：**必须给 `--gpu-memory-utilization 0.72` 且等出 ≥62G 空闲的单卡**（权重 51.75 GiB），或改用 2×~30G 的 TP=2。

---

## 6. 可执行修正脚本与产物

### 6.1 脚本

`recompute_E_from_segments.py`（与本文件同目录）

```bash
cd /media/star/Work/Sim/timing_value_rd
python3 recompute_E_from_segments.py --dry-run   # 只看统计，不写文件
python3 recompute_E_from_segments.py             # 写 cells_v2/
```

- 输入全部在 `cells_v2/`：`flora_campaign_814.jsonl`（FLORA 打分）、`_source_cells_E_campaign.tsv`
  （生产 cells，提供要沿用的 selector/layout 集合与 traj 路径）、`episode_meta.json`（每 episode 的真 L /
  `first_score_drop` / success，由 §1.1 的字节指纹配对 + 各源 `episode.json` 生成）。
- **不修改任何只读数据**，不调用 GPU，不重跑 FLORA。
- 输出 6 列 `selector \t layout \t t \t traj.npz \t switch_step \t L` 与 4 列 `selector \t layout \t t \t traj.npz`。
  第 3 列 `t` 是**分数**（`switch_step / L`），与 `takeover_rollout.py` / `takeover_wallx.py` 的解析一致
  （`switch_step = round(t * L)`）；第 5–6 列给出显式整数，便于按"整数步"约定（如
  `triggers/offset_exp/v3/*.txt`）取用。

### 6.2 产物清单（`cells_v2/`）

| 文件 | 行数 | switch_step 中位 | t 中位 |
|---|---|---|---|
| `cells_pour_liquid_into_cup.txt` / `_4col.txt` | 59 | 91 | 0.228 |
| `cells_build_tower.txt` / `_4col.txt` | 150 | 285 | 0.271 |
| `cells_make_kong.txt` / `_4col.txt` | 150 | 318 | 0.530 |
| `reference_unchanged_strategy/cells_fold_clothes*.txt` | 142 | 194 | 0.388 |
| `reference_unchanged_strategy/cells_stack_bowls*.txt` | 67 | 170 | 0.212 |
| `reference_unchanged_strategy/cells_put_bottles_into_dustbin*.txt` | 32 | 164 | 0.234 |

`traj.npz` 路径沿用生产 cells 的 `/mnt/public/hhx/Sim/v2/farm_sync/<source>/...`（下游在 node1 侧执行）。

---

## 7. 对用户先验的裁定

| 用户先验 | 裁定 |
|---|---|
| "我们把 FLORA 用法搞错了" | ✅ **成立**，但错处不是猜的那个：错在 **后处理滤镜** + **L 估计** + **★ 选格规则** |
| "E 点定位过晚" | ⚠️ **分任务**。bt 真晚（+193，且原版也晚）；pour「晚」是我们选格造成的假象（0.143→0.484）；fold/stack/putb 的 E 本来就早 |
| "甚至漏判" | ⚠️ **pour 不漏（0/144）**；**make_kong 漏 15%**（只判次优），stack 7%。但"漏"的机制主要是被我们的滤镜删掉，不是 FLORA 没判 |
| "原版更好" | ✅ **大体成立**：原生 `segments` 不漏、不晚，严格优于我们的滤镜版；但**"原版 segments[0]"不能解决 bt**（b 比 a 更晚） |
| "episode 级用 terminal、时序用 dense"（任务书的备选假设） | ❌ **推翻**。terminal 对 pour 只判出 7/20（dense 20/20）；**rationale 自己写了 spilled 的 10 例全给 4~5 分**。terminal 是进度回归器，不是成败判据（§3.4） |

> 一句话：**把滤镜扔掉、把 L 用对、把选格规则松开**，FLORA 的 dense 就已经够用（时序 + 成败都够）；bt 额外挂一层 score-drop 锚定；terminal 不要拿来做成败闸门。
