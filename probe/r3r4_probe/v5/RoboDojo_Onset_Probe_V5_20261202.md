# RoboDojo r3/r4 起点预警探针 V5

四项预设目标中达到 1 项。 评估沿用 408 条按布局组留出的 q50 轨迹、293 个事件和 4,540 次查询。模型与阈值由 80% 迭代侧选定并冻结。

| 指标 | 预设目标 | V4 原版 | V4 按 8% 校准 | V5 冻结版 |
|---|---:|---:|---:|---:|
| `[a−30,a+10]` 起点命中 | ≥60% | 47.8%（140/293） | 46.8%（137/293） | 43.3%（127/293） |
| `[a−30,a)` 严格提前 | ≥35% | 25.9%（76/293） | 25.3%（74/293） | 22.9%（67/293） |
| 可判定轨迹窗口外报警 | ≤8% | 10.4%（23/222） | 9.0%（20/222） | 6.8%（15/222） |
| 原 A/B 段内命中 | ≥90% | 90.1%（264/293） | 89.8%（263/293） | 87.7%（257/293） |

V4 按 8% 校准一列沿用原有权重，并在同一校准集上重新冻结预警阈值。当次留出结果在候选冻结后才用于计算此比较。

## 计分与数据

- 起点窗口和提前窗均用实际视频帧。原 A/B 段为 `[a,b)`，无 `b` 时延伸到片尾。起点窗及原 A/B 段的并集界定合规报警区间。
- q50 下，起点窗内有查询的事件为 238/293，严格提前窗内有查询的事件为 144/293。V5 在有机会的事件中分别命中 127/238 和 67/144。提前量中位数为 8 个视频帧。
- 终局成功 episode 里的 46 个标注事件中，起点命中 11 个、严格提前 8 个、段内命中 27 个。其中文件状态为 `labeled` 的 19 个事件，三项分别为 3、3 和 4。
- 157 条无事件点且待确认的成功 episode 中，33 条报警。待复核查询帧在 `release/weak-empty-review.tsv`，可判定轨迹的窗口外报警统计独立于这批待复核轨迹。
- 按布局组重采样的 95% 区间，起点命中为 35.9%–50.9%，提前命中为 17.3%–28.5%，窗口外报警为 3.6%–10.3%。

## 各任务留出表现

| 任务 | 事件 | 起点窗口有查询 | 起点命中 | 提前命中 | 段内命中 |
|---|---:|---:|---:|---:|---:|
| build_tower | 37 | 32 | 21 | 7 | 35 |
| fold_clothes | 51 | 51 | 45 | 22 | 48 |
| make_kong | 44 | 38 | 14 | 13 | 38 |
| pour_liquid_into_cup | 65 | 45 | 33 | 17 | 61 |
| put_bottles_into_dustbin | 54 | 43 | 13 | 7 | 43 |
| stack_bowls | 42 | 29 | 1 | 1 | 32 |

## 试验与选型

80% 迭代侧有 1,482 条拟合轨迹，按布局组做三折评估，另有 150 条独立校准轨迹。本轮完成 199 个具名配置（含不同种子组合）和 484 条折级评估记录。对比了 VLM 多层、独立视觉模态、动作专家层、去噪中间态和按动作位置分组的 token。读出方法包括 GRU、LSTM、TCN、隐藏状态近邻、次级读出、任务与阶段读出、低误报尾部损失，以及多时间范围、故障类型和下一查询的辅助监督。

推理输入为已经保存的 VLA 激活、策略动作输出及查询上下文。A/B、故障类型与下一查询表示出现在训练监督中。冻结版读取的 VLM 捕获索引为 3、5、6、7、9、12。

冻结候选的开发侧起点命中为 49.4%（517/1046），严格提前为 26.4%（276/1046），窗口外报警为 7.5%（56/749），原段内命中为 91.3%（955/1046）。校准侧窗口外报警为 6.3%（5/79）。

冻结的预警融合成员如下。

- `visual_middle-gru-80-drop0.31-weak0.25-bag0.35-early1.42-smooth0.33-hazard0.48-modes0.5`，使用 `weak_active` 读出，融合权重 0.700。
- `visual_early-gru-56-learn0.00125-drop0.36-weak0.45-bag0.82-rank0.18-early0.96-smooth0.34-hazard0.45-bridge0.27`，使用 `post` 读出，融合权重 0.300。
- A/B 段内分数融合了 V3 读出和 V5 的 `active` 头，明细见 `frozen-probe.json`。

参考了 SAFE 的内部特征读出、VLA-Tug 的时序提前监督与报警校准，以及 ActProbe 的策略动作输出信号。 [SAFE](https://vla-safe.github.io/) · [VLA-Tug](https://arxiv.org/abs/2611.08425) · [ActProbe](https://arxiv.org/abs/2606.08508)

## 逐查询复现

流式打分与批处理在 4,540 次查询的三种报警判定上全部一致。预警分数的最大绝对误差为 2.38e-07。单线程 CPU 读取捕获并评分的 p50 为 12.4 ms，p95 为 15.0 ms。当前验证使用 q50 捕获。阈值比较统一使用 1e-6 的数值容差，用于消除分数恰在阈值时的浮点舍入差异。

使用 `v5/probe_stream.py` 的 `FrozenProbe` 加载冻结模型，并为每条 rollout 创建独立 `Detector`。每次查询得到当前捕获后调用 `score(path, step)`，读取 `onset_alarm`、`interval_alarm` 和 `alarm`。接口维护历史状态并可直接用于同查询 shadow 回放。

在 `r3r4_probe` 目录运行。下面的路径分别指向原始 r3/r4 捕获、V2 查询缓存、V3 层缓存和 V5 token 缓存，原始视频与缓存另存。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python v5/probe_stream.py \
  --release v5/release --interval v3/release --incumbent v4/release \
  --cache "$CACHE" --layers "$LAYERS" --tokens "$TOKENS" --raw "$RAW" \
  --assignment v2/release/base/assignment.json --partition validation
```

查询缓存可由 `v2/prepare.py` 从原始交付生成，V3 层缓存由 `v3/cache_layers.py` 生成，token 缓存由 `v5/token_views.py` 从同一 `manifest.json` 生成。依赖 Python、PyTorch、NumPy 和 scikit-learn。检查点包含各自训练侧拟合的标准化参数。

`release/frozen-probe.json` 记录选择、阈值和校验和。`release/validation-queries.jsonl.gz` 保存窗口、查询帧、分数及判定。`release/search/` 保存各族的折内记录。
