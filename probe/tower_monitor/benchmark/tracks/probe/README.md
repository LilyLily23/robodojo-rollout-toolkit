# 搭塔同次查询探针

开发入口使用冻结 π0.5 的同次推理动作专家 hidden，支持 CPU 拟合和逐 ID 输出。正式盲测、阈值冻结和结果发布由总负责人执行。 [采集契约](../../collection/capture/README.md) · [评测协议](../../PROTOCOL.md) · [入口](run.py)

## 复跑真实开发验证

在 `tower_monitor` 下执行。入口需要 Python 3.11+、NumPy 和 SciPy。六条 canary 脚本还需要 PyAV、Pillow 与 jsonschema，用于复用标注和帧映射工具。输出目录必须是新目录。 [六条 canary 入口](canary.py) · [共同训练清单](../../development/train-canary-inputs.jsonl)

```bash
export CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=/media/star/Work/Sim/pi05_env/bin/python
track=benchmark/tracks/probe
"$py" -B "$track/canary.py" --output-dir "$track/smoke-rerun"
```

六条真实轨迹跨 3 个开发布局、6 个策略种子，合计 5,606 个控制步和 114 次查询。每次的两个 NPZ 经采集校验器核对 `query_index/query_step`、RPC ID、`pair_sha256` 及重算摘要；形状为 `chunks[Q,50,14]` float64 和 `hidden[Q,1024]` float32。动作前缀与 `traj` 下发命令逐元素一致。query 当步表示此前已执行的控制步数。视频时间轴起于 0，查询增加的重复帧共用同一控制步，三机位验收帧数等于 `steps + Q`，本机原片 SHA-256 通过复核。两个成功终局为 702 和 704 步，末 chunk 实际只执行 2 和 4 步。样本均为 K=1。 [采集校验](../../collection/capture/validate.py) · [逐条证据和哈希](smoke/smoke-report.json)

| 单次 train 视频评审 | 风险确认步 | 首次损失区间 | 保守窗 | 窗内 query | 包含损失的 query |
|---|---:|---:|---:|---:|---:|
| r03 · s2/l0，底柱受长板推移 | 220 | [226, 238] | [220, 221] | 无 | 200 |
| r04 · s0/l11，斜短板扫落长板 | 489 | [495, 499] | [489, 490] | 无 | 450 |
| r04 · s2/l0，斜短板扫落长板 | 489 | [496, 498] | [489, 491] | 无 | 450 |
| r03 · s0/l11，小件推离上层短板 | 578 | [580, 581] | 空 | 无 | 550 |

四条正例、两条负例来自当前 train 单评。r03 · s2/l0 的底柱事件在 R05 代理中缺失。r03 · s1/l1 的短板右低进板后转平并完成，提供真实困难负例。两种模型各产出 6 行、114 点，通过正式评分器 `validate_row`。整体评分器按协议需要校准负例，这批 train smoke 没有冻结阈值或正式指标。两负例都来自 s1/l1，四个正 query 来自两个布局。现有分数只证明捕获、拟合、时序和导出贯通。旧 harness 的人工潜在方向 ramp 和任何合成/伪标签测试只作代码回归，不计实证。 [train 参考](smoke/train-references.jsonl) · [逻辑回归 JSONL](smoke/logreg.predictions.jsonl) · [阶段 PCA JSONL](smoke/phase-pca.predictions.jsonl) · [评分器](../../score.py)

## 版本和监督

- **`hidden-logreg/v1`**。每个 query 读最后一次去噪中 50 个动作 token 的 1024D 均值。默认 `next-chunk` 将首个已支持损失区间完整落在本次实际执行前缀、且 query 早于损失下界的查询标正。提前数十步的查询表示预报样本。`window` 只标保守窗内查询，本批没有此类正样本，入口显式报错。复核负例全程查询标负，正轨迹其他查询和待判段屏蔽。训练数据逐维减均值、除以带下限的标准差，轨迹内权重均分，两类各占总权重一半。L-BFGS 拟合 L2 逻辑回归，默认 λ=0.02，输出 sigmoid 风险分。现有 smoke 的 4 正点与 30 负点可复算。 [实现](models.py) · [权重](smoke/logreg.model.json)
- **`hidden-phase-pca/v1`**。用 train 负例按阶段独立拟合均值 μ 和主子空间 U，每条轨迹在各阶段总权重相同。风险方向为残差向量 `(I−UUᵀ)(h−μ)`，分数为残差 L2 除以该阶段 train 残差 RMS。rank 上限 8 且保留残差自由度。部署式回放仅由当前 hidden 到 train 质心的距离路由阶段。Smoke 阶段监督是 R05 前缀几何中长板、短板首次搭稳里程碑，逐 query 用到该步的状态重算；几何、终局、时钟、布局、chunk 原有 `score` 都不进入分数。三个分组有 10／12／8 个负 query，实际 rank 为 8／8／6，均只有 1 个负例布局。质心路由在该次回放与阶段代理仅对上 50/114，需用跨布局阶段覆盖和独立阶段准确率评估。 [阶段监督](smoke/train-phase-supervision.jsonl) · [权重](smoke/phase-pca.model.json) · [R05 几何](../../../monitor.py) · [TimelyDAgger §IV](https://arxiv.org/html/2609.33157v2#S4)

独立读取冻结权重重算两种方法的 228 个分数，均与 JSONL 一致。只保留轨迹前七个查询时，相同前缀的分数逐点一致。严格窗拟合在没有正 query 时如预期拒绝。各轨迹的 CPU 计算 p95 约为逻辑回归 3–6 μs、阶段 PCA 11–29 μs。计时从 hidden 已在 CPU 开始，端到端 RPC、特征传输和实际制动延迟未采。同步仿真等 RPC 返回才继续控制，JSONL 中 `[q,q,risk]` 是回放控制时钟。`--delay-steps` 可显式试名义延迟，正式部署用采集到的控制时钟和生效动作时间。 [代码](models.py) · [证据](smoke/smoke-report.json)

### 输入和冻结预测

- 特征 manifest 每行 `id`、`split`、`round`、`selector`、`layout`、`folder`。整数 round 对应新六轮，`folder` 是含 `acceptance.json` 的 episode 目录，支持共同清单的 `episode_dir` 字段。相对路径以 manifest 所在目录为基准。可选 `policy_seed` 用于额外核对。ID 和正式评分参考完全对应，重复 ID、重复采集 UUID、冻结布局违规、混合策略签名和文件哈希不符会拒绝。 [共同清单](../../development/train-canary-inputs.jsonl) · [布局](../../layout_splits.json) · [适配器](capture_data.py)
- 拟合标签单独提供 train JSONL，字段为 `id`、`split`、`round`、`selector`、`layout`、`steps`、`target`、`window`、`loss_step`，推荐附 `loss_step_bounds` 和 `policy_query_steps`。标签来源由 `--label-source` 记录。正式依据使用复核后参考。PCA 再提供每个 ID 的 `source` 及 `points=[[query_step, stage], ...]`，覆盖现有查询。阶段建议记录底柱就位、搬长板、上柱靠近、短板落放、顶层加荷及退爪，附证据和出现时的前缀边界；首个里程碑定义固定在训练。 [参考转换](../../labels/internal/build_references.py) · [复核协议](../../labels/contract/REVIEW.md)
- `predict` 仅读冻结权重和获准的特征清单。输出 `id`、`points=[[最新输入步, 分数可用步, 连续分数], ...]`，附模型哈希、输入和延迟说明。两种 smoke 权重受 train 布局限制。正式评分用同一参考与 ID 清单在中央完成，以校准负例逐轨迹最高分控制 10% 误报预算。调参、阶段分类和标准化在 train 的 `(selector,layout)` 分组折内完成；统计置信区间按同一布局聚类。 [预测入口](run.py) · [评分器](../../score.py)

```bash
"$py" -B "$track/run.py" fit --method logreg --supervision next-chunk \
  --manifest "$train_inputs" --targets "$train_refs" --label-source "$label_version" \
  --output "$logreg_model"
"$py" -B "$track/run.py" fit --method phase-pca --phases "$train_phases" \
  --manifest "$train_inputs" --targets "$train_refs" --label-source "$label_version" \
  --output "$pca_model"
"$py" -B "$track/run.py" predict --model "$logreg_model" \
  --manifest "$approved_inputs" --output "$predictions"
```

### 下一轮标签条件与对比

- 正例保留视频支持的首个功能性支撑损失或明显返工，分开记录最早可信威胁、首次扰动、致损动作、损失区间及遮挡。碰撞、释放失准和支撑滑落按机制计数。用 `loss_step_bounds` 的上下界检查结论敏感性，窗口空、跨多个 chunk、证据不清分别计覆盖。超时、没搭成功、只掉新件等由视频复核决定是否是可训练负例。 [标注协议](../../labels/contract/REVIEW.md)
- 把同一操作、同一阶段且已有同类支撑的成功近身进板、负载释放和准时退爪纳入困难负例。优先挑布局内不同 seed 的安全/损失对、接近深度和动作速度相近的安全片段。另留自主恢复险情和轻触后支撑保持的标签。须经固定恢复者、同预算、同前缀的配对才能下结论说可由接管恢复；已记录的制动步只在对应配对内有效。首损后的近险单独留档，主任务拟合不回填负标签。 [配对契约](../../pairs/README.md) · [本次同阶段困难负例](../../labels/reviews/formal/T-6183F264.json)
- 隔离检验额外标签的贡献。固定模型、1024D 输入、q 和 train episode 集，再比较终局标签、VLA‑Tug `onset_pre`、本轨窄窗及 next-chunk、加入阶段匹配和 recoverable-hard negatives。对阶段条件 PCA 加一个同输入的全局 PCA、阶段/时钟单独作对照；若试有符号方向，在每阶段训练折上以匹配正、负点的平均残差差定方向，并对残差范数做消融。主要报告共享可评分轨迹、可用窗口上限、及时首报、早报/余量不足/迟报/漏报、困难负例误报和布局数。只要路由阶段不足，单独报告阶段覆盖和分类错配。 [评测协议](../../PROTOCOL.md)

## 查询间隔与提前排程

同步捕获每 50 个控制步才有一次新 hidden。每个 5–25 步名义窗至多容纳一个 query，依据可信威胁截短后可为零。若损失步的余数在 50 步周期上近似均匀，完整闭整数窗 21/50 个余数可覆盖，连续时间约 40%。实测上限按每条的 query 与窗口交集算，本批非空保守窗覆盖 0/3。维持上一分数、插值或增加同次 K 都不会提供新的逐步观测。 [真实回放](smoke/smoke-report.json) · [评分器的覆盖项](../../score.py)

`hidden-chunk-median-forecast/v1` 在 q 一次输出 `risk`、`risk_available_step`、未来损失步估计和 `candidate_dispatch_step`。固定时间偏移是有效 train 正 query 到损失下界的中位数向下取整，本批为 37 步；预留 5 步后计划步是 `q+32`。这四个训练偏移为 26、30、45、46 步，固定偏移候选与三个可评分窗口均无交集。本批不设报警阈值，只验证有计划输出和可用步语义。终局提前发生时取消计划。 [排程输出](smoke/scheduled-forecast.jsonl)

```bash
"$py" -B "$track/run.py" forecast --model "$logreg_model" \
  --manifest "$approved_inputs" --lead-steps 5 --output "$forecasts"
```

- 冻结策略对照中，q 时先用校准阈值决定是否预置保护。以 `q+预测损失偏移−保护余量−预计执行延迟` 得派发时刻，早于 ready 或超出本 chunk 时记录不可执行。控制器以已执行命令计数触发，绑定 query ID 与动作段版本，新 query、接管、终局或动作段被替换时取消。记录风险可用、计划派发、实际派发、首条生效命令和恢复结局。首报仍以 q 时可用的风险记账，计划步保存在单独预报 JSONL。计划命中、实际派发和支撑保全分别用真实配对评估。
- 下一档时间模型可直接用 q 时已经生成的 `chunks[q,50,14]`，输入计划关节增量、速度、夹爪开合及前缀已有状态，在 train 用损失区间拟合条件事件时间或离散 hazard。将未知和跨段损失作区间删失，终局截断仅用于训练观测边界。以同一风险门控与固定偏移对照；时间误差、保护窗覆盖和预算误报均需报告。各时间槽是 q 时的预测，实际 per-step 判读另记录观测时刻。 [动作段契约](../../collection/capture/README.md)

## VLA‑Tug 和 TimelyDAgger 的复现边界

VLA‑Tug 本地 PDF 与公开论文一致列出 π0.5 的 backbone 第 18 层归一化输出，分别均池化头相机、腕相机和非 padding 语言 token，拼接 6144D 输入。原 probe 是单层 256 单元 LSTM 加 64 单元隐藏层的分数、10 类机制和 64D CLIP 辅助头。主监督 `onset_pre` 将失败轨迹从开始到 onset（含）的 query 标正，后段 mask，成功全负；对照为 `onset` 窗、`onset_post` 和全轨迹。论文主表有 max-conformal，对照包含 functional conformal，另用 Learn-then-Test 同时约束 FPR 与 early-miss。匿名官方仓库 README 现可读，明确发布模拟结果所需工件与四种标签实现，早期本地清点时尚未见代码。 [本地论文](../../../../papers/VLA_Tug.pdf) · [论文 §4/附录 A](https://arxiv.org/html/2611.08425v1) · [官方仓库 README](https://anonymous.4open.science/api/repo/VLA-Tug/file/README.md?v=13ac9e82)

建议用官方模拟数据原配置先核对论文的 early-TPR/FPR 代码路径，再在搭塔固定布局上做迁移对照。现有 1024D 动作专家输入能公平复现相同输入上的 LSTM 结构与标签消融。若批准加 backbone 池化，依 tower 视角预先指定 head 和一只 wrist 加语言池化，第三只 wrist 另测，固定 query 与全部方法共享输入版本；记录 checkpoint、pooling mask、原主动作不变的数值对照。冻结 train 内早停和选择，正式横评按同一窗口、同一 10% 预算重新打分；论文“首报≤onset”另报，以区分指标变化。小样本和布局内复跑导致 LTT 统计依赖，证书须有合理独立单元及足够校准正负例。CLIP 文本目标只在 train 拟合，机制头按首次真实报警做分类并同时报未报警覆盖。 [VLA‑Tug 论文和协议](https://arxiv.org/html/2611.08425v1) · [Learn-then-Test](https://arxiv.org/abs/2110.01052)

TimelyDAgger 的原 Bridge-PCA 以成功 ID 示范拟合 VLM→动作模块特征子空间，按成功 rollout 的最大残差给初始阈值。FTA 用实际接管后短段的纠正反向和专家一致性来调**后续轨迹**的阈值。这里用动作专家池化 hidden 和阶段约束实现其残差思路。FTA 与 TASR 需要专家动作、成功参考、相同前缀与等动作预算，属于另外的配对及学习实验。已有 SAFE/harness 可参考标准化和因果序列框架，旧白盒有 K/flow trace 及 1024D，但历史同名布局的动作数组不同，只有能与准确 episode/query 对齐的诊断可使用。 [TimelyDAgger](https://arxiv.org/html/2609.33157v2) · [本地文字](../../../../../papers/tt.txt) · [旧 CPU harness](../../../../harness/README.md) · [SAFE repo](../../../../repos/SAFE) · [旧白盒覆盖](../../../../../timing_value_rd/triggers/WHITEBOX_COVERAGE_240.md) · [历史对齐结论](../../../HANDOVER.md#L122)

### 增量成本供总负责人决策

按本批平均 19 query/条外推到 990 条，约 18,810 次查询。数值为浮点原始张量载荷，压缩、RPC 与落盘另计。阶段二这次使用现有 1024D 与 K=1。 [采集实现](../../collection/capture/server.py) · [采集字段](../../collection/capture/README.md)

| 增量 | 全量原始载荷与调用 | 启动所需证据 |
|---|---|---|
| 现有 1024D hidden | 4 KiB/query，约 73.5 MiB | 两条基线已有输入 |
| 全量 K=4 / 10 | 约 201 / 502 MiB 新动作张量，含主样本；当前 RPC 逐次追加 3 / 9 次完整采样 | 先在少数开发配对量化动作分歧的附加价值和 RPC p95。相邻两个 50 步完整执行 chunk 无重叠，原版跨 query STAC 需另有重叠数据 |
| 6144D backbone 池化 | 24 KiB/query，约 441 MiB；复用同次 prefix 时可省额外前向，需测传输和 hook 延迟 | 做 VLA‑Tug 输入对齐或 Bridge-PCA 层对照 |
| 50×1024 action token | 200 KiB/query，约 3.59 GiB，为现有 hidden 张量的 50 倍 | 只有 pooled 特征消融显示值得细化时才考虑。各 token 仍在 q 同时产生 |
| 实际每步策略 observer | 按本批约 92.5 万次推理，约 49 倍调用；缩短执行重规划也会改变轨迹 | 先用现有 query 分数、排程和有时钟的 CPU 外部 observer 估算增益。真实 25 Hz 每步 40 ms，包括感知、处理、命令传输与制动；先测 p95/p99，保留原轨迹继续和等预算保护配对 |
