# Race-170 搭塔探针

主候选为 **next-chunk LSTM + 动作槽位预排**。在三折布局留出中，首报及时 1/4，误报 1/11。按评测器的 `报警步 + 1` 口径，名义首条保护命令落窗 0/4。冻结时采用 8 个训练轮次、原槽位模型及 `tug-01` 全训练权重。预留一步命令裕量的后续实验在三项指标上打平，沿用先冻结的版本。 [主实验报告](tug-01/report.json) · [后续实验报告](command-01/report.json) · [冻结清单](frozen-SHA256.txt)

## 交给评测方

在 `tower_monitor` 根目录运行。把 `EVAL_INPUTS` 设为评测方封存的 66 条共同输入 JSONL，把 `EVAL_PREDICTIONS` 设为尚未存在的输出文件路径。评测端按同一预算独立校准。

```bash
export CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py=/media/star/Work/Sim/pi05_env/bin/python
track=benchmark/tracks/probe/race-170
sha256sum -c "$track/frozen-SHA256.txt"
(cd "$track/replay-source" && sha256sum -c SOURCE-SHA256.txt)
"$py" -B "$track/replay-source/$track/race.py" predict \
  --manifest "$EVAL_INPUTS" \
  --model "$track/tug-01/frozen/tug-next__slot.model.json" \
  --output "$EVAL_PREDICTIONS" --verify-prefix
```

冻结模型与同目录 NPZ 权重校验 SHA-256。主工作区的 [入口](race.py) 和已验证的 [源码快照入口](replay-source/benchmark/tracks/probe/race-170/race.py) 可互换。模型元数据含 13 个源文件哈希，加载时全部核对。快照再保存了布局清单。旧逻辑回归公平基线可用相同命令，将模型换成 [直报逻辑回归](tug-01/frozen/existing-logreg__direct.model.json)。另外冻结了 [固定偏移逻辑回归](tug-01/frozen/existing-logreg__fixed.model.json)、[全局 PCA](tug-01/frozen/bridge-pca__direct.model.json) 和 [VLA-Tug 式 pre-onset 探针](tug-01/frozen/tug-pre__direct.model.json)。 [主模型](tug-01/frozen/tug-next__slot.model.json) · [LSTM 权重](tug-01/frozen/tug-next__slot.weights.npz) · [源码清单](replay-source/SOURCE-SHA256.txt) · [机器可读交付清单](handoff.json)

## 开发布局结果

28 条视觉复核来自 25 个布局。5 条正例来自 3 个布局，其中 4 条有窗，3 个布局。11 条负例来自 10 个布局，含 2 条近险。12 条待判保留在总分母。每折从视觉负例布局独立划出 3、4、3 条标定轨迹，按每轨最高分和 10% 预算锁阈值。其复跑布局全部从该折训练中排除。现有 50 步查询网格覆盖 1/4 个可评分窗口。 [主实验逐折结果](tug-01/report.json)

| 候选 | 及时首报 | 每轨误报 | 名义首条命令落窗 |
| --- | ---: | ---: | ---: |
| 既有 hidden 逻辑回归直报 | 0/4 | 3/11 | 0/4 |
| 同一逻辑回归 + 固定偏移 / 动作重心 | 0/4 / 0/4 | 3/11 / 3/11 | 0/4 / 0/4 |
| 同一逻辑回归 + 学习动作槽位 | 1/4 | 3/11 | 0/4 |
| TimelyDAgger 式全局 PCA | 0/4 | 3/11 | 0/4 |
| 既有阶段 PCA | 0/4 | 2/11 | 0/4 |
| VLA-Tug 式 pre-onset / onset 监督直报 | 0/4 / 0/4 | 1/11 / 1/11 | 0/4 / 0/4 |
| next-chunk LSTM 直报 / 固定偏移 / 动作重心 | 0/4 / 0/4 / 0/4 | 1/11 / 1/11 / 1/11 | 0/4 / 0/4 / 0/4 |
| **next-chunk LSTM + 学习动作槽位** | **1/4** | **1/11** | **0/4** |
| 同一 LSTM + 预留一步命令裕量 | 1/4 | 1/11 | 0/4 |
| 布局与动作匹配 LSTM + 步骤裕量 | 0/4 | 2/11 | 0/4 |
| 同一匹配 LSTM 加暂态扰动负例 + 步骤裕量 | 0/4 | 2/11 | 0/4 |

主候选的其余窗口结果为早报 1、余量不足 1、漏报 1。两个视觉近险均未触发。与原逻辑回归直报相比，及时召回差 +25 个百分点，95% 布局配对重采样区间 0 至 +50。误报率差 −18.2 个百分点，区间 −40.0 至 −7.7。按 selector 内整布局重采样 4,000 次，区间条件于本批布局和折阈值。只有 3 个正例布局，及时结果取决于一条轨迹。开发结果用于选候选，正式效果由 66 条共同输入的统一评测确定。 [逐条候选比较](tug-01/report.json) · [快速候选](fast-01/report.json) · [后续消融](command-01/report.json)

## 数据和方法

- 通过冻结布局清单枚举 r03–r08 的 99 个 train 布局，共 594 条、11,434 次同 RPC 查询。28 条使用视觉参考，另外 566 条用 R05 首次持续支撑损失作训练代理，其中 200 条正例和 366 条负例。视觉待判查询屏蔽。接收回执逐个核对动作和 hidden 文件、RPC 配对摘要及已下发动作前缀。仿真物体状态用于生成 train 标签、阶段和扰动例。推理读取冻结权重和特征输入清单。 [布局清单](../../../layout_splits.json) · [训练读数和代理生成](data.py) · [验收后特征清单](tug-01/verified-feature-inventory.jsonl)
- 负例消融比较原等轨权重、等布局与来源权重、同布局不同轨迹和跨布局的计划动作近邻。匹配版还纳入损失前保守缓冲区之外的正轨迹前缀，给视觉近险加权。额外的扰动采样在通过任务且无 R05 持续损失的归档轨迹中找连续 3–25 步的已承诺构件短暂位移、下落或急动，要求后续至少 12 步退出该条件，在 11 个布局获得 14 条训练样本。该代理描述实际自主回稳。本批可评分视觉负例没有 `recovered_disturbance`，无法估计真实接管的可恢复性。 [匹配训练](learn.py) · [扰动消融入口](iterate.py) · [扰动训练清单](command-01/train-transient-negatives.jsonl)
- VLA-Tug 论文使用 π0.5 第 18 层归一化 backbone 输出，分别池化 agent 相机、腕相机和指令，拼接成 6144 维。这里的 π0.5 输入为末次去噪的动作专家 50 个 token 的 1024 维均值。保留单层 256 单元 LSTM、64 单元 ReLU 分数头和 3×10⁻⁴ Adam，固定训练 8 轮。`onset_pre` 将首次扰动下界前及当步设为正，之后屏蔽。`onset` 在 60 个控制步窗内标正，窗前标负，之后屏蔽。无扰动区间时用损失下界。主模型以实际动作段完整包含首损区间为正例。塔试验的分数头、标注时间定义和中央阈值口径对应本任务。论文另有机制头、CLIP 语义头和 Learn-then-Test 保证。 [论文方法与附录](https://arxiv.org/html/2611.08425v1#S4) · [原作者代码说明](https://anonymous.4open.science/api/repo/VLA-Tug/file/README.md?v=13ac9e82)
- TimelyDAgger 在成功 ID 专家示范的 VLM→动作桥接特征上拟合 PCA，用 L2 重建残差和成功校准运行的每轨最大值。这里用成功且代理无损的 train 自运行和动作专家 hidden，比较固定 rank 8 的全局残差和既有阶段残差。FTA 需要接管后专家反向纠正和策略–专家一致性，再修改后续轨迹阈值。TASR 使用配对专家片段，均超出本批开放输入。动作消融另借鉴 FailureSpot 的动作幅度线索，当前 K=1 是单样本、整段 50 步无重叠，原论文的跨段重叠一致性无法复算。 [TimelyDAgger](https://arxiv.org/html/2609.33157v2#S4) · [FailureSpot](https://arxiv.org/html/2609.04277v1#S3)

## 可用时刻与控制假设

采集器阻塞等待同次 RPC，在 q 的控制计数下返回完整动作段与 hidden。直接分数在 q 可用。槽位模型在 q 根据 50 条已规划命令的相对运动和能量分布，输出当段内一个派发步。权重在训练窗内的区间概率上拟合。到计划步前只有已缓存分数和动作段时钟，回放用终止事件撤销没有后续命令的派发。模型字段没有绝对轨迹步数、布局 ID 或终局。动作段内的相对步和在线可见的前缀状态用于计时与时序读出。 [采集器](../../../collection/capture/recorder.py#L28) · [派发回放](evaluate.py)

`points` 每个元素为 `[observed_at, available_at, score]`，对预排候选表示 `[q, 计划到点发射步, 缓存风险]`。`query_audit` 独立记录 q 的 `risk_available_at`、RPC ID、计划/发射步、撤销状态和名义首条命令步。唯一开发及时例中，q=450，派发步 490，窗口 [489,490]，名义首条命令 491。CPU 本机完整回放处理每次风险分数 p50/p95 约 0.49/0.99 ms，包含 LSTM 计算，时序回放另记录排程 CPU 时间。记录未采集 RPC 墙钟或设备制动延迟。 [完整回放](tug-01/fullfit-train-replay.jsonl) · [复现回执](reproducibility.json)

## 复跑训练

运行环境为本机 Python 3.11.17、NumPy 1.26.0、SciPy 1.15.3、scikit-learn 1.9.1、PyTorch 2.7.0+cu128 的 CPU 模式。以下输出目录须为新目录。

```bash
export CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py=/media/star/Work/Sim/pi05_env/bin/python
track=benchmark/tracks/probe/race-170
"$py" -B "$track/race.py" experiment --output-dir "$track/recheck-fast"
"$py" -B "$track/race.py" experiment \
  --methods existing-logreg bridge-pca tug-pre tug-onset tug-next \
  --epochs 8 --output-dir "$track/recheck-tug"
"$py" -B "$track/iterate.py" --output-dir "$track/recheck-command"
```

快线、时序、命令预算三次完成，耗时 34.9、57.6、58.9 秒。独立重训复得 8 个冻结文件、11 套布局留出分数摘要，逐字节或逐分数一致。源码快照与原入口在 28 条训练输入的冻结模型回放中逐点一致，528 次 RPC 审计、522 个发射分数、6 个终止撤销全部核对，另外移除后缀核对 250 个前缀查询。既有 `run.py` 与新入口的逻辑回归直报逐点一致，28 条共 528 点。 [快线回执](fast-01.log) · [时序回执](tug-01.log) · [实验回执](command-01.log) · [独立重训回执](tug-reproduction.log) · [源数据及分数摘要](reproducibility.json)
