# 搭塔第二轮探针

冻结主候选 `mixed-peak-direct` 在 40 条同 RPC 开发轨迹的四折布局留出上，威胁首报命中 **2/10**，已失撑确认 **6/10**，联合误报 **1/16**。独立终局头识别失败 **27/27**，成功误报 **3/13**，同模态末段覆盖 **40/40**。终局误报超过开发的 10% 预算。 [主报告](archive-02/report.json) · [纯视觉监督对照](visual-02/report.json) · [交付清单](handoff.json)

## 回放给评测方

当前目录用项目根。将 `EVAL_INPUTS` 指到评测方封存的 54 条共同输入，将 `EVAL_PREDICTIONS` 指到新的 JSONL 路径。联合阈值和终局阈值由中央评分器独立锁定。

```bash
export CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py=/media/star/Work/Sim/pi05_env/bin/python
track=benchmark/tracks/probe/race-2
sha256sum -c "$track/frozen-SHA256.txt"
(cd "$track/replay-source" && sha256sum -c SOURCE-SHA256.txt)
"$py" -B "$track/replay-source/$track/run2.py" predict \
  --manifest "$EVAL_INPUTS" \
  --model "$track/archive-02/frozen/mixed-peak-direct.model.json" \
  --output "$EVAL_PREDICTIONS" --verify-prefix
```

模型 JSON 包含全部中心、缩放、系数及截距，加载时逐项核对冻结源码。所有预测行保留同一 ID 清单，历史无同 RPC hidden 和动作段时输出三路空流。 [主模型](archive-02/frozen/mixed-peak-direct.model.json) · [同训练池直报基线](archive-02/frozen/next-chunk-direct.model.json) · [冻结文件哈希](frozen-SHA256.txt) · [源码快照](replay-source/SOURCE-SHA256.txt) · [共同评分合同](../../../race2/PROTOCOL.md)

## 数据和隔离

110 条视觉复核覆盖 79 个迭代布局。其中 40 条为新采同 RPC 样本，来自 37 个布局，有 762 次查询、10 条有独立时点的正例、16 条负例、14 条待判。660 条开放的归档索引去掉与视觉清单重复的 40 个格，留下 620 条新采归档。全拟合输入共 111 个白名单布局、12,705 次查询。归档的 217 条正例来自 R05 持续几何损失，其余 403 条仅作弱参考。归档终局监督只取验收 `verdict`。归档及所有视觉条目都先验证新布局白名单，再读取原件。采集原分组仅用于 receipt 身份验证。各折把测试组及校准组的所有重复布局从视觉和归档的训练池中排除。 [开发输入](../../../development/race-2/inputs/train.jsonl) · [布局白名单](../../../development/race-2/layout_splits.json) · [归档用量](archive-02/used-archive-inputs.jsonl) · [验收后的特征指纹](archive-02/verified-captures.jsonl)

70 条历史空流来自第一轮 30 条和第二轮 40 条，其中 35 条负例、8 条待判、27 条正例。27 条正例中，10 条有正式威胁与损失边界，为搬板扫碰 7 条、夹爪或机械臂接触 3 条。另 17 条为旧试标，可见失撑记录缺少可靠的独立损失起点。在全量布局留出上，威胁和失撑分母分别为 20 条，联合无损分母为 51 条，主候选分别为 **2/20、6/20、1/51**。全量和同模态结果一同提供。历史终局 49 失败、21 成功只用于历史诊断。 [迭代参考](../../../development/race-2/development/references.jsonl) · [覆盖回执](reproducibility.json)

## 模型和布局留出

- 威胁头以当前 1024D hidden 读出本段损失风险，正样本要求损失区间落在真实执行前缀。先兆之前的安全点和明确损失后状态作负样本。校准用轨迹最大分，训练消融将一半负查询损失替换成每轨迹 `logmeanexp` 平滑峰值，保留对高峰的惩罚。比较了严格可见窗、覆盖窗动作段、动作统计、前后 hidden 差、动作融合与视觉近险／回稳片段增权。
- 失撑头只用视觉边界监督，采用当前 hidden 和上一 RPC 的差值。损失下界前为负，区间内屏蔽，上界后的最早两次查询为正，训练另把同轨后两侧查询作成对排序。这个排序来自标注的损失边界。Hide-and-Seek 原方法从弱终局标签估计跃升点，并比较正负轨迹峰值。搭塔输入和该方法的流模型表示都来自末次去噪中速度头之前，但搭塔已在 50 个动作 token 上池化。 [Hide-and-Seek 原文](https://arxiv.org/html/2605.30834v1#S4)
- 终局融合头用当前 hidden、上一 RPC 差值及同次计划动作统计。拟合按独立验收终局监督，在末 50 步内真实发生的查询上训练。推理每次已收 RPC 发分，轨迹长度只供重放终止，中央末段口径选最新有效分。40 条新采开发中的失败 27 条跨 25 个布局，成功 13 条跨 12 个布局。动作头失败 26/27、成功误报 3/13，hidden 头与融合头都为 27/27、3/13，确定性规则保留融合头。纯视觉终局融合为 22/27、2/13。 [各头定义](experiment.py) · [实现](readout.py)

| 同模态开发候选 | 威胁首报 | 失撑确认 | 联合误报 |
| --- | ---: | ---: | ---: |
| 同训练池 next-chunk hidden 直报 | 2/10 | 5/10 | 3/16 |
| 同一读出加固定偏移 | 1/10 | 5/10 | 3/16 |
| 同一读出加动作槽位 | 0/10 | 5/10 | 3/16 |
| 动作窗直报和动作失撑头 | 1/10 | 3/10 | 2/16 |
| hidden 变化与前后成对、两头混合代理训练 | 1/10 | 6/10 | 3/16 |
| 纯视觉 hidden 成对直报 | 0/10 | 6/10 | 1/16 |
| 可见窗威胁头与纯视觉成对失撑头 | 2/10 | 6/10 | 1/16 |
| **当前冻结双头直报** | **2/10** | **6/10** | **1/16** |

四折联合校准负例为 11、13、9、11 条，其中同模态为 8、8、7、8 条。候选选择先在 40 条同模态留出上限制联合误报至 1 条，再优先提高两个通道中较少的命中数、总命中数和威胁命中数，随后比较误报、派发方式和过早确认。打平用名称顺序，两个同分开发候选中的峰值版因此冻结。相对同训练池 next-chunk 直报基线，威胁、失撑和联合误报的配对差为 **0、+10.0、−12.5 个百分点**，按 selector 内整布局 4,000 次重采样，95% 区间分别为 **[−22.2, +25.0]、[−20.0, +44.4]、[−35.3, +13.3]**。三项区间均跨零。3 条近险和 1 条回稳均未触发，实现还报告了不同候选的误报分布。 [逐折分母与候选结果](archive-02/report.json)

## 同步时钟和有效覆盖

预测为 `threat_points`、`loss_points` 和 `terminal_points`，每个点为 `[observed_at, available_at, score]`。主候选三路都在同次阻塞 RPC 和探针处理完成时发射，重放时观测步、可用步都为 q。动作槽位消融在 q 时读完计划动作并决定派发，到预排时间时发射缓存分数，轨迹终止撤销尚未派发项。失撑通道与终局通道始终只在 q 发射。每次 RPC 的审计给出 ID、分数实际可用控制步和 CPU 处理时间。 [同步采集](../../../collection/capture/recorder.py#L28) · [因果回放](replay_probe.py)

40 条同模态中，末次 RPC 到终点相隔 1–50 步，中位 50 步。在 10 条定时正例中，5 条威胁窗内有查询，10 条损失上界后有查询。全量定时正例中有 10 条历史轨迹缺这一信号。主候选的两次命中威胁中位提前 25.5 步，六次失撑确认均在终止前发生，中位延后 334 步，另两次首报过早、两条漏报。此结果说明 hidden 提供了部分损失后判别信号，延迟跨度限制其作为即时失撑证据。全部同模态轨迹在终点前 50 步内都有最近查询，终局分数来自该观测，终点本身没有额外 RPC。完整开发回放的三头 CPU 处理 p50/p95/p99 为 53.0/70.2/90.4 μs，墙钟 RPC 耗时、传输和执行延迟未记录。 [完整开发回放](archive-02/fullfit-development-replay.jsonl) · [回放日志](archive-02/fullfit-development-replay.log)

## 复跑训练

本机 Python 3.11.17、NumPy 1.26.0、SciPy 1.15.3、scikit-learn 1.9.1。在项目根使用新输出目录。需要归档弱监督时读取受中央名单约束的归档特征和物体状态，只作训练标签。普通 `predict` 加载冻结系数和特征输入。

```bash
export CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py=/media/star/Work/Sim/pi05_env/bin/python
track=benchmark/tracks/probe/race-2
"$py" -B "$track/run2.py" experiment --output-dir "$track/recheck-archive"
"$py" -B "$track/run2.py" experiment --without-archive --output-dir "$track/recheck-visual"
```

主训练比较与冻结耗时约 54.7 秒，纯视觉监督对照约 4.9 秒。初跑在报告写入时发现 NumPy 整数序列化错误，修正后产出完整的两个 `02` 实验及独立重训。源码快照与原入口在 110 条迭代输入上分数摘要一致，40 条有信号轨迹共 361 个前缀查询通过截断和终止重放核对。 [主训练日志](archive-02.log) · [纯视觉日志](visual-02.log) · [重训日志](archive-reproduction.log) · [机器可读复现回执](reproducibility.json)
