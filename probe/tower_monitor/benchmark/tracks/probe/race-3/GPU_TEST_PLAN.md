# GPU 时段实验计划

2026-11-26 中国标准时间 18:00–18:45。等待视觉组确认当前 GPU0 作业已停，使用一张本机卡的独立 π0.5 服务。软截止 18:43。远端仿真始终经串行正常 Slurm 单卡。

| 优先级 | 输入和预注册观察 | 实际产物 |
| --- | --- | --- |
| 1 | 4 条训练轨迹，6 个离 q50 样本和各自原 q50 锚点。包括 T-537 q488/491、T-A0 q490/491、T-10D q494 与成功对照 T-130 q488 | 同次动作和 hidden、明示折入噪声域、原锚保真和 GPU RPC 端到端时钟 |
| 2 | 15 条白名单轨迹，中央三折冻结代码触发全部 29 次和 52 个已知 q50 观测锚点 | 4 折留出探针复核威胁、首次告警、确认与误报。暂停步数、按 25 Hz 推算和逾下一驱动斩断分别计 |
| 3 | T-537 严格等命令轨迹的 12 张原始三视图加遥测，固定先验，K=24 真多样本 | 固定 prior 50×1024 action token、2048 视觉语言表示、每样本独立噪声 hash、原观察 hash 对照和有限样本 ACE 稳定性 |
| 4 | 成功 24 布局拟合、成功 12 布局标定、40 条人工复核轨迹（37 个独立开发布局）保留。共 980 个真 q50 重建输入 | 首步逐 token 全 1024 维 LLMD 和 RND-OE，比较同预算的 250/450/500/550/600/650 步结局风险与成功误报。另报 96 维投影与协方差收缩的消融 |
| 5 | 同一 fit/cal/test 布局，预注册 450–600 局部窗口，1,292 次真观测、适用的标定与留出轨迹每个观测 K=12 | FIPER 风格的 RND-OE、Cartesian ACE 与二者同时越阈。VLA-FAIL 风格 LLMD、ACC 与二者任一越阈。同观测和共同前缀分母逐项报告 |

在收集表中保留每个 RPC 的前一命令完成、实际帧来源、请求和回包的时钟。已有录制仅含最终阶段的 mean-pooled hidden 和单动作样本。本计划中新特征为真实模型重新推理；视频回放样本沿用合法的录制帧、已量化三视图和原机器人遥测，原图对照另有真光学采样。真实流水线仍为同步仿真，非暂停结果是根据毫秒和 40 ms 周期折算。

```bash
track=benchmark/tracks/probe/race-3
run="$track/cuda-observations-20261126"
mkdir "$run"
RACE3_GPU0_RELEASED=1 CUDA_VISIBLE_DEVICES=0 RACE3_DIAGNOSTIC_POLICY=1 \
  RACE3_EXPLICIT_NOISE=1 bash "$track/run_shadow_host.sh" cuda 26737 "$run" \
  "$track/cuda-pilot-v2" "$track/cuda-all-gate-v2" "$track/cuda-confirm-v2" "$track/diagnostic-live-raw" \
  "$track/diagnostic-q50-gpu" "$track/diagnostic-phase" 2>&1 | tee "$run/client.log"
```

图像和语言的 SAFECAST 机制由另一条实验线验证。本文的 FIPER 参照原作者实现的分箱公式，双腕各做 3D 格子并平均。VLA-FAIL 的 ACC 用 X5 link6 输出，匹配同一绝对控制槽和共同的未来前缀，本地 x5_fk 对原真实关节与腕位姿误差最大 0.145 mm。固定先验用同一全观测范围共享的标准高斯数组。

[第一批 6 个真实观察](cuda-pilot-v2/shadow-batch-prepared.json) · [全部中央触发时刻](cuda-all-gate-v2/shadow-batch-prepared.json) · [严格原图](diagnostic-live-raw/diagnostic-prepared.json) · [固定 q50 诊断](diagnostic-q50/diagnostic-prepared.json) · [局部多采样清单](diagnostic-phase/diagnostic-prepared.json) · [VLA-FAIL](https://arxiv.org/html/2606.21386v2) · [FIPER](https://arxiv.org/html/2510.09459v1) · [官方 ACE 源码](https://github.com/learnsyslab/fiper/blob/main/evaluation/method_eval_classes/entropy_eval.py)
