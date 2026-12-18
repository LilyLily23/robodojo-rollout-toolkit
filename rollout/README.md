# Rollout SOP

两个版本使用六任务布局、固定 episode seed 和 π0.5 检查点 `RoboDojo-sim-arx_x5-joint-0/59999`。每轮 1,020 格，保留成功和失败。先生成计划，再做单格和多任务短测。

## objstate

```bash
python rollout/objstate/raw-launch/raw_rollout.py plan --canary --historical rollout/layouts/queue_clean_r1_all.tsv --plan /tmp/rd-objstate-canary.jsonl
```

按 [原始 rollout Runbook](objstate/raw-launch/README.md) 配置仿真和策略。`--driver` 指向 [r1124 driver](../sources/sim4090-shared/v2/farm_r1124/ops/farm_rollout_r1124.py)，与同目录的 objstate、obs_shrink、real_verdict 配套。Isaac Sim 6.2 使用 [兼容层](objstate/sim62/README.md)。用 [raw_sync.py](objstate/raw-sync/raw_sync.py) 的 `verify-cell` 核对视频、状态和身份。[状态索引及恢复](../docs/delivery/OBJSTATE.md)

## objstate + hidden

```bash
python rollout/objstate-hidden/launcher/probe_rollout.py plan --canary --historical rollout/layouts/queue_clean_r1_all.tsv --plan /tmp/rd-hidden-canary.jsonl
```

本机使用 [两轮采集套件](objstate-hidden/RUN.md)，集群使用 [sim4090 capture-v7](../sources/sim4090-shared/runs/pi05-probe-20261201/tools/capture-v7/)。折衣正式采集用 Isaac Sim 5.1，sim4090 正式采集的其余五任务用 6.2。将 `--legacy-driver` 指向对应 r1124 驱动。运行远端快照的 `probe_verify.py` 时，可用 `PI05_PROBE_RAW_SYNC` 指定仓库内 `rollout/objstate/raw-sync/raw_sync.py` 的绝对路径。

每次查询保存 `[50,14]` 动作预测及四组 BF16 hidden，`probe/alignment.jsonl` 记录同次 RPC 的观测步、帧号、仿真时钟及执行区间。验收核对查询身份、形状和实际动作前缀。[探针 SOP](../probe/README.md)
