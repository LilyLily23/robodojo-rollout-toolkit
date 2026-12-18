# R3/R4 π0.5 离线 hidden 补采

本目录是对同级 `raw/round-03` 和 `raw/round-04` 的补充，不是新的仿真轨迹。使用 `RoboDojo-sim-arx_x5-joint-0/59999`，从每条归档轨迹的三路 H.264 视频和逐步状态重建输入，再运行一次独立的 π0.5 推理。预测出的动作未执行，不改变原始轨迹、原 50 步 hidden 或终局判定。

4090 正式推理检查点的 18 个权重、归一化和元数据文件（不含训练状态）共 12,440,992,402 字节，逐文件 SHA-256 与本机对应检查点相同。以相对路径为键、`[字节数, SHA-256]` 为值的映射，经 Python `json.dumps(..., sort_keys=True)` 序列化后的 SHA-256 为 `80a57cf365c7e07ebb3efe6e9ac699c1fabf8f703acc824f1a9ee30e5b4442fb`。

## 如何取 10 步或 25 步数据

- 统一用从 0 开始的已执行控制步数 `t`。采集范围 `0 <= t < episode.steps`，不含终止后的状态。计算 10 步网格和 25 步网格的并集；共同点都是原 50 步查询，直接读取原 `raw/<episode>/probe/alignment.jsonl` 和对应 `probe/hidden/query-*/arrays.npz`。不会重新覆盖这些原点。
- 新增点按 `<round>/<task>/selectorN/layoutM/arrays.npz` 保存，每条轨迹一个无损压缩 NPZ，首维按 `control_step` 升序。布尔数组 `grid_10`、`grid_25` 分别筛选两种网格。两轮原始点 22,975、新增点 112,195；合并后 10 步网格有 112,766 点，25 步网格有 45,379 点。
- `video_frame` 是三机位共用的 0 基帧号，等于 `t + t // 50`。`state_row` 是 `traj.npz`/`objstate.npz` 的 0 基状态行，等于 `t-1`，对应执行第 `t` 个控制命令后的状态。`replay_state` 是实际送入 adapter 之前的 14 维重建状态。`receipt.json` 保存输入来源、恢复出的指令、计划摘要、原查询 token 复核量和归档摘要。

例如在 4090 上读取一条轨迹的 25 步网格，并保留每个点的来源：

```python
import json
from pathlib import Path

import ml_dtypes
import numpy as np

delivery = Path('/shared/public/hehexie/Sim/delivery_20261201')
episode = Path('round-03/build_tower/selector0/layout0')
stride = 25  # 或 10
raw = delivery / 'raw' / episode
dense = delivery / 'dense_replay_r3r4' / episode
samples = {}
with np.load(dense / 'arrays.npz', allow_pickle=False) as data:
    selected = data[f'grid_{stride}']
    for step, hidden in zip(data['control_step'][selected], data['vlm_pooled'][selected]):
        samples[int(step)] = ('offline', hidden.view(ml_dtypes.bfloat16))
for line in (raw / 'probe/alignment.jsonl').read_text().splitlines():
    row = json.loads(line)
    step = row['control_step']
    assert step not in samples
    with np.load(raw / 'probe' / row['probe_chunk'] / 'arrays.npz', allow_pickle=False) as data:
        samples[step] = ('live', data['vlm_pooled'].view(ml_dtypes.bfloat16))
ordered_steps = sorted(samples)
assert ordered_steps == list(range(0, json.loads((raw / 'episode.json').read_text())['steps'], stride))
```

## 输出与原规格一致

| 字段 | 每个新增点的形状 | 含义 |
| --- | --- | --- |
| `vlm_pooled` | `[19,4,2048]` | 18 个 block + 最终归一化，依次为头、左腕、右腕、有效文本的池化 |
| `ae_pooled` | `[19,10,1024]` | 18 个 block + 最终归一化，每个去噪步对动作位置池化 |
| `ae_final_tokens` | `[10,50,1024]` | 每个去噪步的最终归一化动作 token |
| `ae_selected_tokens` | `[3,2,50,1024]` | block 6/12/16 在去噪步 1/10 的动作 token |

四组 BF16 张量保留原始小端 `<u2` 位模式，使用 `np.load(path, allow_pickle=False)` 和 `array.view(ml_dtypes.bfloat16)`。另保存原规格的文本 token ID、有效 mask、指令/状态 token 区间、分组 token 数、去噪时刻、选定 block/去噪步和 `predicted_actions[N,50,14]`。新动作只用于研究，不对应执行区间，也没有原轨迹 RPC ID。

## 精度与可复现性

视频是已录制的 H.264 解码 RGB，不是原始相机 buffer。臂关节角取逐步实测值，指令从该轨迹真实查询的 tokenizer 输入还原。原夹爪输入是控制器的限速后目标，而非实测夹爪位置；补采用归档的指尖位置和速度向前回推 3.2 ms，按 `[-0.01,0.044]` 归一化，对上一条夹爪指令重建 ±0.2 限速。原始进入最后物理步之前的夹爪状态没有单独记录，因此这是估计。即使 token 一致，视频编码和 GPU 数值路径也可能改变输出。不要把离线补采值当成线上 action-producing hidden。

新增点用 `jax.random.fold_in(jax.random.fold_in(jax.random.key(policy_seed), 0x44524E53), control_step)` 作为 stock policy 的预拆分 key，不消耗原始策略 RNG 序列。原 50 步短测对照单独恢复真实 pre-split key；参见 `canary-audit.json`。

两轮六任务各取一条轨迹，12 个第 50 步对照点的 token ID 均与原记录一致。另用 96 条未参与拟合的轨迹检查状态重建，949 个非零步原查询中 931 个的有效 token 完全一致（98.10%）。下表比较的是用重建观测重新推理和原推理的 **整张张量展平后的余弦相似度**，不代表逐层误差上界，也不能单独归因于视频压缩。

| 隐藏张量 | 12 点中位数 | 12 点最小值 |
| --- | ---: | ---: |
| `vlm_pooled` | 0.999860 | 0.992312 |
| `ae_pooled` | 0.999834 | 0.976864 |
| `ae_final_tokens` | 0.999847 | 0.923159 |
| `ae_selected_tokens` | 0.999643 | 0.962074 |

动作专家末层的最低相似度来自 R3 倒液的 `selector0/layout0` 第 50 步。分析跨 50 步边界的表征变化时，应保留真实/离线来源标签，避免把重建差异当成任务事件。

`source-audit.json` 记录全量复核：两轮共 35,215 个补采输入文件与原始封存 SHA-256 一致，覆盖三机位视频、轨迹、逐步状态、原查询对齐及原查询数组。`manifest.json`、`inventory.jsonl` 和 `SHA256SUMS` 是本补采包独立的封存清单。
