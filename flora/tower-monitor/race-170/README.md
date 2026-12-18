# Race-170 VLM 与奖励模型

## 冻结候选

**OmniJev-0.8B v1.1 单前向、逐步检查新帧。** 四路开发对照均为 0/4 及时首报、2/11 误报。按运行前确定的留布局选择规则，候选凭 3/4 窗口有评分胜出。开发阈值只用于诊断，正式阈值由评测方用公共校准负例确定。 [冻结配置](candidate.json) · [代码与模型清单指纹](frozen.sha256) · [全量开发比较](evidence/development-comparison.json)

评测方在单张已分配 CUDA 卡上提供中性头部清单与新输出目录，使用下文的 `TOWER_OMNI_*` 环境配置。

```bash
bash benchmark/tracks/vlm/race-170/run_frozen.sh "$neutral_manifest" "$new_output"
```

## 开发实测

| 方法 | 已完成评分 | 忙丢 | 至结束前有可用控制步 | 请求到返回 p50/p95 | 已见帧到返回 p95 | 有评分窗口 | 及时首报 | 每轨误报 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 原版 OmniJev，4090 | 5,178 | 16 | 5,151 | 123.7 / 140.5 ms | 372.9 ms | 1/4 | 0/4 | 2/11 |
| 单前向 OmniJev，4090 | 7,178 | 506 | 7,157 | 51.1 / 58.0 ms | 195.3 ms | 3/4 | 0/4 | 2/11 |
| FLORA Terminal，A100 | 2,586 | 2,608 | 2,559 | 295.4 / 311.1 ms | 537.1 ms | 1/4 | 0/4 | 2/11 |
| FLORA 25 步回退，A100 | 2,586 | 2,608 | 2,559 | 共享 Terminal 推理 | 共享 Terminal 推理 | 1/4 | 0/4 | 2/11 |

固定网格的两路各有 5,194 个时钟点。新帧调度检查了 25,986 个控制步，其中 112 次无已解码帧，18,190 次没有新帧。剩余 7,684 次是可提交的检查，工作进程忙丢其中 506 次。新前向的面板和清理 p95 从 29.2 ms 降到 0.5 ms，图像处理器 p95 从 17.3 ms 降到 11.7 ms，前向和读回 p95 从 86.9 ms 降到 39.3 ms。16 个严格匹配的 CUDA 输入上分数最大绝对差为 0.0055，CPU 匹配实验中四位小数输出全部一致。固定回退的 CPU 更新 p95 为 0.000268 ms。 [4090 基线](evidence/development-omni-base/summary.json) · [4090 单前向](evidence/development-omni-single-fresh/summary.json) · [同输入 CUDA 对照](evidence/omni-single-equivalence-cuda.json) · [A100 Terminal](evidence/development-flora-terminal/summary.json) · [回退耗时](evidence/flora-regress-processing.json)

候选共提供 9 个干预窗内分数和 10 个窗内名义控制步，基线分别为 4 和 6。4 个窗口里，候选仅 1 个窗收到取自风险已确认之后图像的分数。两种 OmniJev 各有 1 次正例迟报，另外 3 个有窗正例均漏报。FLORA 两种读数的 4 个有窗正例全部漏报。该实验回放实测服务延迟，报警时间与首个可接收分数的命令步位于名义时钟上。 [逐条开发诊断](evidence/development-comparison.json) · [作业记录](JOBS.md)

## 开发范围

同一份 28 条新采 train 布局输入上运行真实模型。裁决包含 11 条负例、5 条正例、12 条待判。4 条正例有可干预窗口，涉及 3 个布局，其中三个窗口仅 2 或 3 步。开发发布的输入索引、参考清单和逐视频 SHA-256 已记录。运行端只收匿名头部 H.264 视频、帧步映射与 ID。当前对比无需训练监督。 [开发输入](../../../development/race-170/inputs/train.jsonl) · [开发参考](../../../development/race-170/development/references.jsonl) · [匿名清单](evidence/development-input-manifest.json) · [媒体指纹](evidence/development-input-provenance.json)

## 可复跑实验

| 方法 | 输入与打分 | 调度 |
| --- | --- | --- |
| `omni-base` | OmniJev 0.8B v1.1，原版 `noul`，图像取最新可解码帧及前 5、10 步，320 px 最长边，单头部机位。固定问题为未来一秒内是否会扰动已经摆放的块或板并造成支撑损失。 | 5 步一次，单工作进程，忙时跳过。 |
| `omni-single-fresh` | 同一权重、问题与短窗规则。内存面板与原版 PNG 面板逐像素相同。一个空文本选择只需一次因果前向，使用原版决策头、温度和读出规则。 | 每个控制步检查，解码水位新于上次请求且工作进程空闲时才提交。 |
| `flora-terminal` | 旧 A100 的真实 FLORA Rewarder 27B。用初始、当前前缀的中点和最新已见帧。重复最新帧以符合模型偶数接口，元数据止于当前。`r = (5 − E[terminal]) / 4`。 | 5 步一次，单工作进程，忙时跳过。 |
| `flora-regress` | 共享相同 FLORA 输出。对最近 25 观察步内已返回的分数维护最低 `r`，风险取当前 `r` 高出该最小值的正部。首个分数为零。 | 继承同一次 FLORA 调度，额外计入增量更新的实测 CPU 延迟。 |

运行服务以固定合成 RGB 做一次预热，然后才开始轨迹时钟。所有方法使用同一套帧步表和 `packet-causal`，H.264 解码器只接收采集步小于请求步的包。模型调用只收已解码图像和固定问题或任务文本。测试将截止步以后的包替换为禁止解码的对象，12 个开发 RGB 窗口的时间点和 RGB SHA-256 完全相同。预测的三元组是 `[observed_at, available_at, score]`，其中 `available_at = request_step + replay_ms × 25 / 1000`。第一条可能接收评分的控制命令为 `floor(available_at) + 1`，真实发布需接入控制进程时钟继续测到命令生效。 [包守卫实验](evidence/guarded-packet-audit.json) · [全量回放核验](verify_replay.py) · [模型来源](SOURCES.md)

在 `tower_monitor` 根目录执行，下面三个运行目录均须是新路径。GPU 端有评测方提供的匿名清单时可以直接从运行命令开始。

```bash
track=benchmark/tracks/vlm/race-170
race=benchmark/development/race-170
run=$(mktemp -d /tmp/tower-race170.XXXXXX)
/usr/bin/python3 -B "$track/stage_inputs.py" "$race/inputs/train.jsonl" "$run/head"

# 本地已有的只读工件与验证过的解释器。各主机替换为对应路径。
export CUDA_VISIBLE_DEVICES=0
export TOWER_OMNI_ASSETS=/tmp/tower-vlm-sources-qjy2txob/gpu-assets
export TOWER_OMNI_DEPS=/tmp/tower-vlm-sources-qjy2txob/runtime
export TOWER_OMNI_PYTHON=/home/star/miniconda3/envs/wallx/bin/python
bash "$track/launch_omni.sh" "$run/head/manifest.json" "$run/omni-base" omni-base --stride-steps 5
bash "$track/launch_omni.sh" "$run/head/manifest.json" "$run/omni-single-fresh" omni-single --stride-steps 1 --on-fresh-frame
```

OmniJev 本地验证环境为 Python 3.10.22，Torch 2.10.0（CUDA 12.8），Transformers 5.8.1，PEFT 0.19.1，PyAV 17.1.0，Pillow 11.3.0，tokenizers 0.22.2，huggingface-hub 1.33.0，safetensors 0.8.0，Accelerate 1.13.0，Triton 3.6.0 和 fla-core 0.4.2。若复用另一环境，先按版本核验 `huggingface-hub>=1.5.0,<2` 和 `tokenizers>=0.22,<=0.23.0`。可在已有 Torch 的环境以 `python -m pip install --target "$isolated_deps" 'transformers==5.8.1' 'peft==0.19.1'` 做隔离覆盖，并运行本目录的权重哈希校验。现成 Slurm 工件位置与基线命令可由此前 `14288`、`14289` 作业的提交记录定位，当前完整开发跑使用本地 48 GiB RTX 4090。

在旧 A100 运行时，将匿名 `head/` 与此目录的运行脚本及父目录 [backends.py](../backends.py)、[causal_frames.py](../causal_frames.py)、[score_replay.py](../score_replay.py) 原样复制到独立目录。使用经授权且空闲的单卡，运行入口保留已分配的 `CUDA_VISIBLE_DEVICES`。

```bash
bash "$track/launch_flora.sh" "$run/head/manifest.json" "$run/flora-terminal" --stride-steps 5
/usr/bin/python3 -B "$track/prefix_regress.py" "$run/flora-terminal/predictions.jsonl" \
  --output "$run/flora-regress.jsonl"
```

每个完整模型运行输出独立的 `predictions.jsonl`、`timings.jsonl` 和 `summary.json`。以下比较仅接受新采 train 布局。每个布局评估时只用其他布局的负例最大值确定开发诊断阈值。选择顺序为满足 10% 误报预算、及时首报数、误报较少、有窗口内评分的轨迹数以及端到端 p95。所选方法的正式阈值由评测方按共同校准组单独确定。

```bash
/usr/bin/python3 -B "$track/compare_development.py" "$race/development/references.jsonl" \
  --run omni-base "$run/omni-base/predictions.jsonl" "$run/omni-base/summary.json" \
  --run omni-single-fresh "$run/omni-single-fresh/predictions.jsonl" "$run/omni-single-fresh/summary.json" \
  --run flora-terminal "$run/flora-terminal/predictions.jsonl" "$run/flora-terminal/summary.json" \
  --run flora-regress "$run/flora-regress.jsonl" "$run/flora-terminal/summary.json" \
  --output "$run/compare.json"
```
