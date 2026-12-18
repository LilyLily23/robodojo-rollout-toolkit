# RoboDojo Rollout Toolkit

六任务仿真的源码、SOP 和提示词，汇集本机、dev113 和 sim4090 的交付与生产版本。

| 流程 | 入口 | 产物 |
| --- | --- | --- |
| π0.5 rollout · objstate | [Rollout SOP](rollout/README.md#objstate) | 三机位视频、轨迹、逐步物体状态、终局 |
| π0.5 rollout · objstate + hidden | [Rollout SOP](rollout/README.md#objstate--hidden) | 同次推理动作及 VLM/AE hidden、帧/步对齐 |
| NVIDIA FLORA 判 E 点 | [FLORA SOP](flora/README.md) | 逐帧分数、候选区间及 E 点 |
| 强模型与 CAP 接管 | [接管 SOP](takeover/README.md) | WallX/VPP2、CAP 恢复回放、验收和导出 |
| 探针 rollout 数据生产 | [探针 SOP](probe/README.md) | 同次采集、10/25 步离线补采、验证与发布 |
| GPT-6.2 Sol 判 A/B 点 | [A/B SOP](annotation/README.md) | 分镜、台账、A/B JSON、三机位复核页 |

[提示词索引](prompts/README.md) · [来源与依赖](docs/SOURCES.md) · [数据格式](docs/delivery/SCHEMA.md)

历史脚本保留原路径和批次参数。复现需准备匹配的 RoboDojo、Isaac Sim、策略环境、权重和资产。布局表、A/B 标签和复核台账随包提供，视频与逐步张量由原始交付提供。
