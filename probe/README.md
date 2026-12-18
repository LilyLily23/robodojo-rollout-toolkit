# 探针 rollout 数据生产 SOP

- [两轮在线采集](../rollout/README.md#objstate--hidden) 保存实际产出动作的同一次 forward 的 VLM/AE hidden、动作、文本 token 和步/帧对齐。[hidden 格式](../rollout/objstate-hidden/hidden/README.md) · [对齐](../rollout/objstate-hidden/alignment/README.md) · [验收](../rollout/objstate-hidden/verify/README.md)
- [10/25 步离线补采](dense-replay-r3r4/README.md) 从三路 H.264 和逐步状态重建观测，复用共同的原 50 步查询点。新增查询用独立推理生成，其预测动作未进入仿真。保留来源与 SHA-256 收据。
- [搭塔专项采集](tower_monitor/benchmark/collection/capture/README.md) 包含策略服务、采集和验证。[探针迭代](r3r4_probe/) · [配对、回放及报警评估](experiments/probe_first_alarm_20261205/)
