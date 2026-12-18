# 强模型与 CAP 接管 SOP

## 强模型

1. 核对任务、selector/layout、轨迹及 objstate。按 [接管点定义](../docs/delivery/TAKEOVER.md) 选请求步，记录实际接管步和恢复锚点。
2. 启动策略服务，用单格确认 14 维动作契约、查询节奏和终局。[WallX / objstate](../sources/sim4090-shared/v2/takeover_wallx/scripts/) · [VPP2](../sources/sim4090-shared/v2/takeover_vpp2/bin/) · [六任务生产入口](../sources/sim4090-work/runtime/)
3. 核对回放漂移、动作长度、终局和三机位。早期的比例网格、best-of-3 和失败重试见 [产线 SOP](strong-policy/timing_value_rd/PIPELINE_SOP.md)。已录制专家 suffix 使用 [1126 v6 回放说明](../docs/delivery/scripts/replay_1126_v6/README.md)。

## CAP

以完整 CAP case JSON 生成队列，校验 anchor、观测和动作。按同版本 Isaac Sim、RoboDojo 资产和 CAP 输入根运行。

```bash
python takeover/cap/build_cap_queue.py "$CAP_ENTRIES" "$CAP_QUEUE"
python takeover/cap/preflight_cap.py "$CAP_QUEUE" "$CAP_PREFLIGHT_REPORT"
python takeover/cap/runtime-v3/cap_replay.py --entry "$CAP_CASE_JSON" --rd-root "$RD_ROOT" --runtime "$PWD/takeover/replay/runtime-v5" --validate-only
```

[CAP worker](cap/cap_worker.sbatch) · [sim4090 批处理](../sources/sim4090-shared/runs/cap-replay-1126/) · [CAP 交付](cap/DELIVERY.md) · [最终打包](delivery-tools/package_robot_takeovers.py)
