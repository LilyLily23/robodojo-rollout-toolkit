# 仿真策略任务指令

π0.5 使用 RoboDojo episode 的任务指令。场景相关指令及 layout 配置由选定的 RoboDojo 任务初始化产生。保留同一个任务、selector/layout、随机种子和配置，以保证 prompt 来源一致。[r1124 源码](../sources/sim4090-shared/v2/farm_r1124/ops/farm_rollout_r1124.py)

WallX/VPP2 历史执行逻辑及可能的任务指令覆盖位于对应版本驱动。CAP 回放读取已生成的 case 输入、状态和动作，不在回放时调用文本模型。用于标注的六任务文本见 [FLORA](FLORA.md)。[WallX](../sources/sim4090-shared/v2/takeover_wallx/scripts/) · [VPP2](../sources/sim4090-shared/v2/takeover_vpp2/bin/) · [CAP 回放](../takeover/cap/runtime-v3/cap_replay.py)
