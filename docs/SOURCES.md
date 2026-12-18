# 来源与运行依赖

| 来源 | 范围 | 归档位置 |
| --- | --- | --- |
| 本机 Sim | 12-01 交付、原始与带 hidden 的启动目录、12-16 补采、11-26 接管与回放、A/B 标注 | [rollout](../rollout/) · [probe](../probe/) · [takeover](../takeover/) · [annotation](../annotation/) |
| dev113 Sim | `/mnt/public/hhx/Sim` 的 FLORA 视频验收、续跑及交付脚本 | [dev113 Sim](../sources/dev113-sim/) |
| dev113 FLORA | `/root/flora_work` 的安装、推理、分片和批次脚本 | [dev113 FLORA](../flora/dev113/) |
| sim4090 共享 Sim | `/shared/public/hehexie/Sim` 的 r1124、采集、CAP、VPP2、WallX、部署与集群脚本 | [sim4090 shared](../sources/sim4090-shared/) |
| sim4090 工作 Sim | `~/Projects/Sim` 的运行时、仿真入口与交接说明 | [sim4090 work](../sources/sim4090-work/) |

策略服务需要 RoboDojo 对应的 XPolicyLab 和 OpenPI，还有模型特定权重、归一化元数据与 CUDA 环境。仿真需要 Isaac Sim、IsaacLab、RoboDojo 任务资产与配置。CAP 数据打包需要 PyArrow，历史 A/B 复核用 Python、PyAV、Pillow、NumPy、SciPy 和 Node.js。历史集群脚本依赖 Slurm、各节点的绝对路径和运行用户环境。先核对保存目录、模型配置及输入数据结构，再从各 SOP 的单格命令开始。

RoboDojo 参见 [上游仓库](https://github.com/robodojo-benchmark/RoboDojo)，OpenPI 参见 [上游仓库](https://github.com/Physical-Intelligence/openpi)。涉及 FLORA 的模板按 FLORA 的原始仓库和源码版本定位。涉及现有资产的实验文档仍使用历史路径和样本引用。
