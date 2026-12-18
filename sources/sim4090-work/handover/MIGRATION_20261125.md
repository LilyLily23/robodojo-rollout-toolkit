# TimingValue-RD 迁移交接

新集群入口为 `ssh -p 65301 hehexie@112.49.20.163`。开发机有 8 张 48 GB RTX 4090，4 台计算节点另有 32 张卡，由 Slurm 调度。两处目录都在共享 CephFS，Slurm 作业可以用同样的路径。

| 内容 | 新机路径 |
| --- | --- |
| 主工作区、代码和 uv 环境 | `/shared/home/hehexie/Projects/Sim` |
| 旧交付、r1124、实验档和权重 | `/shared/public/hehexie/Sim` |
| 旧 arm4 交付与双轮输入 | 数据根下的 `delivery_20261118/` |
| r1124 farm、接管快照与验证记录 | 数据根下的 `v2/farm_r1124/` |
| 双轮原始 farm | 数据根下的 `v2/farm_clean_r1/`、`v2/farm_clean_r2/` |
| v4 查看器 | 数据根下的 `takeover_effect_v4.html`。保留其相对的 `flora_videos/` 和 `delivery_20261118/` |
| 历史 DAgger 和配对输入 | 数据根下的 `v2/dagger_v1/`、`v2/farm_sync/` |
| RoboDojo 资源与机器人扩展资产 | 数据根下的 `projects/RoboDojo/Assets/`、`assets/x1pro-assets/` |
| π0.5 与 WallX 权重 | 数据根下的 `pi05_ckpt/RoboDojo-sim-arx_x5-joint-0/59999/`、`v2/takeover_4090/ckpts/wall-oss-1.0-lite-robodojo/` |
| 两套策略、仿真及单格运行入口 | 工作区下的 `runtime/policy/`、`runtime/sim/`、`runtime/run-r1124.sh` |

旧 node1 和 node2 的 `yrfs` 共享卷只迁一份。目标环境使用新集群的 uv 缓存重建，历史脚本原样保存。新入口负责定位共享数据和正确的 `PYTHONPATH`。新机的 cuRobo 规划器在旧绝对路径缺失时从配置文件所在的机器人目录查找对应 URDF 和资产。r1124 启动器将新机视频暂存放在输出目录所在的文件系统，以便原子发布视频。原始源码分别保存在 `handover/curobo_planner.original.py` 和 `handover/eval_env.original.py`。RoboDojo 资源文件按源 SHA-256 原样复现。

## 运行方式

短测试使用 dev 的一张空卡。批量任务由 Slurm 调度，沿用它分配的 `CUDA_VISIBLE_DEVICES`，每个仿真进程处理一格。回环策略服务和客户端部署在同一节点。启动器参数和依赖版本详见两份运行说明。[仿真说明](../runtime/sim/README.md) · [策略说明](../runtime/policy/README.md)

```bash
cd ~/Projects/Sim
runtime/policy/policy.sh pi05 assets
runtime/policy/policy.sh wallx assets
runtime/run-r1124.sh --help

# 从已迁移布料样本做单格恢复测试
sim_data=/shared/public/hehexie/Sim
mkdir -p "$sim_data/runs/r1124"
out=$(mktemp -d "$sim_data/runs/r1124/smoke.XXXXXXXX")
sbatch --output="$out/slurm-%j.log" runtime/smoke-r1124.sbatch "$out"
```

开发机短测先用 `runtime/run-r1124.sh --dev-gpu GPU` 选择空闲卡，再指定 `farm`、`takeover` 或 `rerender` 子命令。运行写入指定输出目录。接管用 restore，重渲用录好的 suffix。用 `runtime/run-r1124.sh cells FARM_ROOT OUTPUT_DIR` 可按旧交付参考表生成带新机绝对路径的七列队列。接管记录的步号和真判定是后续复核的依据。

## 核验证据

- 旧 arm4 交付 7,313 个源文件已做 SHA-256 对照，620 份 `meta.json` 校验通过。`verdict_final` 为 498 pass、72 fail、32 ambiguous、18 inconclusive。498 个 pass 中有 496 个同时通过画面门，含 482 个 `pass` 和 14 个 `pass_relaxed`。迁移期间发现 28 个视频、9 份日志和 2 份 DAgger 报告的哈希与首轮观测有变化。分别从两个旧节点重算，并将一致版本纳入最终校验。清单与观测记录保存在本目录。
- v4 查看器总计引用 5,442 个不同的视频，路径全部有效，其中 1,851 个原片与本机源文件逐一匹配 SHA-256。11 月 18 日发布的两轮搭塔数据共 330 条、165 个不同布局，均有三机位视频、轨迹及物体状态。
- RoboDojo 资源 15,356 个文件和 x1pro 资产 16 个文件全部通过源哈希。RoboDojo 按内容复用新机已有的 15,229 个文件，另外从旧机补 127 个。
- 两个真实权重服务均跑过 WebSocket 推理。π0.5 输出 `[50,14]` joint，WallX 输出 `[32,16]` EE，所有数值有限。显存采样最大值分别为 19,822 MiB、15,064 MiB。检查目录分别是 `runtime/policy/logs/model-pi05.12Y4mf/` 和 `runtime/policy/logs/model-wallx.EHofYd/`。
- Slurm 作业 `14029` 在 node2 验证 X5 USD、CUDA、GPU PhysX 和 cuRobo。该最小测试在场景断言通过后使用 12 秒清理时限处理 Kit 慢退出。Slurm `14036` 在 node3 完成生产入口的一格布料恢复，退出 `0:0`，生成 `capture_status=ok` 的快照。dev 同一格也产出 17 帧、形状 `[17,9487,3]` 的有限布料速度。完整 RTX 冷启动曾用约 294 秒，短作业时限需覆盖这一启动时间。
- 倒液样本从第 47 步的快照恢复，使用已记录的 144 步专家 suffix。全程 FXAA，三个机位各产出 144 帧且通过 H.264 解码检查，执行前缀动作计数为 0，本次真奖励观测为 pass。
- Slurm `14050` 在 node3 联调真实 π0.5 和搭塔仿真，完成 715 步，三机位各 730 帧且通过完整解码。作业 `COMPLETED 0:0`，rollout 实测 231.7 秒。布料恢复、倒液重渲和搭塔产出均保存在数据根下的 `runs/migration-checks/`。
- r1124 共 2,539 个文件匹配源 SHA-256。272 条 farm 中 79 pass、193 fail。62 个接管格中共有 85 份快照，76 份的原始采集状态为 `ok`，9 份为 `capture_invalid`。通过新入口生成四组队列，193 行路径全部指向迁入的轨迹和物体状态。
- 两轮旧 farm 原档 14,307 个文件，交付 farm 13,303 个文件，历史工具与训练档 66,969 个文件均通过 SHA-256。DAgger 的 4,263 条配对记录和 1,717 个源轨迹逐一验证。`v2/dagger_v1/dataset_v1/index.new-cluster.jsonl` 使用新绝对路径，同目录的历史索引保留供追溯。

用 `python3 runtime/verify-migration.py delivery farm r1124 checkpoints assets pipeline` 可按保存的源清单复核。结果记录在本目录的 `verification-core-20261125.log` 与 `verification-pipeline-20261125.log`。两台旧机与新机的原有 SSH 登录已复验，迁移临时授权已撤回。

旧交付和 r1124 采用各自真奖励台账，软体单次观测只记为一次采样。VPP2 和 FLORA 的独立权重与环境在 A100 原卷上。旧两节点的策略源码、结果与打分记录已随项目复制。
