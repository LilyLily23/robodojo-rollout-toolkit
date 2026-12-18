# 搭塔检查器算力与数据

2026-11-25 在本机和两处服务器实查。搭塔数据按 `delivery_20261118` 交付版本统计。

## 已有搭塔 rollout

| 交付轮次 | 记录 | 布局 | 具备三机位、轨迹和物体状态 |
| --- | ---: | ---: | ---: |
| `farm_clean_r1` | 165 | 165 | 165 |
| `farm_clean_r2` | 165 | 165 | 165 |
| 合计 | **330** | **165 个唯一布局** | **330** |

每轮的 selector 0、1、2 各有 55 个布局，两轮布局一一对应。每条目录含 `episode.json`、`traj.npz`、`objstate.npz` 和三路 `rollout_cam_*.mp4`。本机交付的这两轮搭塔目录合计约 3.35 GB。旧 `episode.json.success` 与文件名后缀留作原始记录，检查器的风险段和不可逆段标签由逐条看视频产生。划分训练和评测时，同一 `(selector, layout)` 在各轮的样本应放在同一侧。

现有两轮足够先试标和检查指标。若阶段二要求 8 个完整轮次，按现有布局表还差 6 轮，即 990 条，届时共 1,320 条。补轮增加的是同布局复跑次数。

## 本机

- 主机 `star-MS`，1 张 RTX 4090（49,140 MiB），28 个逻辑 CPU、约 94 GiB 内存。项目盘 `/media/star/Work` 实查可用约 981 GiB。
- 工作区 `/media/star/Work/Sim`。两轮完整材料分别在 `delivery_20261118/data/farm_clean_r1/build_tower/` 和 `delivery_20261118/data/farm_clean_r2/build_tower/`。`flora_videos/` 有对应查看器使用的头视角原片。
- 仿真和本地视频处理环境为 `/home/star/miniconda3/envs/RoboDojo/bin/python`（Python 3.11.17）。已确认 NumPy、OpenCV、Torch、Isaac Sim、scikit-learn 可定位，环境内有 FFmpeg 和 ffprobe。

## A100 服务器

- 登录 `ssh -p 41275 root@113.56.214.18`。单机 8 张 A100-SXM4-80GB、112 个逻辑 CPU、约 920 GiB 内存。独立 `/mnt/public` 卷采样剩余约 5 TB，容器根盘约 19 GB。GPU 有其他负载，运行时查询 `nvidia-smi`。
- 两轮完整材料位于 `/mnt/public/hhx/Sim/delivery_20261118/data/{farm_clean_r1,farm_clean_r2}/build_tower/`。330 个 `traj.npz` 的 SHA-256 与旧节点对应原件一致。
- FLORA 源码 `/root/flora_work/Flora`，权重缓存 `/mnt/public/_flora_scratch/flora_cache`。`/mnt/public/conda_envs/flora_reward_dev/bin/python` 和 `flora_reward_packed/bin/python` 能定位 vLLM、Torch 和经源码目录加载的 `rewarder`。历史完整 FLORA 运行约占 52 GiB 显存，因此优先复用 A100。

## 新 40 卡 4090 集群

- 登录 `ssh -p 65301 hehexie@112.49.20.163`。`dev` 有 8 张 48 GB 4090，计算节点 `node1`–`node4` 各 8 张，共 32 张由 Slurm 调度。每节点 224 个逻辑 CPU，约 500 GiB 内存。本次采样 `node1` 为 `drain`，任务可用量以当时的 `sinfo` 为准。
- 代码和环境 `/shared/home/hehexie/Projects/Sim`，数据 `/shared/public/hehexie/Sim`。两轮搭塔均已到达正式目录 `delivery_20261118/data/{farm_clean_r1,farm_clean_r2}/build_tower/`，合计 1,980 个文件已按本机交付清单核对 SHA-256。
- π0.5 策略入口 `runtime/policy/policy.sh`，仿真与 farm 入口 `runtime/run-r1124.sh`。π0.5 的 WebSocket 推理返回 `[50,14]` joint 动作。Slurm `14050` 已用真实 π0.5 在 `build_tower` 的 selector 0、layout 0 完成单格验收。作业 6 分 04 秒，其中 rollout 231.7 秒，三机位各 730 帧且全部完成 H.264 解码。日志在数据根下的 `runs/migration-checks/slurm-build-tower.VDnqSnti/`。交互机用于短测，批量 rollout 走 Slurm。集群规则见工作区的 `handover/CLUSTER_README.md`。
