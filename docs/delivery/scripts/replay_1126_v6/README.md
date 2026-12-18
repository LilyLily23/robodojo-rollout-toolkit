# 1126 重放修正版源码

这里保存 1126 生产重放用过的 v6 源码，供核对已交付接管的恢复、三路渲染和同次验收。原始 r1/r2 的离线校验见 [原始两轮说明](../../R1_R2.md)。

- [repair_driver.py](repair_driver.py) 在 USD 位姿镜像和渲染预热之后调用 [rigid_restore.py](rigid_restore.py)，将录制的线速度与角速度重新写入 PhysX，并检查回读和仿真时钟。单独使用同目录的 [objstate.py](objstate.py) 不会执行这一步。
- [repair_replay.py](repair_replay.py)、[recorded_suffix.py](recorded_suffix.py) 和 [repair_capture.py](repair_capture.py) 处理已录制专家动作和三路回放。生产凭据保存在 [强 VLA 接管索引](../../arm4/vla/INDEX.jsonl) 所指向的回放目录。
- [replay_worker.sbatch](replay_worker.sbatch) 保留原生产启动配置以便核对。运行依赖原 RoboDojo 工作树、Isaac Sim 5.1 环境、修复任务清单和历史渲染材质。脚本内的 Slurm 分片单位和工作路径属于 1126 当时的集群配置。生产录制走 [repair_replay.py](repair_replay.py) 的入口。驱动保留了一段旧取帧分支，依赖未随附的 `takeover_capture` 模块。

本交付的两轮原始数据按归档字节保存。新的自主采集已暂停。
