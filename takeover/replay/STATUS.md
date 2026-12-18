# 1126 修复重跑

## 异常范围

旧 1118 的 `all_rigid` 可见性往返重新显示了已退出场景的 USD 刚体。三个报告样本及两个同配方搭塔都出现了多出的可见物体。288 条刚体录像的日志确认调用了该路径。另有一条折衣沿用配方标签，实际只调用流式预热。CPU OpenUSD 实验复现了原函数显形的行为，并验证了只在临时层中写入可见性、随后移除该层的补丁。修复重跑直接避开可见性切换。 [刚体审计](rigid-audit/RIGID_AUDIT.md) · [补丁](rigid-audit/objstate_visibility.patch) · [六例回归](rigid-audit/visibility_regression.json)

422 条候选在同一静止背景区域复现雪花，覆盖旧 1118 重渲、r1124、新 WallX 和 VPP2。与 289 条旧配方标签没有交集。倒液、折衣、搭塔的同状态原始画面试验显示，FXAA 的墙脚高频相邻差 RMS 约 13.5，恢复后再启用 DLAA 并预热降到 0.17–0.18。只关反射也降低噪点，但移除了真实高光并改变亮度。生产重跑保留反射，从场景创建到恢复/补放使用 FXAA，在切换点首次启用 DLAA，64 次只渲染预热后开始编码。搭塔旧板影区域在冻结试验中亮像素比为 0。 [雪花审计](soft-audit/REPORT.md) · [422 条源 ID](soft-audit/known_grain_422.tsv) · [同状态设置](local-pour-probe/results/pour_liquid_into_cup/selector1/layout14/t0.055/frozen/probe.json)

## 重跑和准入口径

- 候选冻结于北京时间 2026-11-26 16:19:59。720 个唯一 `traj.npz` SHA-256。六任务全部重新处理，主路线重放原专家动作。独立记录本次实现的双臂关节、末端、刚体轨迹、接管状态及相同进程的真实任务奖励。
- 三路逐帧解码，帧数等于专家动作数，首帧为第一条专家动作执行后。头机位测整段静态背景 ROI，记录遮挡导致的不可评分窗口。重点复现格额外看三路首段、中段、末帧，叠碗独立复查三碗 XY/Z 间距及姿态。
- 7 条旧标签 S0 按可用的第 1 步状态恢复，索引保留请求标签与实际步。一个旧 r1124 折衣的 758 步后缀超出 500 步任务预算，复跑最多使用其原动作的前 500 步，按本次奖励及画面准入。
- Slurm 隔离目录 `/shared/public/hehexie/Sim/runs/repair-1126`，队列 `31558`，100 个平衡 shard，最多 12 张 GPU。`31540` 是叠杠和丢瓶优先验证，`31441` 是早期验证。`watch_replay.py` 写 `checks/replay-progress.json`，缺失收据的 shard 依实际状态重试。`gather_replays.py` 拉已闭合结果到 `collected` 并逐条写 `qa.jsonl`。
- 大批次跑完并核对所有源的终态后，`rebuild/rebuild_delivery.py` 从已封存的 720 源构建独立 `.delivery-20261126-repaired`，`sync_reviewed_release.sh` 验证全队列与两端封存清单，再发布原计划的 `delivery_20261126`。旧 1118 目录仍为当前使用目录。现有 `publish.hold.json` 永远封住旧候选束。

## 其他数据来源

A100 CAP 为独立的 x1pro_sim 全段组合，头机位 320×240。六任务各抽首、中、末三个 episode，在接管边界后或中段看 16 连续帧。18 个窗口的高频相邻差 RMS 为 0–2.96，抽样未发现 VLA 中那种大面积墙脚雪花。进一步扫描搭塔全部 175 条的 219 个恢复边界，复核发现至少 27 条有接管后半透明板影，26 条出现在 S307，1 条出现在 S815。复查了边界前、后第 2 帧及后第 37 帧。CAP 原始分段素材路径只见于元数据，因此板影成因仍待原录日志确证。真人接管来自两套实体机器人记录。CAP 601 条，真人源 230 条，其中 229 条标记人工介入。 [CAP 抽帧](checks/cap-sampled-heads.jpg) · [雪花抽样统计](checks/cap-background-audit.json) · [板影清单](checks/cap-tower-board-traces.json) · [三例边界对照](checks/cap-tower-boundary.jpg) · [服务器盘点](../mirror-audit/a100-episodes.json)

## 已完成的重点复核

| 案例 | 已完成证据 |
| --- | --- |
| 搭塔 clean1/s0/l0/t0.292381 | 实际重跑真奖励 1，三路 383 帧，头机墙脚 P90 0.345，历史板影区域前 60 帧亮像素比为 0。 [三路抽帧](checks/reviewed-build_tower.jpg) |
| 折衣 clean1/s1/l2/t0.37 | 同次真奖励 1，三路 101 帧，头机墙脚 P90 0.248。 [三路抽帧](checks/reviewed-fold_clothes.jpg) |
| 倒液 clean1/s1/l14/t0.055 | 同次真奖励 1，三路 174 帧，头机墙脚 P90 0.348。 [三路抽帧](checks/reviewed-pour_liquid_into_cup.jpg) |
| 叠杠 clean1/s2/l13/t0.036667 | 同次真奖励 1，三路 305 帧，头机墙脚 P90 0.287。首、中、末帧复查未见旧片的额外麻将。 [三路抽帧](checks/reviewed-make_kong.jpg) |
| 丢瓶 clean1/s1/l24/t0.048571 | 本机原锚点重跑，真奖励 1，三路 369 帧，头机墙脚 P90 0.447，末帧四个任务瓶都已入桶。 [三路抽帧](checks/reviewed-put_bottles_into_dustbin.jpg) |
| 叠碗 clean1/s1/l10/t0.09 | 原锚点 56 的重跑奖励 0。较早锚点 32 仍在 S72 接管，动作相同。真奖励 1，三路 302 帧，相邻 XY 间距 2.27 和 1.93 mm，Z 间距 29.13 和 28.67 mm。 [三路抽帧](checks/reviewed-stack_bowls.jpg) |
