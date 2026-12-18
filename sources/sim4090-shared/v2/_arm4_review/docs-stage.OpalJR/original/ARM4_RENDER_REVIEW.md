# ARM4 接管视频复核

2026-11-21

## 搭塔残影

在 `wallx/clean1/build_tower/selector0/layout0/t0.292381` 复现了已放上去的长板仍出现在旧位置的现象。固定物理状态，切换抗锯齿后，原位置处的板影消失。只渲染少量帧的方案曾通过冻结画面检查，但成片首帧仍有残影，因此以最终解码的 MP4 验收。

短暂切换后恢复 DLAA 的方案在 layout0 通过整片复核，在 layout13 的成片首帧仍留下约 44% 亮像素。该方案已从生产入口撤回。离线重渲从创建场景起全程使用 FXAA，预卷动作完成后丢弃此前的录像并采集 24 帧预热画面，再开始写专家片段。预热只调用相机采集接口。关于连续画面之间的残影，参见 [NVIDIA Replicator 的 FXAA 说明](https://forums.developer.nvidia.com/t/replicator-images-contain-artifacts-from-other-frames/220837/5)。

搭塔 layout0 和 layout13 的三路候选视频各 383 帧、640×480、25 FPS。layout0 对齐后的旧片在板影区域仍有约 56% 亮像素，短切换方案成片首帧仍有 41.0%。全程 FXAA 后，两格的最终 MP4 在前 60 帧中测得该区域亮像素比例均为 0%。区域为头部相机 `x240:420, y264:300`，像素 RGB 均值阈值为 150。这项测量只描述该板影。两格交付中的既有修复版也经过该区域复核。

## 交付更新

| 格子 | 成功尝试 | 每路帧数 |
| --- | ---: | ---: |
| `wallx/clean1/fold_clothes/selector2/layout41/t0.77` | 1 | 205 |
| `wallx/clean1/pour_liquid_into_cup/selector0/layout0/t0.1175` | 1 | 150 |
| `wallx/clean1/pour_liquid_into_cup/selector0/layout19/t0.4325` | 2 | 47 |
| `wallx/clean1/pour_liquid_into_cup/selector0/layout47/t0.1175` | 1 | 123 |
| `wallx/clean2/pour_liquid_into_cup/selector2/layout17/t0.055` | 1 | 144 |
| `wallx/clean1/put_bottles_into_dustbin/selector0/layout44/t0` | 1 | 361 |

这 6 格使用录制的成功尝试动作重新出片，复核了头部和双腕的首帧、早期帧、片中和末帧，三路帧数逐个解码确认。它们来自前一轮切换抗锯齿的候选，属于逐片验收的结果。每帧对应一次已执行的专家动作，首帧为第一条专家动作执行后。旧视频在每格的 `_old/` 中。动作归档、原 episode、漂移记录及尝试结果以文件摘要核对。

另有 3 格 VPP2 的视频写成 `attempt1`，但重渲记录中的 NPZ 分别属于 `attempt3`、`attempt3` 和 `attempt2`。已核对三路帧数并更正文件名。当前 620 格各有 3 路视频，本机接管查看器指向这 1860 个交付文件。

后续粒子复核又验收并替换了倒液 `clean2/selector1/layout18/t0.555` 和 `clean2/selector1/layout7/t0.555`，三路分别各 227 帧和 143 帧。本机、node1 和 node2 的共享交付记录一致。目前有 400 个 `pass`、17 个 `pass_relaxed` 和 203 个 `not_rerendered`。其中 139 格倒液和 64 格叠衣仍使用原片。

## 交接记录中的偏差

- 本机和 node1 的交接文件摘要一致。node2 指定的 `/tmp/ARM4_HANDOVER.md` 已不存在。node2 可以读共享交接文件及原始日志。
- 旧日志记录了 14 次完整的倒液重放，随后出现 GPU 内存分配失败，再报告 PhysX 场景损坏。叠衣 layout41 用正确 selector 和独立进程恢复了所需衣物，原失败涉及场景实例匹配。
- 液体和布料的实际形态仍需看成片。倒液 `clean2/selector1/layout18` 的首个候选出现了额外的积液，机械臂关节误差仍只有约 0.00023 rad。
- 历史元数据把预卷统一记为 17 帧，原记录中的预卷步数随样本变化。搭塔 layout0 的原视频 401 帧包含 17 步预卷及额外的一帧观测，383 帧覆盖完整专家动作。FLORA 的 `switch_frame` 是标签，录制执行的 `switch_step` 和旧视频帧下标各有自己的定义。
- 生产 `get_obs_batch` 先调用 `obs_manager.render_for_capture` 并取出相机数据，然后把同一份 RGB 送给编码器。静态截图、编码首帧和多帧成片均需实际核对。旧的固定头部区域尤其不能单独验证布料和液体。

## 粒子恢复一步实验

倒液样本 `clean2/selector1/layout18` 有 6072 个流体粒子。实测了原成功尝试的恢复点 `k=231` 和原 rollout 中液体运动更大的 `k=300`。恢复后立即从 PointInstancer 回读位置，再执行录制的下一条控制动作。分别在第一个 4 ms 物理子步后与第十个子步后取样。归档的 `k+1` 对应第十个子步结束，首个子步只能通过受控位移和速度注入核验。该场景没有输出 `physxParticle:simulationPoints`，SDK 的流体系统视图也没有逐粒子状态方法。这组试验用子步后的仿真回写和已知注入效果判断求解器是否采用输入。 [PhysX Particle Set API](https://docs.omniverse.nvidia.com/kit/docs/omni_usd_schema_physics/latest/physxschema/class_physx_schema_physx_particle_set_a_p_i.html)

| 位置误差 RMS | 恢复点 231 | 运动点 300 |
| --- | ---: | ---: |
| 恢复后与归档当前行 | 0 mm | 0 mm |
| 仅写位置，首个物理子步相对恢复时的位移 | 0.089 mm | 0.154 mm |
| 仅写位置，一条控制动作后与归档下一行 | 0.343 mm | 8.342 mm |
| 写入相邻帧估计速度，一条控制动作后与归档下一行 | 0.129 mm | 4.329 mm |

把粒子沿 X 整体平移 100 mm 后，首个物理子步保留了平均 99.999 mm 的平移。另一次将速度写成 X 方向 +1 m/s，首个子步平均推进 3.699 mm。原恢复流程两次都完整保留了 reset 后读到的非零速度。项目的 `FluidObject` 只有位置接口，实测可以通过 USD `PointInstancer.velocities` 写入求解器会采用的速度。速度单位见 [OpenUSD PointInstancer API](https://openusd.org/release/api/class_usd_geom_point_instancer.html)。

对当时剩余的 205 格逐一读取了共享卷里的原始归档。205 格的实际恢复点都具有精确采样行，`particle_every` 均为 1，每格只有一个流体或布料对象。141 格倒液中 5 格的标记接管步为 0，实际恢复使用首条归档记录 1。205 格的归档都只保存粒子位置，速度写入用前一条采样的有限差分估计。

两次独立的整段估速重放使 layout18 末帧杯子附近的蓝色像素从仅写位置的 692 降至 208 和 204，原片是 192。后续复跑的估速候选仍出现较大积液，三路录像和成功标记均正常。交付采用通过画面对照的候选。布料 layout21 和 layout41 在试验中都能逐点回读原位置，下一条动作结束时分别偏离归档 0.116 mm 和 0.168 mm。layout21 的整段候选在后期折叠形态上与原片有差异，保留原视频。

## 运行与证据

共享卷上的离线入口为 `/mnt/public/hhx/Sim/v2/_arm4_review/rerender_cells.py`。它从交付清单读取准确的成功尝试和历史 anchor，每格独立启动，通过原动作重放写入指定候选目录。参数 `--gpu` 选择显卡，`--out` 指定独立输出目录，位置参数接受完整的 ARM4 相对路径，`--queue` 读取同格式的列表。流体恢复按对象名称与采样步匹配并检查位置回读。可选参数 `--estimate-fluid-velocity` 启用估算，首个采样没有前一帧时沿用场景中的速度并在报告中标明。

本机搭塔成片对照位于 `/media/star/Work/Sim/_verify_arm4/review/evidence/tower_clip_comparison.png`。粒子原始数组、一步误差、205 格抽样审计和 layout18 整段对照位于 `/media/star/Work/Sim/_verify_arm4/review/particles/`。交付变动前的文件及其校验记录保存在同工作区的复核备份目录，以及 node1 和 node2 共用的复核目录。
