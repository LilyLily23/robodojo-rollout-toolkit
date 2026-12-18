# 搭塔监控实验交接

**交接日期 2026-11-25 · 实验记录截至 2026-11-19**

当前研究范围是 RoboDojo `build_tower` 和 π0.5。目标是因果、低时延地发现会破坏已完成结构、需要明显返工的动作，并找出 DAgger 仍来得及接管的时机。Code-as-Monitor 的迭代从录像中的漏报和误报出发，可以更新规则、特征和轻量模型。仿真中的物体真值可以用来定位事件和检验方法上限。

**最重要的实测结果在 selector 0、layout 12。** 按照原命令执行时，第 499 步开始持续结构损失。第 488 或 495 步开始保持关节，底座都保留到第 550 步。第 500 步开始保持时底座已经倒下。WallX 在第 487 步接手后继续推进长板，录像里底座仍然散开。下一轮应单独测量报警、有效制动和接管后动作各自带来的收益。 [网页与配对录像](/media/star/Work/Sim/Probe_WS/tower_monitor/index.html)

## 接手入口

工作目录用 `/media/star/Work/Sim/Probe_WS/tower_monitor`。先打开网页，在 **LIVE06** 看四条新采轨迹，再看页面的 **配对仿真** 和 **WallX 接管**。回放、训练结果和干预记录保存在本机，可以直接从文件打开页面。

| 入口 | 用途 |
| --- | --- |
| [实验网页](/media/star/Work/Sim/Probe_WS/tower_monitor/index.html) | 迭代树、逐条首报、风险曲线、三机位及干预对照录像 |
| [当前实验说明](/media/star/Work/Sim/Probe_WS/tower_monitor/README.md) | 回放口径和常用脚本 |
| [R05 回放结果](/media/star/Work/Sim/Probe_WS/tower_monitor/runs/r05.json) · [LIVE06 新采结果](/media/star/Work/Sim/Probe_WS/tower_monitor/runs/live06.json) | 阈值、模型参数、逐条事件和原始录像路径。LIVE01–05 是部分样本或旧版规则的回评，统计新采样本用 LIVE06 |
| [逐步监控](/media/star/Work/Sim/Probe_WS/tower_monitor/monitor.py) · [回放和训练](/media/star/Work/Sim/Probe_WS/tower_monitor/replay.py) · [在线接口](/media/star/Work/Sim/Probe_WS/tower_monitor/step_hook.py) | 结构标签、分数、布局分组、校准及仿真中的 shadow/hold |
| [交付清单](/media/star/Work/Sim/delivery_20261118/README.md) · [论文目录](/media/star/Work/Sim/Probe_WS/papers) · [探针脚手架](/media/star/Work/Sim/Probe_WS/harness/README.md) | 两轮原始数据、论文和 probe 接入点 |

## 数据与评测口径

- **历史数据**限于 `delivery_20261118/data/farm_clean_r1` 和 `farm_clean_r2` 的原 π0.5 轨迹，也就是 arm1 和 arm2。`build_tower/selector*/layout*` 共 165 个布局、两轮 330 条。每条有 `episode.json`、`objstate.npz`、`traj.npz` 和头部及两腕录像。同一布局的两轮绑定分组。开发、校准、留出分别是 198、66、66 条。 [数据结构](/media/star/Work/Sim/delivery_20261118/README.md) · [物体状态格式](/media/star/Work/Sim/delivery_20261118/OBJSTATE.md)
- **结构损失代理标签**先用 16 步的几何和运动条件确认已搭稳的成员，再找首次持续 12 步的明显损伤。条件为相对稳定位置下降至少 20 mm，或横移至少 42 mm 且明显倾斜。标签回标到这段变化的起点，`confirmed` 是确认步。真正的高代价错误要看原支撑关系能否保住、是否需要重搭、恢复者和可用时间。当前实现只找首个事件。 [标签实现](/media/star/Work/Sim/Probe_WS/tower_monitor/monitor.py)
- **离线按首次报警计分。** 提前 5–25 步算命中观察窗口，按 25 Hz 名义时间约为 0.20–1.00 秒。另报过早、余量不足、过晚、漏报，以及无结构损失标签的报警。各方法在无标签的校准轨迹上，用逐条最高分设定最多 10% 报警的阈值。固定步数对照每条都在指定步报警，用来检查阶段捷径。留出组含 22 条标注损失、22 条成功且无标签、22 条失败且无标签。 [指标实现](/media/star/Work/Sim/Probe_WS/tower_monitor/replay.py)
- **录像关联有版本差异。** 329 条可按 ID 对上 FLORA 索引，其中 70 条成败字段相反，另有 21 条头部帧数不同。页面仅对三路 MP4 都字节一致的 116 条显示 FLORA 标记。交付的 `E_frame` 取 `E_flora` 与 `E_drop` 的较早者，含事后打分和模拟器掉分信号，用于定位复核片段。历史录像的动作步跳转近似按 25 fps。新采录像用 `record/chunks.npz` 的 `query_step` 修正额外的查询帧，并校验总帧数。 [E 点定义](/media/star/Work/Sim/delivery_20261118/E_RULES.md) · [新录像对齐](/media/star/Work/Sim/Probe_WS/tower_monitor/import_rollouts.py)

## 已有结果

### 历史回放

| 首次加入 | 方法 | 窗口命中 / 22 | 无标签报警 / 44 | 成功轨迹报警 / 22 |
| --- | --- | ---: | ---: | ---: |
| R01 | 已搭结构移动 `motion` | 12 | 7 | 2 |
| R01 | 向下运动与末端接近 `downward` | 2 | 6 | 3 |
| R01 | 机器人轨迹线性模型 `robot` | 10 | 2 | 0 |
| R01 | 轨迹与物体状态融合 `fusion` | 12 | 5 | 1 |
| R02 | 搬运块速度外推 `sweep` | 0 | 1 | 1 |
| R02 | 固定第 486 步 `clock` | 11 | 44 | 22 |
| R03 | 长板倾斜加近腕门槛 `tilted_board` | 0 | 0 | 0 |
| R04 | 倾斜长板向底座推进 `board_approach` | 13 | 4 | 0 |
| R05 | 搬板和放小块分开监控 `staged` | 13 | 4 | 0 |

R02–R05 复用同一留出组，结果用于诊断。线性模型的 10 次命中全部集中在第 481–520 步。`board_approach` 在这个阶段命中 11/12，其他阶段命中 2/10。R03 的 13 cm 近腕门槛压掉了目标信号，长板案例中腕到板心距离约 24 cm。R04 改读长板自身运动。R05 加入放小块分支，统一校准后的留出结果与 R04 相同，也仍漏掉新采的 layout 21。 [完整逐条结果](/media/star/Work/Sim/Probe_WS/tower_monitor/runs/r05.json)

### 新采 π0.5

四条都在历史已有布局上重采，都是 selector 0，任务成功 0/4，结构损失标签 3/4。下表的步数是控制步。标为在线的结果在仿真循环里实际计算，并与事后回放对上。

| Layout | 首次结构损失 | 报警与录像判读 |
| --- | ---: | --- |
| 12 | 499 | 搬长板时推散底座。长板规则回评第 487 步，移动规则第 494 步。两者也在保持关节分支中实测触发。 |
| 21 | 594 | 小块落下后，上层长板滑落。长板规则在线漏报，速度外推回评第 586 步。 |
| 23 | 613 | 上层长板在放块阶段掉落，移动规则在线第 611 步报警。相同布局的历史两轮也在放块阶段报警，但长板留在支撑上且任务完成。 |
| 52 | 无 | 移动规则在线无报警。末段录像仍有塔形，任务判定超时。 |

在线三条的监控计算 p95 约 0.40–0.41 ms，计时范围是物体真值已可用之后的打分，端到端还要计入感知、命令取消及机器人减速。新采批次没有原策略成功样本。历史留出组的成功轨迹报警是干预候选回看指标，在线错停率仍待配对实测。 [LIVE06 原始记录](/media/star/Work/Sim/Probe_WS/tower_monitor/runs/live06.json)

### 实际干预

Layout 12 的三次保持关节实验都重放同一 π0.5 动作前缀。与继续原命令的分支相比，干预前最大物体位置差均为 0 mm。下表的保持命令是在该步实际替换掉原动作，夹爪沿用触发时命令。观察统一截至第 550 步。原始 JSON 的短截断分支 `episode_end=false`，其中 `success` 是环境运行标志，统计整任务成功时以完整终局为准。

| 记录 | 首报 | 第一条保持命令 | 观察结局 |
| --- | ---: | ---: | --- |
| [pair002](/media/star/Work/Sim/Probe_WS/tower_monitor/runs/pair002-pair.json) · 结构移动 | 494 | 495 | 底座保留至 550 |
| [pair003](/media/star/Work/Sim/Probe_WS/tower_monitor/runs/pair003-pair.json) · 倾斜长板 | 487 | 488 | 底座保留至 550 |
| [pair004](/media/star/Work/Sim/Probe_WS/tower_monitor/runs/pair004-pair.json) · 倾斜长板延迟 12 步 | 487 | 500 | 第 499 步发生结构损失 |

同一前缀在第 487 步和第 505 步各接给 WallX 一次，每次最多 1050 步专家动作。两次都耗尽预算，得分均为 0。第 487 步的专家继续推进长板后把底座推散，第 505 步接手时底座已经散开。交接处最大关节差分别为 0 和约 0.000065 rad。这两段录像适合与保持关节分支对照。 [WallX 记录](/media/star/Work/Sim/Probe_WS/tower_monitor/runs/wallx-expert.json) · [接管录像](/media/star/Work/Sim/Probe_WS/tower_monitor/index.html#expert)

## 复跑与发布

### CPU 回放

使用带 NumPy、SciPy 的 Python。历史 MP4 校验用 Python 3.11 以上的 `hashlib.file_digest`。PyAV 用于导入新录像和读帧。以下命令重跑现有方法到临时目录，适合先确认环境和数据。正式实验用新的 `--run` 名和 `--parent-run`，省去 `--output` 让结果进入 `runs/`，再执行 `python3 build_page.py` 更新网页。

```bash
cd /media/star/Work/Sim/Probe_WS/tower_monitor
check_dir=$(mktemp -d /tmp/tower-handover.XXXXXX)
OPENBLAS_NUM_THREADS=2 python3 replay.py \
  --run verify --parent-run r05 --staged --output "$check_dir"
```

### π0.5 仿真与短配对

本机使用 RoboDojo 环境的 Python 和 `ffmpeg`。上一批本机跑 Isaac Sim，node2 跑独占 π0.5 服务，经 SSH 转发到本机 `6842`。node2 的 `/mnt/public/hhx/Sim/pi05_start.sh` 记载了服务环境和 checkpoint `RoboDojo-sim-arx_x5-joint-0/59999`。按当下空闲显存选择节点，并串行启动本机仿真实例。历史并启两套 Isaac 时出现过显存耗尽和 PhysX 场景损坏，相关尝试日志保存在 `live/canary/` 和 `live/pair001/`，成品用 LIVE06 指向的目录。 [本机 π0.5 启动器](/media/star/Work/Sim/local_rollout/pi05_local_start.sh) · [机器与资产清单](</home/star/.codex/attachments/104d2181-6bdb-49ef-a944-fc51b1dcaec3/已粘贴的文本.txt>)

已有 π0.5 服务后，按需替换 `policy_port`、选择器、布局和输出目录。`RD_FARM_RECORD=1` 保存查询观测与动作段，`RD_USE_INFER=1` 走每段一次的推理接口，`--objstate` 保存逐步物体真值。`RD_TOWER_METHOD` 支持 `motion` 和 `board_approach`，默认 `shadow` 下只记录报警。

```bash
cd /media/star/Work/Sim/Probe_WS/tower_monitor
sim_root=/media/star/Work/Sim
robo_env=/home/star/miniconda3/envs/RoboDojo
policy_port=6842
PATH="$robo_env/bin:$PATH" OMNI_KIT_ACCEPT_EULA=YES \
RD_ROOT="$sim_root/projects/RoboDojo" RD_USE_INFER=1 RD_FARM_RECORD=1 \
RD_OBS_SHRINK=1 RD_TOWER_MODE=shadow RD_TOWER_METHOD=board_approach \
"$robo_env/bin/python" -u "$sim_root/local_rollout/farm_rollout_objstate.py" \
  --task build_tower --selector 0 --layouts 12 --server "$policy_port" \
  --out "$PWD/live/new_shadow/data" --headless --enable_cameras --objstate \
  --step-hook "$PWD/step_hook.py"
python3 import_rollouts.py live/new_shadow/data --parent r05 --run live07
python3 build_page.py
```

短配对直接重放已有动作，不依赖策略服务。第 4 个参数是报警后额外执行的原动作步数，第 5 个可选参数是之前生成的对应 `shadow` 目录。通过浏览器复核两个分支的接触前后，并检查导出的 `prefix_max_mm`。

```bash
cd /media/star/Work/Sim/Probe_WS/tower_monitor
RD_TOWER_METHOD=board_approach bash run_hold_pair.sh \
  live/canary/data_verified/build_tower/selector0/layout12 live/pair005 550 0
python3 import_pair.py live/pair005
python3 build_page.py
```

WallX 长分支用 `_restore_scratch/bin/takeover_restore.py` 的 `--task build_tower --mode replay --max-attempts 1 --L 1050`，再指定 `--server`、`--cells-file`、`--out` 和 `--headless --enable_cameras`。已跑的两行输入在 `live/expert/cells.tsv`，每行依次是 selector、layout、`switch_step/1050`、源 `traj.npz`。本机把 `/media/star/Work/Sim/local_rollout` 加进 `PYTHONPATH`，供驱动加载 `obs_shrink`。上一批 node2 加载 WallX 时遇到显存不足，完成的两次由 A100 推理、本机仿真。A100 的启动器在 `/mnt/public/hhx/timing_value_rd/wallx_run/XPolicyLab/policy/WallX/setup_eval_policy_server.sh`，权重在 `/mnt/public/hhx/timing_value_rd/ckpts/wall-oss-1.0-lite-robodojo/checkpoint`，上一批转发到本机 `6843`。完成后用 `python3 import_expert.py <接管输出根目录>` 导入并重建页面。 [接管驱动](/media/star/Work/Sim/_restore_scratch/bin/takeover_restore.py) · [输入清单](/media/star/Work/Sim/Probe_WS/tower_monitor/live/expert/cells.tsv) · [完成日志](/media/star/Work/Sim/Probe_WS/tower_monitor/live/expert/rollout-a100.log)

## 下一轮优先顺序

1. **先跑同状态的干预比较。** 用 layout 12 的同一动作前缀，比较继续原命令、直接交给 WallX、先保持再给有显式避让或重新放板动作的恢复者。保持与交接的时刻应以实际生效步记录。开跑前验证无干预分支能复现轨迹，并给恢复者相同动作或时间预算。主要看保住原支撑结构、完成任务和需要返工的动作量。
2. **把放小块后长板滑落做成独立回归案例。** 对照新采 layout 21／23 与历史 `c1-s0-l23`／`c2-s0-l23` 的正常放块。分别复核接触前、实际板运动、退爪后是否恢复。用新布局或新的采样批次冻结验收，报告分机制的漏报、首报到实际制动的余量，以及成功前缀上的错停。留出组继续作为旧结果的回归参考。
3. **补同轨迹内部 probe。** 当前 `robot` 是关节、夹爪、末端和历史指令的线性基线。旧清单中的 46 条 build tower 白盒轨迹与交付两轮按 `traj.npz` 逐数组对不上。可从已有 hook 起步，在同一次推理记录 `query_step`、hidden、动作段和 episode 身份，随同 `objstate` 和三路录像保存。用同一结构标签和干预预算横评 hidden-only、现有外部信号及两者融合。以查询时刻对齐，并保留真实还能停止的前置窗口。 [白盒采集入口](/media/star/Work/Sim/timing_value_rd/triggers/whitebox_hook/whitebox_hooks.py) · [旧白盒清单](/media/star/Work/Sim/timing_value_rd/triggers/eval_whitebox240.jsonl)

发布新分支时保存来源、训练和校准组、失败录像、未命中案例及其父分支。`runs/*.json` 是结果档案，`data.js` 由 `build_page.py` 生成。携带网页交接时同时保留引用的原始 MP4 和目录层级。
