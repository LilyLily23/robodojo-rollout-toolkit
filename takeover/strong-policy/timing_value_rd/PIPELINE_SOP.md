# TimingValue-RD 数据生产线 SOP（v1.0，2026-10-29）

> 目的：把"弱策略自然失败 → 强专家接管 → best-of-3 rollout → 数据落盘/审计 → 移交"的整条产线固定下来，
> 可在**任意一台新机器/新任务**上一键复刻。参数、坑、判定标准都来自本轮实测。
> 新任务接入见 §8；故障处置见 §9；恢复推理服务见 §10。

---

## 0. 一句话流程

```
Pi_05 跑弱策略 → 自然失败集（farm 种子）
        │
        ▼
在 T×L_task 处由强专家（VPP2 / R²SI 等）接管，序贯 best-of-3（env cap=2L）
        │
        ├─ attempt{n}_episode.json   每 attempt 结果
        ├─ attempt{n}_suffix.npz     专家段 action/state/ee 轨迹
        ├─ attempt{n}_{cam}_{success|fail}.mp4  3 相机视频
        └─ best_of_3.json            该格完成标记（success/attempts/outcomes）
        │
        ▼
审计（世代/镜像/一致性）→ 交付包（LeRobot v2.1 每 T 臂 + 文档）→ 移交
```

---

## 1. 机器与角色（本轮实际配置）

| 角色 | 机器 | 说明 |
|---|---|---|
| 仿真 env（Isaac） | node1 集群（8×4090 24G）/ node2 集群（8×4090 24G）/ 本地 4090 49G | 每个 rollout worker = 1 个 Isaac 实例（~9.2-9.4G 稳态显存） |
| 强专家推理 | A100 8×80G | VPP2（sb/it 各实例）、Pi_05 弱策略服务、R²SI（WorldScape Policy 2.0） |
| 种子 farm 推理 | node2 本机 Pi_05:6011（task-agnostic） | 195-210 步/分，500-800 步/集 |
| 代码/共享盘 | 集群 `/mnt/public/hhx/Sim`（yrfs）；A100 `/mnt/public/hhx/timing_value_rd`（GPFS）| **两机 /mnt/public 不是同一存储**，数据要显式搬运 |
| SSH | node1 `-p 43905`、node2 `-p 43605`、A100 `-p 41275` | 每 worker 一条独立隧道（单 client 一 TCP 流） |

**A100 端口表（本轮）**

| 端口 | 角色 | GPU | 说明 |
|---|---|---|---|
| 6011 | Pi_05（弱策略，task-agnostic） | gpu2 | farm 种子 + 基线 |
| 6021 | VPP2 stack_blocks | gpu0 | 主网格 sb |
| 6022 / 6024 / 6026 | VPP2 insert_tubes | gpu1 / gpu6 / gpu7 | 主网格 it |
| 6012 / 6013 / 6014 | R²SI（WorldScape Policy 2.0） | gpu3 / gpu4 / gpu5 | 新任务专家，**严格 1 client/server** |

---

## 2. 关键参数（实测标定，照抄即可）

| 参数 | 值 | 依据/备注 |
|---|---|---|
| `RD_OBS_SHRINK` | **2**（640×480→320×240 INTER_AREA） | A/B：VPP2 动作 cos>0.99999、max|Δ| 0.46-0.53%；上行字节 4×↓，4× 是主要提速杠杆之一（3×/224 方图超判据不用） |
| `RD_BATCH` | **4**（一个 Isaac 进程复用 env 跑 4 格） | 每 pass 只 build 1 次 env（省 40-60s/格）；跨格 `replay_dev` 0~2e-10，无污染 |
| `PER_CELL_TIMEOUT` | 单格 5400-7200s；**batch pass = 单格 × 格数** | 一个 pass 里 4 格可能都是 3-attempt 长失败格（60-90min/格），固定 90min 会误杀并误记 STRIKE→POISON |
| `T_ORDER` | `0 0.15 0.3 0.5 0.7 0.9` | 任务名义长度 L 的接管比例 |
| `CELL_ORDER` | **spread** | 按 seed hash 轮转 T 起点，fleet 同时填满 6 个 T 列（曲线形状可出）；按 T 列顺序跑会只完成左翼 |
| `SLOT_LIST` / `SLOT_N` | 每 worker 互斥 slot 子集 / **8** | `crc32(cell_id)%SLOT_N ∈ SLOT_LIST` 决定归属；**sweep 收尾时全 0-7（claim 原子防重）** |
| env cap | **2L**（`env.step_lim = 2*args.L`） | 修正"晚接管预算不足"的旧假象；T 仍按原 L 定义 |
| best-of-3 | 序贯，成功即停（≤3 attempts） | `best_of_3.json` 是**唯一完成标记** |
| `RD_EXPERT_OBS_INTERVAL` | **1**（VPP2 与 R²SI 都是每步一条 obs） | R²SI 官方节奏 = 每 chunk 48 条 obs + 每 48 步一次 get_action；8 条/chunk 会失步 |
| WS keepalive | `ws_ping_timeout_s=300`、`request_timeout_s=180` | 单 SSH 通道被多 MB obs 帧 HoL 阻塞，默认 20s 会误判 |
| claim | `mkdir` 原子 + `info=pid`；死 owner 回收时清 `attempt*` | 防双写；**且开跑前必须复查 `best_of_3.json`（存在则跳过）**，否则迟到重复跑会覆盖已成功格 |

---

## 3. 启动顺序与命令

### 3.1 集群节点（node1/node2）

```bash
# 0) 一次性防护（每个节点）
printf '#!/bin/sh\nexit 0\n' > /usr/local/bin/zenity && chmod +x /usr/local/bin/zenity   # 防 Kit 弹窗假死
bash /mnt/public/hhx/Sim/ops_cluster/purge_kit_state.sh     # 清共享盘 Kit crash-state（见 §9.1）
bash /mnt/public/hhx/Sim/ops_cluster/start_janitor.sh      # kit_janitor：每 60s 裁 crash_* 文件
bash /mnt/public/hhx/Sim/ops/tunnels_cluster.sh             # 每 worker 一条 ssh 隧道（-L 到 A100 端口）

# 1) rollout worker（一个 worker 一个 GPU/隧道/slot 子集）
setsid nohup bash /mnt/public/hhx/Sim/ops_cluster/w_tk_node1.sh \
    <GPU> <task> <tunnel_port> "<SLOT_LIST>" 8 \
    > /opt/rd_home/logs/w_<tag>.log 2>&1 < /dev/null &
# wrapper 内固定：RD_OBS_SHRINK=2 RD_BATCH=4 RD_KIT_ARGS(renderer/physics pinning)
#                 PYTHONUNBUFFERED=1 每 worker 独立 HOME、ulimit -n 1048576、启动前 purge
```

### 3.2 farm（弱策略失败种子）

```bash
# node2 本机 Pi_05 已在 6011（task-agnostic），farm 直连本机即可
setsid nohup /mnt/public/cwy/robodojo-x1pro/env/bin/python /mnt/public/hhx/Sim/farm_rollout.py \
  --task <TASK> --selector 0 --layouts 0-49 --server 6011 \
  --out /mnt/public/hhx/Sim/farm --headless --enable_cameras \
  > /opt/rd_home/logs/w_farm.log 2>&1 < /dev/null &
# 只收 success=False 的集作为种子；resume-aware（已存在的 layout 跳过）；
# 场景 reset 失败的 layout（"All scene Unstable Error!"）直接跳过并记录
```

### 3.3 审计 / 看板 / 交付包

```bash
cd /media/star/Work/Sim/timing_value_rd
bash audit/refresh.sh                    # 集群只读镜像 → 扫描 → 合并 → curve/brief
python s4_data/growth_dashboard.py --refresh   # 数据量看板（每 (task,T) done/success）
bash s4_data/run_s4_pipeline.sh          # 冻结快照 → 每 T 臂 LeRobot v2.1 → validate → 推 A100
```

---

## 4. 数据落盘结构

```
takeover/<task>/selector<k>/layout<l>/t<T>/
  attempt{n}_episode.json     # success/steps/suffix_steps/switch_step/score_at_T/replay_dev/expert_port/wall_s
  attempt{n}_suffix.npz       # suffix_action_*(N,d) suffix_state_*_arm_joint_state(N,6) suffix_ee_*(N,7) prefix_state_*(M,6)
  attempt{n}_{cam_head,left_wrist,right_wrist}_{success|fail}.mp4   # 640×480@25fps；frames = switch_step+suffix+ceil(suffix/24)
  best_of_3.json              # {success, attempts, attempt_outcomes[]} —— 完成标记
farm/<task>/selector<k>/layout<l>/
  traj.npz episode.json rollout_cam_*.mp4    # 弱策略完整失败 rollout（种子）
```

- **帧↔步公式**（VPP2 replan=24，每个 chunk 边界多渲 1 帧）：`frames = S + N + ceil(N/24)`，
  第 i 个专家步帧号 `f(i)=S+i+max(0,ceil(i/24)-1)`；R²SI 用 chunk=48 时相应替换 24→48。
- **state/action** 均为 14 维 = [左臂6 joint, 左 gripper, 右臂6, 右 gripper]；训练数据存**绝对 next-joint**，
  openpi `use_delta_joint_actions=True` 在管线里自动转 delta（gripper 绝对）。
- 数据世代：**只有 `pipeline=isolated`**（client 隔离/2× obs 之后）可用于主结论；legacy 另列。

---

## 5. 健康检查与监控（每次上线/重启后必跑）

```bash
# A100：7 服务（本轮 4 VPP2 + Pi_05；R²SI 另计）
bash /mnt/public/hhx/timing_value_rd/ops/a100_health.sh -q     # GREEN = 全 426
# R²SI：curl 426 只说明 listener，必须真推理一次
bash /mnt/public/hhx/timing_value_rd/s4_ops/r2si_port_check.sh <隧道端口>
#   DEAD → 重建隧道/起服务；LISTENER-ONLY → 隧道半死，勿接 worker；LINK-OK → 48 步 action + 1.5-1.7s
# 隧道：listener + curl 426；watch 模式只在"无 listener/无 ESTAB"时重建，活跃连接不动手
# 节点：workers/isaac 数、crashfile 增量（应为 0）、load、上行 MB/s、per-worker 步速
# 卡死：unified hang_watchdog（/proc/<pid>/fd/1 步骤停滞 300s 杀进程，single+batch 通用）
```

---

## 6. 吞吐标定（本轮实测，用于估算 ETA）

| 项 | 实测 |
|---|---|
| 单步预算（VPP2，2× obs） | obs 66-159ms + update_obs 147-222ms + get_action 38-71ms + take_action 260-355ms ≈ **0.52-0.76s/步**（1.3-1.9 步/s/worker） |
| 降速主因 | ① VPP2 单 server 挂 4-5 client → 推理排队；② 共享机外部租户抢 GPU（take_action 317→638ms）；③ 节点上行 ~10-14MB/s 饱和 |
| 每格耗时 | t0 成功格 5-10 分钟（本地/集群差异大）；**3-attempt 长失败格 40-70 分钟** |
| 节点产能 | 空载 2 worker 时 4 格/10 分钟；满载 8 worker 时被 server/带宽限制到 ~5-15 格/h |
| 提速杠杆（按收益） | ① obs 2× 压缩（4× 字节↓，已验证）；② env 复用 batch=4（省 1 次 build/格）；③ 每 worker 独立隧道（单流 vs 共享）；④ 更多 worker 直到 server/带宽饱和；⑤ **不要同卡放 2 个 Isaac**（GPU 计算争用，take_action 翻倍） |

---

## 7. 数据卫生（必须遵守）

1. `best_of_3.json` 是唯一完成标记；**claim 前复查其存在**（防迟到重复跑覆盖）。
2. 世代标签：`isolated` vs `legacy`（`audit/audit_report.md §14/§15`）；禁止混算曲线。
3. `replay_dev > 1e-2` 的格标 suspect；跨 run 端口混写（`attempt` 端口不一致）→ broken 重跑。
4. `takeover_quarantine/` 保存历史拼花/损坏格；`.poison`（进程连崩 2 次）需人工复核后删除才会重跑。
5. 只用 `success=True` 的专家段做训练数据；失败 attempt 段保留原始数据供 recovery/负样本研究。
6. 陈旧媒体（被 superseded 的 mp4）单独清单，不删数据文件。

---

## 8. 新任务接入（以 stack_bowls_random + R²SI 为例）

1. **确认任务存在**：`task/RoboDojo/tasks/<task>.py` + `config/<task>.yml` + 资产；Eval_Layout 种子数足够。
2. **farm 弱策略种子**：Pi_05 6011 是 task-agnostic（只需 `farm_rollout.py --task <task>`），每集 500-800 步；
   目标 ~20-50 个有效失败种子（每种子 = 6 个 T 格）。
3. **专家服务**：
   - 若专家动作空间为 joint14 绝对（如 R²SI），与 Pi_05 相同 → env 可直接接受；
   - **WorldScape-R²SI 特殊约束**：严格 **1 client/server**（无 per-client 隔离、第二 client 必报错）；
     一卡 ~60.4G 一实例，不能与 VPP2(51G) 同卡；需要 k 个并行 worker 就起 k 个实例/卡；
   - 协议：每 chunk **48 条 update_obs（每步一条）** + 每 48 步一次 `get_action`（返回 48 步）+ **每 attempt 前全局 `reset`**；
     客户端已在 `reset_client` 失败时 fallback 到 `mc.call(func_name="reset")`；
   - **隧道必须用 `r2si_port_check.sh` 判 LINK-OK 再接入**（curl 426 不够）。
4. **worker**：`--task <task> --L <task 名义长度> --server <隧道端口>`，其余参数同 §2；
   每个 worker 独占一个专家实例（1 client/server 时）。
5. **smoke 顺序**：1 格（layout0/t0，纯专家）→ 确认 episode 写出、replay_dev、score → 再铺开全 T。


### 8.1 跨专家接入的通行判定流程（本轮 R²SI 实践总结，**含负结果**）

新专家接入**必须**按顺序过以下闸门，任一闸门不过就不要投产（否则会白跑大量 rollout）：

| 闸门 | 方法 | 通过标准 |
|---|---|---|
| G1 任务覆盖 | 查 ckpt 官方 per-task 表 / leaderboard | 目标任务的官方 SR 明显 >0 |
| G2 服务可用 | 起实例 + `curl` 426 + **真推理 48 步**（`r2si_port_check.sh` 类脚本） | LINK-OK、延迟稳定 |
| G3 动作/状态契约 | `transform_bundle` 核对维度/顺序/归一化；suffix 动作统计 z-score | 动作在训练分布内、gripper 合法、无饱和 |
| G4 视觉契约 | obs dump（`RD_DUMP_OBS`）检查 3 相机 raws/尺寸/内容/指令 | 与训练/官方 eval 输入一致 |
| G5 **正对照（最重要）** | 选一个该专家**官方 SR 最高**的任务，跑 1 集 t=0 纯专家 | **success 或明显 score**；若为 0 → 直接停，不要再在目标任务上尝试 |
| G6 官方客户端对照 | 用 `src/eval_client/main.py`（官方 eval 路径）同 server 跑 1 集 | 用于区分"我们的客户端" vs "适配器本身" |
| G7 单格 multi-attempt | best-of-3 + 6 T 各 1 格 | 达到该专家官方 SR 量级后才全铺 |

**R²SI 本轮结论**：G1-G4 全过、**G5 失败**（stack_blocks 官方 SR 84% → 实测 0）→ 判定适配链/权重在本环境不可用，止损（详见 `R2SI_EVAL_REPORT.md`）。
经验：**G5 必须在铺开前做**，成本 1 格 × 15-30 分钟，能省掉数小时无效 rollout；本次因先跑目标任务后做正对照而多耗 ~2 小时。

---

## 9. 故障处置手册（按症状）

| 症状 | 根因 | 处置 |
|---|---|---|
| Isaac 启动随机段错误（崩溃点漂移：hdSt/warp/torch clone） | 共享盘 Kit crash-state 目录被双节点写爆（1111 crash_*.txt） | `purge_kit_state.sh` + `kit_janitor.sh` 常驻（每 60s）；crashfile 数作为健康 KPI（应恒 0） |
| 异常后节点 100% CPU 挂 4 分钟无输出 | Kit 错误弹窗（容器无 zenity） | 装 zenity stub（`exit 0`） |
| t=0 专家 final_score=0 / 专家行为像上一个 episode | VPP2 server `get_action` 不带 obs → `_bind_client(None)` 清 client | 客户端 per-attempt `client_id` + `reset_client` + **get_action 也带 `_client_id` obs** |
| 隧道"假死"（curl 426 但推理超时/断连） | supervisor 误杀活跃 WS / 单流 HoL / TCP 半死 | 一 worker 一 ssh；探活"listener+426 或 ESTAB 不动手"；`ws_ping_timeout_s=300`；R²SI 用 `r2si_port_check` 判 LINK-OK |
| 细胞步骤不前进、无异常文本 | cuRobo IK 在共卡高竞争下挂死 | unified hang_watchdog（步骤停滞 300s kill），`PER_CELL_TIMEOUT` 只兜慢格 |
| 已成功格被覆盖成 fail | 迟到重复跑（队列快照过期） | `claim_cell` 开跑前复查 `best_of_3.json`（已修）；POISON 仅对真崩格用 |
| 4 格 pass 被墙钟误杀 | 固定 PER_CELL_TIMEOUT 不随格数放大 | `BATCH_TIMEOUT = PER_CELL_TIMEOUT × NB`（已修） |
| 同格出现混合 attempt（端口/次数不一致） | kill 后旧 attempt 残留 | 取格时无条件清理 `attempt*`（batch/single 两模式都做） |
| GPU OOM | 显存判据错（单 Isaac 9.2-9.4G，不是 14G） | free≥10G 才加；不共卡；A100 全量训练/大模型一卡一实例 |

---

## 10. 训练/推理资源切换（SOP）

### 10.1 用 A100 跑训练（如 S4）→ 之后恢复推理
```
① 停 worker 并确认连接=0（ss 检查）
② kill a100_guard（否则它会"修复"重启 VPP2 抢显存）
③ kill VPP2 实例（pid 精确）→ 验证显存释放
④ 训练（2 卡/臂 fsdp2 batch64 等；见 S4_GPU_PLAN.md）
⑤ 训练完：停训练 → 起 VPP2（a100_servers.sh 幂等补缺）→ 重启 a100_guard → a100_health GREEN
```

### 10.2 用部分卡跑 R²SI（新任务）并保留 VPP2
```
① 先迁走该 server 的 client（改隧道端口到保留的 server），验证新链路 426 + 真推理
② kill a100_guard
③ kill 要腾的 VPP2（如 6023/6025）→ 验证显存释放
④ 起 R²SI（一卡一实例 ~60.4G）→ curl 426 + LINK-OK
⑤ 记录：停掉的 VPP2 端口/卡；恢复时先 kill R²SI 再 a100_servers.sh 补 VPP2 + 重启 guard
（完整命令见 /mnt/public/hhx/timing_value_rd/R2SI_NOTES.md §12）
```

---

## 11. 交付包（移交训练方）

`timing_value_rd/s4_data/`（或 A100 同名目录）：
- `HANDOVER_README.md`：数据设定、文件格式/npz 键、帧公式、14 维 state/action、prompt、norm stats、每 (task,T) 统计、世代、LeRobot 用法、排除清单、复现命令；
- `datasets_v21/{t000,t015,t030,t050,t070,t090}/`：每 T 臂 LeRobot v2.1（每臂 = 一个数据集根：meta/ data/ videos/）；
- `DESIGN.md` / `VALIDATION.md` / `exclusions.json` / `failed_attempts_index.json` / `budget*.{csv,json}` / `growth_dashboard.{md,csv}` / `DELIVERY_MANIFEST.json`；
- 加载约定：`LEROBOT_ROOT=<arm 目录>` + `--data.repo-id=<arm>` + `LEROBOT_REVISION=v2.1` + `adapt_to_pi=False`。

---

## 11b. 数据迁移到训练机（A100）

> 集群 4090（yrfs `/mnt/public/hhx/Sim`）与 A100（GPFS `/mnt/public/hhx/timing_value_rd`）**不是同一存储**，必须显式同步。

```bash
# A100 侧拉取（增量、不覆盖、限速；a100-ops 脚本 s4_ops/raw_sync.sh）
#   目标 data_raw_cluster/{takeover,farm,pilot}/，每 30 分钟一轮，收工后最终补齐
# 本地 desktop → A100（data_raw_local/，单独目录避免覆盖集群版本）
tar -C /media/star/Work/Sim/timing_value_rd -cf - takeover farm pilot \
  | ssh -p 41275 root@113.56.214.18 'tar -xf - -C /mnt/public/hhx/timing_value_rd/data_raw_local/'
# 训练就绪格式（每 T 臂 LeRobot v2.1）另存 s4_data/datasets_v21/<arm>/
```
交付三套并存：`data_raw_cluster/`（主力原始树）、`data_raw_local/`（本地独有格）、`s4_data/`（训练就绪 + 文档）。
两棵树同 key 的 cell 会重叠 → 以 cluster 为准；本地独有 cell 单列，避免 legacy/重跑版本互覆。

## 12. 复刻 checklist（新机器从零）

1. 装 RoboDojo/XPolicyLab 环境（x1pro env python；**不要用共享盘未验证的 env 做训练/推理混装**）。
2. 放 zenity stub、跑 `purge_kit_state.sh`、起 `kit_janitor`、`ulimit -n 1048576`。
3. A100 侧起专家服务（VPP2/R²SI/Pi_05），`a100_health` GREEN / `r2si_port_check` LINK-OK。
4. 每 worker 一条 ssh 隧道（-L local→A100 端口），`ws_ping_timeout_s=300`。
5. `w_tk_node1.sh`/`w_tk_node2.sh` 起 worker（RD_OBS_SHRINK=2、RD_BATCH=4、独立 HOME）。
6. `farm_rollout.py --task <task>` 产失败种子（每任务 20-50 个）。
7. `run_tcurve.sh <task> <port>`（由 wrapper 循环）→ 自动 queue/claim/batch/落盘。
8. 挂 `hang_watchdog`、`tunnels --watch`、`target/monitor` 脚本。
9. `audit/refresh.sh` 出曲线；`s4_data/run_s4_pipeline.sh` 出交付包。
10. 收工：停 worker → 冻结快照（best_of_3 mtime）→ 重建交付包 → 写 README → 移交。
