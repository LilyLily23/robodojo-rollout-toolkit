# R²SI（WorldScape-Policy-2）在 RoboDojo 上的接入评估报告

> ⚠️ **适用范围澄清（2026-10-29 晚追加）**：本报告的负结论**只对**我们当时使用的
> `wsp_2_posttrain_robotwin2_c2r_auto_serve`（RoboTwin2 域、auto 模式带 Qwen planner、robotwin_concat、RGB、horizon48）成立。
> 官方已于 **2026-10-23** 发布 **RoboDojo posttrain 版**：HF `manifoldai-research/WorldScape-R2SI`
> 的 `wsp_2_flash_posttrain_robodojo` / `wsp_2_memory_posttrain_robodojo`（各 24.4GB、joint 绝对、interactive 无 Qwen planner、
> mosaic_2x2、BGR、horizon24/replan24）；XPolicyLab PR #162 提供 WAM-only `serve_robodojo.sh`（不需 Astra API）。
> → RoboDojo 版尚未测；正按 `MODEL_RESEARCH_WALLX_R2SI.md` §C 的 G5 正对照流程重测，结论待更新。

> 日期：2026-10-29（下午）。结论：**未通过端到端可用性验证**——t=0 纯专家在多个任务上全部失败，
> 经 12 项假设逐项排除后判定为"该 ckpt 的 XPolicyLab 适配链在本项目 RoboDojo 环境不可用"，
> 而非环境/客户端/尺度/协议问题。本报告保留完整证据链，供后续复现与接手人继续。
> 服务端：`/mnt/public/hhx/projects/RoboDojo/XPolicyLab/policy/WorldScape_Policy_2`；客户端：`takeover_rollout.py`。

---

## 1. 结论摘要

| 项 | 结果 |
|---|---|
| 目标 | 用 R²SI 作强专家，为 `stack_bowls_random` 产出 takeover rollout（t=0~0.9 六档） |
| 实际 | **t=0 纯专家 rollout 全部失败**：`stack_bowls_random` 3 格 + `stack_blocks` 正对照 1 格，均 success=false / final_score=0 |
| 判定 | 非任务覆盖问题（stack_blocks 官方 SR 84% 也 0）；非接口/尺度/协议问题（见 §3）；**适配链/权重在本环境不可用** |
| 处置 | 止损：停 4 worker + farm；R²SI 回收为 VPP2；算力回主网格；产物全部保留 |
| 后续建议 | 先用 R²SI 官方 eval 路径在**原始 RoboTwin2 环境**复现 1 集成功，确认 ckpt 本身可用；再回 RoboDojo 对齐（相机/state/instruction/渲染/kit 参数逐项）|

## 1.7 三层构成澄清（避免误读 "R²SI = GPT-6+WAM" 或 "= Qwen+WAM"）

R²SI 是 **Agent + WAM 双层架构**，公开材料里有三个不同变体，容易混淆：

| 变体 | 构成 | 代码/配置证据 | 本项目状态 |
|---|---|---|---|
| **榜单 R²SI（agent-wam，#4 SR 39.35%）** | 外层 Agent = **`gpt-6-astra`**（effort high，需 `R2SI_API_BASE`/`R2SI_API_KEY` 付费 API）+ WAM（WorldScape Flash/Memory 策略） | `policy/WorldScape_RSI/harness/configs/inner_agent.json`: `{"kind":"agent","model":"gpt-6-astra","effort":"high","memory":"full_episode",...}` | 未跑（需付费 API） |
| **WorldScape Policy-2 auto 版（10-29 早先测试的 `wsp_2_posttrain_robotwin2_c2r_auto_serve`）** | **Qwen3-VL-4B planner + WAM**（auto 模式，VLM 本地权重） | ckpt 含 714 个 vlm 张量；`worldscape-policy/configs/conditioning/auto_qwen3vl.yaml` → `Qwen/Qwen3-VL-4B-Instruct` | 实测失败（RoboTwin2 域，2 格 score=0） |
| **RoboDojo posttrain 版（`wsp_2_flash/memory_posttrain_robodojo`）** | **纯 WAM**（interactive 模式，`observation_history_segments=8`、24 actions/chunk；**无 Qwen planner、无外部 agent**） | `serve_robodojo.sh`（PR #162）+ `inner_agent` 不参与 | 协议全通；stack_blocks score 15、align_blocks 未 success → 能力不足 |

**结论**：
1. "Qwen + WAM" → 指 WorldScape policy **auto 模式内部**的 VLM planner（robotwin2 版），不是榜单 Agent；
2. "GPT-6 + WAM" → 指榜单 agent-wam 那行的**外层 Agent**（PR 明确 `gpt-6-astra`）；
3. RoboDojo 公开权重只有**纯 WAM**；要用"Qwen+WAM"需在 RoboDojo 数据上微调，要用"GPT-6+WAM"需付费 Astra API。
4. 因此本项目结论是"**纯 WAM 不宜作产线专家**"，不能推广为"R²SI 整体不可用"。

## 2. 已确认可用的部分

- **服务端部署**：4 实例（6012/6013/6014/6015，gpu3/4/5/7，各 ~60.4G，426，LINK-OK，单次 get_action 1.5-1.7s/48 步）
- **协议**：每 chunk **48 条 obs（每步一条）** + 每 48 步一次 `get_action` + 每 attempt 全局 `reset`（`reset_client` 不支持时 fallback `mc.call(func_name="reset")`）
- **链路判定**：`curl 426` 只说明 listener；必须 `s4_ops/r2si_port_check.sh` 真推理 48 步才判 LINK-OK（曾遇隧道半死导致"假 hang"）
- **单 client 约束**：一 server 一 client（并发第二个 client 会 `Cannot predict before ...`）
- **ckpt 变体正确**：`wsp_2_posttrain_robotwin2_c2r_auto_serve` = 8 shard、含 714 个 VLM 张量 / 216 memory / 979 dit（auto 模式）

## 3. 排除项（每项都有实测/源码证据）

| # | 假设 | 证据 | 结论 |
|---|---|---|---|
| 1 | 任务不支持 | ckpt README per-task 表 + RoboDojo leaderboard：`stack_bowls_random` SR **76%**、`stack_blocks` **84%** | ❌ |
| 2 | 动作空间/尺度 | `transform_bundle.json`：14 维 absolute、clip±5、gripper idx6/13；suffix 统计：关节 ±3.2 rad、z-score<2.2、gripper 合法、平滑 | ❌ |
| 3 | view layout | ckpt `config.json`/`model_config.yaml` = `robotwin_concat`；运行日志确认生效 | ❌ |
| 4 | 相机键映射 | model.py `CAMERA_KEYS`：cam_head→head、cam_left/right_wrist→left/right；obs dump 三路有效 | ❌ |
| 5 | instruction | obs dump：`"Stack the three bowls together."`；instruction 敏感性 probe（正确/空/错误 ×3）差异 ≤1.5× 噪声底 → **instruction 无可见效应** | ❌（且值得记录：auto 模式 VLM planner 对最终动作影响有限） |
| 6 | 图像质量 | dump 480×640 uint8、head 见 3 碗+双臂、wrist 有效、mean/std 正常 | ❌ |
| 7 | state 打包 | 14 维 [L6,Lg,R6,Rg] 与 ckpt state_fields 一致；reset 时 joint=0、ee_joint=1.0 | ❌ |
| 8 | 控制时序 | RoboDojo `eval_env.take_action_batch` → `process_control_info` 内部把 1 个策略动作展开成 `int(1/(dt*collect_freq))=10` 个 substep（40ms = 25Hz），与 RobotTwin2 一致 | ❌（`RD_ACTION_REPEAT` 保持 1） |
| 9 | obs 2× shrink | 结构分析：head 目标 256×320，shrink 后 240×320（几乎无损）；A 组 shrink=2 动作 3σ 正常 | ❌（A/B 未及完整跑完即止损） |
| 10 | 并发争用 | A 组与正对照并行时 env 变慢（wall 27min vs 14min）但动作分布一致 | ❌ |
| 11 | 初始位姿域隙 | RoboDojo reset 关节全 0 vs RobotTwin2 home ≈joint1/2 1.09/0.78 rad；方案已备（`s4_ops/INIT_QPOS_PATCH.md`）未及执行 | ⏸ 未验证 |
| 12 | 全局配置 | **stack_blocks 正对照 t=0 = score 0**；官方客户端对照（`src/eval_client/main.py`, num_envs=1/2）同期待验证 | ❌ 全局 |

## 4. 行为证据（视频抽帧）

`stack_bowls_random s0/layout0/t0`（A 组，shrink=2，1600 步）head 相机视频：
- t=0：正常场景（桌面 + 3 碗 + 双臂位于画面底部两侧）
- 50%：**左臂举到桌面上方**，右臂完全未动
- 75%：左臂降至左侧碗上方
- 98%：左臂悬停碗上方，**3 碗仍散落、无堆叠**；右臂全程未动
- 动作统计：左臂 std_mean 0.268（L_arm1 均值 2.27、极值 2.9，无饱和）；右臂 std_mean 0.050（贴近 reset 零位）

→ 典型"单臂行为 + 任务未推进"的模型偏置，不是接口错误、不是尺度错误。

## 5. 复现/证据文件清单

| 内容 | 路径 |
|---|---|
| 官方 ckpt | `/mnt/public/hhx/timing_value_rd/ckpts/WorldScape-Policy-2/wsp_2_posttrain_robotwin2_c2r_auto_serve` |
| 适配器（含 obs 兼容 patch） | `XPolicyLab/policy/WorldScape_Policy_2/model.py`（备份 `model.py.bak_obs_*`） |
| 4 实例配置/启动 | `R2SI_NOTES.md` §11/§12/§17/§18 |
| 链路判定脚本 | `s4_ops/r2si_port_check.sh`（DEAD / LISTENER-ONLY / LINK-OK） |
| obs dump 工具 | `takeover_rollout.py` 的 `RD_DUMP_OBS`（含 raw 图 + state + instruction + shrink 值） |
| suffix 诊断 | `s4_ops/r2si_suffix_diag.py`；`s4_ops/r2si_shrink_ab_suffix.py` |
| instruction probe | `s4_ops/r2si_instr_probe.py`；结果 `s4_ops/logs/r2si_instr_probe.json` |
| 失败格产物 | `/mnt/public/hhx/Sim/bowls_ab/out_s2`、`out_s1`、`out_sbctl`；`takeover/stack_bowls_random/` |
| initpose 实验方案 | `s4_ops/INIT_QPOS_PATCH.md`（未执行） |
| 负对照任务 | stack_blocks（R²SI 官方 SR 84%）→ 同样 0 |

## 6. 下一步建议（接手人）

1. **先在原始 RoboTwin2 环境**用官方 eval 路径复现 `stack_bowls_three` 1 集成功（确认 ckpt + 官方环境可用）；
2. 若可用 → 在 RoboDojo 侧逐项对齐：相机内参/FOV/分辨率、腕相机安装位姿、state 定义（gripper 归一化）、渲染器/kit 参数（zero-delay render-sync 等）、instruction 文本、reset 位姿；
3. 再跑"初始位姿域隙"实验（`INIT_QPOS_PATCH.md`）；
4. 若仍不可用 → 该 ckpt 不适合本项目 RoboDojo 管线，改用已验证的 VPP2 强专家。
