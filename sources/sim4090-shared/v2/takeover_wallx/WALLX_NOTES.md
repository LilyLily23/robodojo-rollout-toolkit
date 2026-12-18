# WallX 专家数据线 —— 运维坑位与口径（wallx-ops）

## 1. client 侧 websocket 1011 "keepalive ping timeout"（会反复咬人）
- **现象**：长 episode（如 make_kong L=600，obs 帧大）跑到 5-15 分钟时 episode 中断，
  `takeover_wallx.py` 报 `CELLFAIL`，traceback 为
  `websockets.exceptions.ConnectionClosedError: sent 1011 (internal error) keepalive ping timeout; no close frame received`。
  同时 server 端日志显示一直正常回包、只是末尾 `<response undeliverable, client gone>`。
- **根因**：client 侧 keepalive ping 与多 MB obs 数据帧共用同一条 SSH 隧道 TCP 流；
  大帧把 ping/pong 头阻塞超过 ping_timeout，websockets 主动以 1011 关闭连接。
  server 侧不是问题（server 端 ping 很宽容）。
- **修复**：client 端 keepalive 彻底关闭 —— `takeover_wallx.py` 的 `_TimedWsClient`
  里**硬赋值** `kw["ws_ping_interval_s"]=None; kw["ws_ping_timeout_s"]=None`。
  ⚠️ 必须硬赋值：`eval_env.py` 会显式传 deploy_cfg 的 20/20 默认值，`setdefault` 赢不了。
  死链仍由 `request_timeout_s=180` 兜底；server 端 keepalive 保留 `ws_ping_interval_s=30 / ws_ping_timeout_s=600`（deploy.yml）。
- 适用前提：`ws_ping_* = None` 在 `client_server/ws/protocol/keepalive.py::normalize_ws_ping` 里就是"关闭"。

## 2. `UnStableError: All scene Unstable Error!` 是**随机**的，不要永久拉黑 layout
- 同一 layout 不同进程/不同次：有时 `env.reset` 直接炸，有时正常（例：pour s0l5 两个 arm 都炸，
  但 pour s0l9 在 A arm 成功、B arm 炸）。**不能**按 layout 永久排除。
- 处理：`cell_fail.json` 记 `n` 次失败，`cells_pending.py` 只在 `n>=3` 时跳过；其余让链重试。

## 3. b3 vs attempt1
- `takeover_wallx.py` 默认每格 best-of-3（成功即停）。计划格（PONR/S(T)/M7）用 **attempt1-only**：
  启动时 `WALLX_MAX_ATTEMPTS=1`（driver 支持的环境变量）。b3 会把成本×2-3 且 S(T) 口径失真。
- attempt1 数据始终在 `attempt1_episode.json` + `attempt1_suffix.npz` 里（两种模式都有）。

## 4. M7（首 chunk 动作差异）我的公式
- 数据：`attempt1_suffix.npz` 的 `suffix_action_left_ee_pose` / `suffix_action_right_ee_pose`（各 7 维），
  取 takeover 后**前 16 步**（K=16）；左右臂分别算。
- M7 = mean(|a_T[0:16] - a_0[0:16]|) / std(concat(a_0[0:16], a_T[0:16]))。
- VPP2 make_kong s2l0 参考值：T=0.02/0.05/0.1 → L 0.0009/0.0007/0.0010, R 0.0006/0.0005/0.0005；
  T=0.2 → L 0.259 / R 0.106（≈开环复读；>0.01 即视为"看状态"）。
- ponr-study 权威版 V1 与本公式同量级（0.00070/0.00056/0.00077），可直接对比。

## 5. server / GPU 事实
- WallX server：A100 `:6020`(task fold_clothes, CUDA5), `:6027`(task pour, CUDA4),
  `:6028`(task make_kong, CUDA0, 2026-10-30 起，专用于跨专家实验)。
  `task_name` 只影响 server 端 env 配置，**不影响 inference**（A/B 证明 6020 vs 6027 无差异）。
- node1 GPU 基线（2026-10-30 晚）：gpu0 ~14-16G(他人) + 1 sim ≈ 21-23G；gpu1 ~6G + 2 sims ≈ 23G（接近上限）；
  gpu2 已归还 n1-expert。**gpu2 跑 pour 时曾两次 renderer 崩/UnStable 偏多，pour 数据别放 gpu2**。
- 启动一律 `setsid nohup ... < /dev/null &`（dsh 重启杀不到）。
- 输出：json/npz 在 `/mnt/public/hhx/Sim/v2/takeover_wallx/<task>/...`，mp4 在 node1 `/opt/rd_media_wallx/...`（yrfs 不放视频）。

## 6. DAgger 数据媒体规则（2026-11-01）
- **media 必须写共享 yrfs**：node1 默认改 `/mnt/public/hhx/Sim/rd_media_dagger/wallx`（原来误写本地 /opt，本地盘会爆且 A100/node2 读不到）。
- manifest 的 `media_dir_rel` 是**相对 yrfs 根** `/mnt/public/hhx/Sim/rd_media_dagger` 的路径，跨节点可移植。
- **视频语义**：1 帧 = 1 控制步（25fps 只是封装标称值，非真实时间），只覆盖 suffix（专家段），不含 π0.5 prefix；`frames_equal_steps=true, video_covers="suffix_only"`。

## 7. 接管偏移实验（offset experiment, 2026-11-02）
- 目的：同一 rollout 在 t*-20/-10/t*/+10 四个偏移接管，检验"早介入是否有系统性收益"。
- 结果（wallx）：fold pre20 50% / pre10 65% / at 65% / post10 35%（n=20）；pour 53/42/26/37%（n=19）；合并 51/54/46/36%（n=39）。
- 跨专家：VPP2 左侧平坦(~70%)、at 峰值 73%、post10 33%；WallX fold 在 pre20 就掉到 50%，pour 的 at 只有 26%。
- 结论：**post10（右侧）在两个专家上都明显差；左侧差异是专家/任务相关的；"越早越好"与"越准越好"都不成立；窗口位置依赖专家表征而非任务内在属性。**
- 单条层面：39 条跑满 4 偏移中 21 单调 / 18 非单调（54%/46%）→ 窗口是统计性质。
- 文档：`/mnt/public/hhx/Sim/v2/offset_exp/wallx/OFFSET_EXPERIMENT_wallx.md`

## 8. pour expert_quality 实证
- pour takeover 实测（n=15 格）：a1 单发 20%（3/15）、b3 cell 27%（4/15）→ 与 `expert_quality="weak"` 一致。
- offset 实验里 pour：pre20 53% / pre10 42% / at 26% / post10 37% → **pour 越早越好、没有可用的人标窗口**，不适合"精确时机"任务。

## 9. 静默故障 #5：ffmpeg 编码在 CPU 争用下死锁（2026-11-02 09:00-09:35）
- 现象：`cells 不落盘`（1.5h 无新 best_of_3.json），但进程都在、sim 也活着、没有任何报错。
- 根因：每个 attempt 要写 3 路相机 mp4（最多 801 帧/路，经 ffmpeg 编码）。CPU 被其它线（VPP2 6 sim）抢满时，**ffmpeg 进程会静默卡住**（观察到 10 个 ffmpeg 同时存在、单个编码 >5min 不推进），sim 线程阻塞在 save_video，cell 永远写不出 b3。
- 识别方法：`ps -eo etime,args | grep ffmpeg` 看是否有编码进程 etime 很长且数量堆积；`CELLEND`/b3 长时间不出现但 sim CPU 仍高。
- 对策（推荐实现）：给 save_video 的 ffmpeg 调用加**超时**（subprocess timeout 或 ffmpeg -timeout），超时后该 attempt 记 `video_failed` 并继续写 b3（meta 标 `media_missing=true`），**不要无限等待**。当前 save 走 env API（`eval_env.py`），需在共享层包一层 timeout。
- 教训：**视频编码是独立资源瓶颈**，与 GPU/显存无关；并发 sim 数增加时要单独评估编码 CPU 预算。

## 10. 缺失 media 的口径统一（交付前）
- **raw 层**（`media_audit.py`，fold 全部 353 格）：3 路齐全 **313**；0 路 **30** 格（wallx 24 = 11 arm4成功+13 失败；wallx_n2 6 = 3+3）；仅 head 一路 **10** 格（wallx 10 = 3+7）→ **受影响 raw cell = 40 格**。
- **dataset 层**（n1-expert 审计）：`permanently_broken` arm4 = **15**（+1 短帧单独计）、DELIVERY broken 总数 = **23**（15 arm4 + 8 d2neg）。
- 两者关系：raw 受影响的 arm4 成功格 17 个，其中 15 个在 dataset 侧确认为 broken（另 2 个可能走了重试样本的另一 attempt）；raw 的失败格 23 个对应 dataset 的 d2neg broken 8 条（不是每个失败格都会导出 d2neg 样本）。
- **对外统一口径**：raw 层说"40 格受影响（30 无媒体 + 10 只有 head）"；dataset 层说"23 条 broken（15 arm4 + 8 d2neg，另 1 条短帧）"。

## 11. 视频正确性两级判据（raw -> dataset）
- **raw 层**（`attempt{N}_cam_{head,left_wrist,right_wrist}_{success|fail}.mp4`）：
  - mp4 是**完整 episode**（prefix + suffix）
  - 不变量：`3 路 cams 帧数相等` 且 `frames == steps + 1`
  - 实测：steps=421 / switch_step=250 / suffix_steps=171 → 3 路均 422 ✓
- **dataset 层**（exporter 产出）：exporter 先裁掉前 `switch_step` 帧、再重采样到 `suffix_steps`
  - 不变量：`n_frames == suffix_steps`（Lead 独立 QA：10/10 精确匹配）
- 用法：raw 层判"媒体是否完整可救"（wallx_fix 报表用），dataset 层判"样本是否合规"（交付 QA 用）。
- 注意：不要用 `suffix_steps` 去卡 raw mp4（会误判正常格）；反之也不要用 `steps+1` 卡 dataset 样本。

## 12. 内容完整性检查范围（n1-expert 实测）
- blackdetect/freezedetect 抽查 9 条（arm4 3 / arm3 3 / d2neg 3）：black 0/9，frozen 2/9（**都是 d2neg 失败样本**，失败后机器人本就会停 → 正常）。
- 结论：**内容完整性检查只对 train 层（arm3/arm4）做**；对 d2neg 做 freeze 检查会误报。
- 另外：`video_failed` 事件已统一到 `cell_abort.jsonl`（event/ts[int]/episode[abs]/tag/cams_failed/n_cams/run_id/gpu/task），meta 同步写 `video_ok=false`。

## 13. wallx_fix 补救结果（2026-11-02 13:10，38/38 完成）
- 目的：重跑 fold 媒体损坏的 40 格（去重 38 seed；17 个原 arm4 成功坏格 + 21 个原失败格）。
- 产出：`dagger_v1/wallx_fix` + media `rd_media_dagger/wallx_fix`（114 mp4 = 38×3），**a1-only**（6.5 格/h/client；2 client 跑 ~2.5h）。
- 结果（raw 层，判据 `frames == steps+1` 且 3 路相等，38/38 通过）：
  - `arm4_recovered 10`、`arm4_NEW 5`（原失败格重跑成功）、`d2neg_new 23`、`video_frame_bad 0`、`still_no_media 0`
  - **fold arm4 130 → 145**；D2-NEG 113 → 136
- 导出后（autoupdate）：`_w_fx` 38 条全 video_ok=true；`preferred` 10 在新样本、5 在旧但同样 video_ok、**0 在非 video_ok**；broken-only 组 11 → 1。
- dedupe（含新样本）：train files 732 → groups 632；d2neg 631 → 367；broken 11 files / 1 group。
- 工具：`wallx_fix_report.py`(六字段+帧数校验)、`verify_fix_detail.py`(导出后 preferred 验证)、`dataset_dedupe_map.py`。

## 14. 补救流程定稿（三层验证，wallx_fix 实践）
任何"重跑救回"都必须过三层，缺一层都不算救回：
1. **raw 层**：3 路 cams 帧数相等 且 `frames == steps+1`（`wallx_fix_report.py`）
2. **导出层**：新样本 `video_ok=true` 且 `n_frames == suffix_steps`（`verify_fix_detail.py`）
3. **dedupe/preferred 层**：同 `(task, traj_md5, arm, T)` 组内 `preferred` 落在 video_ok=true 版本（`dataset_dedupe_map.py`）
- 本次 final：raw 38/38、导出 38 条全 video_ok、preferred 0 条落在坏版本；
  fold arm4 130 → **145**；broken-only 组 11 → 1（1/732 = 0.14%，可接受，不补跑）。
