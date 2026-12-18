# 第三轮策略探针阶段收据

所有训练和仿真病例取自第二轮获准开发布局。机器人每次策略回复含 50 项控制命令，q 表示已执行到的观测步，E 表示第一条实际不同的命令。纯旁路清空返回命令，配对只在逐条命令相等且刚体、机器人状态前缀符合容差时归因。25 Hz 投影以 40 ms 周期换算，仿真实跑采用同步传感和 RPC。

## 四种方法

| 方法 | 实测输入与结果 | 证据 |
| --- | --- | --- |
| SAFE | 中央组在 660 条开发轨迹真正 q50 末步隐藏上拟合 MLP/GRU。原 13 个共同观测点中，MLP q400/q600 终局排序 AUROC 0.715/0.832。成功轨迹定常限给出 226/460 个失败报警、18/200 个成功报警及人工威胁窗 1/10 | [中央开发拟合](../../../race3/evidence/safe-probe/report.json) · [论文](https://arxiv.org/html/2506.09937v2) |
| SAFECAST | 对照组在同一布局和种子实际运行四臂，原、光照和改写各 714 步通过；图文联合扰动 1,050 步失败，从 495 步开始丢三件支撑。各臂独立复位。精确同帧固定种子的净扰动对照另存 | [四臂实发](../../../race3/contrast/online/job-31557/canary-report.json) · [同输入敏感性](../../../race3/contrast/input-sensitivity-02/report.json) · [论文](https://arxiv.org/html/2608.04246v1) |
| FIPER | 真实独立样本 6,864 套，覆盖 572 个 K12 观测，全部 76 轨共 1,292 个观测。成功布局校准的视觉语言 RND 与两臂 Cartesian ACE 在 q500 的联合风险 AUROC 0.835。定常限命中威胁 0/10、确认 0/10、联合误报 0/16。K12 真 RPC p50/p95 1.846/2.188 秒。时变带主分割 q500 0.758，配对布局差的 95% 重采样区间 −0.228 至 0.070 | [实际采样和恒阈](diagnostic-phase-score.json) · [时变带](diagnostic-functional-fiper.json) · [论文](https://arxiv.org/html/2510.09459v1) |
| VLA-FAIL | 固定初始高斯，首去噪 action expert 的 50×1,024 特征，逐 token 全维平方马氏距离最大值。10 个人审威胁窗中稀、全 q50 标定都 0，确认由 6/10 到 1/10，联合误报由 0/16 到 2/16，q500 终局 AUROC 0.701 到 0.658。全 q50 共 1,067 个真输入。短段实发和旁路比较同一绝对动作槽，长期原计划和相邻新计划分别度量 | [稀 q50](diagnostic-q50-gpu-score.json) · [全 q50](diagnostic-q50-full-cal-score.json) · [真实重叠](fairq01-actual-issued-acc.json) · [已发计划 ACC 标定](acc-actual-issued-cohort.json) · [论文](https://arxiv.org/html/2606.21386v2) |

原图 K24 实际热 RPC p50/p95 2.946/3.405 秒。八份相同原图和噪声的 GPU 单进程模型计时中，K8/K12/K24 批处理 p50 为 514/685/1,274 ms，串行为 920/1,398/2,830 ms。带 3+9 独立成功布局阈值的 K2 熵代理，q500 AUROC 为 0.801–0.846，真实威胁与确认各 0/10。共享视觉前缀版本完成两个原图 CPU K2 兼容性测量，原始 GPU K2 端到端待实测。 [K24 收据](diagnostic-live-raw/T-537EBB74/diagnostic-rpc.json) · [GPU 批处理](diagnostic-action-batches.json) · [K2 诚实标定](ace-reduced-independent-calibration.json) · [CPU 共享前缀](diagnostic-shared-observation-cpu-k2.json)

## 真 q 与实发 E

- 冻结代码门在 15 轨真追加 29 次，另做 52 个原 q50 锚。GPU RPC 加校验 p50/p95 143.2/183.2 ms。按同一探针原 q50 威胁 2/10，追加后暂停命中 5/10，25 Hz 投影 4/10，额外 80 ms 后为 2/10，确认 6/10、联合误报 2/16。限制单轨单次且最多距下一 q50 20 步时，60 ms 传感场景只保留 9 个实际曾采回包，威胁 3/10。 [追加证据](cuda-all-gate-v2/score.json) · [有界回包重放](shadow-budget-measured.json)
- T‑A0E5544E 的 q50、q25、q10、adaptive 都真实失败于 1,050，分别驱动 21、41、101、25 次。shadow10 在 711 步真通过，15 次驱动加 57 次丢弃回复。五臂都从 E1 有命令差异，首张 JPEG 在额外请求前已有像素差。 [实发与开销](canary01-complete.json) · [第一帧](canary01-query0-jpeg-audit.json) · [相位拼片](canary01-head-control-425-565.mp4)
- T‑537EBB74 原 1,050 命令逐条重放，位置、速度和机器人遥测全等。q487 真重推在 106.84 ms 回包，距前条完成 241.37 ms 发出 E488。严格 q10 与 q50 双支共用前 460 条真实命令及状态，q10 从 E461 改发、实测前条到发出为 266.97 ms，原 q50 配对从 E501 改发。继续、q487 重推、q10 与 q50 的失撑都始于 q499，至 q550 各持续 52 步，1,050 真失败。 [原命令重放与重推](anchor01-complete.json) · [严格 q10/q50 比较](fairq01-common-cut.json) · [片段](fairq01-q10-vs-q50-443-550.mp4)
- T‑537 同数据的独立中央教师分支在 obs488 后 53.7 ms 真发 E489 保持，E501 接重新抓取，889 步真实通过。受保护三件持续失撑为零。快速发新 π0.5 计划、保持、教师重新抓取具有不同动作与实测结局。 [中央三支实测](../../../race3/live/snapshots/31650-matched-threeway.json)
- T‑63 原始支撑板 q579 开始几何扰动，q585 进入持续失撑，q596 确认。真 K8 同时钟 ACE 到 q581，LLMD 到 q585。更早 q538/540/541/545 用批准的三视图和机器人历史完成两种 CPU 真 K1。同一台 CPU 上核验 q500 原种子重建锚与新增请求的噪声哈希，同时保留独立噪声提案。原 E549 左腕目标偏 5.2–8.9 mm，冻结三头都低于威胁阈。T‑130 真通过的归档，q235–285 板最大偏 12.7 mm、转 32°，q248 开始连续低速，714 步通过。短窗真 K8 各项未响。 [T‑63 原实测](source-mechanism-motion-0.json) · [T‑130 原实测](source-mechanism-motion-1.json) · [真 K8](diagnostic-mechanisms-k8-score.json) · [早期 K1](contact-pregrasp-cpu-v1.json)

- 冻结预抓门覆盖的 21 轨共完成 23 次额外的 CPU 策略查询，逐条校验原活跃计划的种子。以旧计划闭爪所在的同一命令步比较，目标腕位移 p50/p95 4.46/10.72 mm。实际 CPU 回包均晚于计划闭爪。按另批 GPU p95 加 80 ms 投影，18/23 次可在闭爪前或当步交付，其中原正例 1/2、负例 11/13、未知 6/8。两个冻结头的实际威胁命中均未增加，暂停场景中基准 hidden-peak 联合误报从 2/16 增至 8/16。23 次全部丢弃动作。 [实测回包与冻结头](cpu-pregrasp-cohort-v1/score.json) · [旧闭爪对齐与时钟明细](cpu-pregrasp-cohort-v1/clock-audit.json)

## 暂停处的服务器与审计入口

- 本机 GPU 于 18:35:31 明确交还。T‑63 q540 同噪声原图和实发配对及 T‑130 q237 原图和实发配对完成启动前检查，本机尚未启动。独立 K2 预备集 12 成功布局的 132 个输入已封存。 [本机启动前检查入口](run_local_pairs.sh) · [本机配对与边界](LOCAL_PAIR_PLAN.md) · [K2 输入清单](diagnostic-reduced-ace-k2-calibration/diagnostic-prepared.json)
- 32513（接触）与 32514（原通过且可回稳）在正常一张 GPU 串行队列。远端根为 `/shared/public/hehexie/Sim/runs/tower_monitor/race-3/probe-20261126-healthy01`，目录 `job-32513`、`job-32514`，分别用 `slurm-32513.log`、`slurm-32514.log` 定位。完整分支凭 `mode/build_tower/selector0/layout11/live-audit.json` 或 `mode/build_tower/selector1/layout44/live-audit.json` 验证。关链前 31450/31451/31754/31883 均在 node4 零命令失败。 [正常队列回执](healthy01-submit.log) · [归档命令与状态审计](audit_anchor.py) · [机制物理审计](audit_mechanism_motion.py)
- 在严格共同物理前缀上，T‑537 q25 曾到 q750 遇材质等待触发 watchdog，adaptive 和 code 尚无合格完整分支。早期自由分支 q25/adaptive 有真实终局，严格配对仍待完成。同步追加的 p95 及离线不停钟投影均已量化，实际并发控制未运行。 [超时日志](fairq01-results/archive-q25-1746.log) · [已完整严格分支分母](probe-release-verified-1915.json)
