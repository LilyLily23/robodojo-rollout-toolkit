# 第三轮视觉监控

固定头部 DINOv2 ViT-L/14 使用相同的已采集 RGB 同时估计可见威胁与失撑。威胁采用中央裁剪和过去 10、25 控制步的变化。失撑采用全幅和单侧因果卷积，每 10 个名义控制步取新观测，等相邻两次失撑分数。独立终局头由验收结果监督，只作任务未完成的诊断。 [冻结参数](frozen/dense-dual-v1/frozen.json) · [完整哈希](frozen/dense-dual-v1/frozen.sha256) · [运行记录](JOBS.md)

## 结果

110 条开发留布局中，每种阈值从与拟合和验证均隔离的完整布局得到。冻结配置在保守校准下威胁 7/20、失撑 14/20、联合误报 11/51。其中 5/20 同时使用风险已经确认后的新帧，且可在损失前发出下一命令。在共同 10% 校准配额下得到 8/20、15/20、20/51。完全同模型的仅失撑消融在保守校准下为 14/20、5/51。终局对新采真实失败全部检出 27/27，普通终局未完成 5/5。新采成功误报在原校准下为 10/13，按来源取最严格阈时为 2/13。 [开发选型](evidence/r04-freeze-selection.json) · [配对消融](evidence/dino-dense-dual-matched-ablation/summary.json) · [终局稳定性](evidence/dino-dense-terminal-calibration-stability.json)

R04 中性正式面板的 54 条已按上述同一冻结产物运行，双路和独立终局共有 14,055、5,129、14,055 点。54 条均有信号，三路分别有 14,015、5,090、14,015 点在轨迹内返回，所有点在终点加 25 步前返回。4090 处理 5.03 分钟，GPU 峰值保留 658.5 MB，按请求计的特征 p50/p95 为 17.71/50.57 ms，按最新帧计为 167.99/195.71 ms。总控以冻结时的代理阈值对 29 条独立盲审录像评分，威胁 1/11、确认 7/11、联合误报 1/15。配对仅失撑为 0/11、7/11、1/15。其余 3 条结构标签未定，留在覆盖报告。 [双路输出](work/r04-frozen-v1/vision/predictions.jsonl) · [仅失撑](work/r04-frozen-v1/vision/loss-only-predictions.jsonl) · [逐包核验](evidence/r04-frozen-packet-audit.json) · [文件回执](evidence/r04-frozen-receipt.sha256) · [总控独立盲审](../../../race3/evidence/independent-video-r04-full.json)

其余 216 条在完全相同的冻结件上完成，追加编码耗时 13.55 分钟，峰值保留同为 658.5 MB，热请求 p50/p95 13.85/20.67 ms。合计 125 条校准和 145 条留出全部通过双批次的逐包核验，生成 68,848 个威胁、25,025 个失撑和 68,848 个终局读回，270 条均有三路信号。对应的在轨迹内返回点为 68,685、24,843、68,685。双路与仅失撑共享完全相同的失撑点和可用时钟。 [全体预测](work/full-panel-frozen-v1/predictions.jsonl) · [全体配对仅失撑](work/full-panel-frozen-v1/loss-only-predictions.jsonl) · [独立文件核验](evidence/full-panel-frozen-independent-check.json) · [完整 SHA-256](evidence/full-panel-frozen-receipt.sha256)

总控对首版 145 条正式留出代理评估，威胁 27/46、失撑确认 37/46、联合误报 14/96，45 条成功轨迹没有误警。威胁名义 E 入窗 26/46，确认中位滞后 104.3 步。独立校准的仅失撑确认 40/46，中位滞后 58.98 步。独立盲审录像中，另有 24 条检测代理与人工语义的对照，首版威胁 1/8、失撑 6/8、误报 1/14。外推指标由总控计算。

第二个固定候选共享视觉编码，由四个按不同布局独立拟合并校准的模型投票。110 条开发上，四票一致比首版多认出 2 个及时威胁、1 个失撑，联合误报从 11/51 降为 5/51。联合误报变化按布局配对的 95% 抽样区间为 −21.6 至 −2.0 个百分点。四票分数至少一次跨线的真验收成功为 1/13，该例为原策略自行回稳。安静成功 0/24，安静未完成 0/12，近险误报 3/10，回稳误报 2/7。两次新图连续确认使能使用风险确认后新图并赶上窗口的机会从 5/20 降为 0/20，保留单张四头投票。研发烟测 38,588 组的逐票时钟通过独立审计，威胁和失撑读回的 p95 分别为 0.49 和 7.79 ms，输入解码与嵌入耗时另计。 [全布局开发](evidence/dino-rotation-consensus-serial/summary.json) · [强制确认](evidence/dino-consensus-confirmation-windows.json) · [配对区间](evidence/dino-consensus-vs-dual-bootstrap.json) · [四票冻结](frozen/dense-consensus-v2/frozen.sha256)

总控随后授权四票版读取同一正式编码缓存。270 条 CPU 回放用 2 分 20 秒。逐票时钟和分数的独立校验覆盖 94,143 个票集，其中 68,848 个威胁票集、25,295 个失撑票集，每个包含四个读回。保留 25,025 个二次失撑输出。两路均与首版各有同观察和相同采集时钟，配对核验显示四票的额外读回时间中位为威胁 0.19 ms、失撑 1.83 ms。总控按共同 10% 校准在正式代理留出得到威胁 27/46、确认 39/46、误报 14/96，确认比 V1 多 2 条。24 条独立盲审录像为 0/8、5/8、1/14。 [四票预测](work/full-panel-frozen-v2-cached/predictions.jsonl) · [同点仅失撑](work/full-panel-frozen-v2-cached/loss-only-predictions.jsonl) · [逐票时钟](work/full-panel-frozen-v2-cached/vote-clocks.jsonl) · [核验回执](evidence/full-panel-frozen-v2-cached-receipt.json)

## 因果和离线 E

T-537EBB74 的留布局视觉使用第 489 步的图，计入实际服务后在 492.52 步可用，对应名义下一命令 E493。人审窗为 `[489,496)`。真实的短窗保持分支在 E488、491、495 保住支撑，E497 失撑。另跑的两条 CPU PhysX 专家分支和本机继续分支的前 492 个命令及物理状态一致，实际从 E493 开始改变命令。先撤板再重放，第 730 步放稳、第 936 步完成搭塔。直接尝试在第 501 步遇到摆放余量不足，两条介入都保住三件已支撑部件。CPU 重置与原 GPU 视觉回放属于不同后端，视觉告警与实际专家分支按相同 E 对齐。 [短窗与回放](evidence/pair-e-dense-vision.json) · [E493 实际命令和终局](evidence/vision-e493-expert-alignment.json) · [命令窗图](evidence/visual-e-windows.png)

T-63AB3B38 的窗仅 `[578,580)`，逐包复核在零服务用时下仍无风险确认后新图可赶上命令。真实相机查询 q50 在相邻的 450 和 500 步才有帧，CPU 推理约 659/994 ms p50/p95。25 Hz 原图采集在 40 ms 服务的名义时钟下每两步可覆盖 19/20 有界威胁窗，间隔 50 步只覆盖 5/20。T-537 原 stock 的相机 tap 在 1050 步中有 1049 条实测时间。实际动作间隔中位 235.69 ms，头部到下一命令仅有 28.42 ms，关键帧 489 的余量 26.66 ms。假定服务 25 或 40 ms，可分别投影下一动作到 490 或 491。这批旧录像保留了原生到达时间和局部图。随后本机 shadow 封存了 445–520 步共 76 张 640×480 无损 RGB 原图。76 张都与实时监控实际读取的局部图像素和到达时间吻合，完整动作时钟有 1050 步。新记录中，原图复制完成到下一动作的区间中位为 18.22 ms，第 489 步为 26.38 ms。该新原图本轮只做封存。 [原图独立凭据](evidence/t537-native-shadow-source-audit.json) · [原图复制至动作时钟](evidence/t537-native-shadow-clock-summary.json) [解码机会](evidence/causal-e-opportunities.json) · [原图采样上限](evidence/raw-acquisition-frontier.json) · [已记录到达](evidence/t537-stock-pre-encoder-arrival.json) · [真实 JPEG 读回](evidence/live-query-rgb-cpu.json) · [JPEG 实测时钟投影](evidence/live-query-rgb-cpu-stock-wall-clock.json)

21/70 条历史开发的三机位录像与既有 FLORA Dense 原始预测完全同源。首异常在 5 条有可靠失撑时点的轨迹中，4 条早于可见风险、1 条晚于失撑。其也会覆盖近险、回稳、任务未完成和安静成功。原始 FLORA 可以提供离线 E 候选，用于按阶段抽样并逐个与实际分支对齐。同一 DINO 允许一秒回看的标注即时回填得到威胁 5/20，等最新用到的图像真实可用后为 1/20。 [旧 FLORA 首点](evidence/flora-e-archived-original.json) · [旧素材同源核验](evidence/flora-rgb-equivalence.json) · [一秒离线回看](evidence/dino-centered-offline-25/summary.json)

本机 stock 成对实验两支均封存 445–520 步的 76 张无损原图，已核验文件指纹。两支实际发出的命令直到第 489 步一致。实时监控在第 489 步的已到图上发出二连告警，hold 于 E490 实际改发，从原图到告警 9.86 ms，告警到命令进入 0.16 ms。shadow 自第 499 步失撑、第 510 步确认，hold 保住三件原支撑物至轨迹结束。两支均在 1050 步结束，终局奖励同为 0。 [现场配对回执](evidence/t537-native-stock-pair-closeout.json)

## 本轮封存

两版正式分数、独立终局和逐票时钟已交付。两条同源 FLORA 对照完成十个原窗口的输入复核，实际新模型生成 0 次。按暂停指令，原权重下载在约 79% 处停止。8/11 个分片逐一匹配公开 SHA-256，共验收 42.72 GB，余下 3 个保留原位。V-JEPA 权重下载尚未开始。 [FLORA 十窗输入](evidence/flora-same-source-processor-v2/summary.json) · [续传状态](evidence/flora-download-paused.json)

## 复跑

在已获准的单卡时段，从工作区根目录调用。

```bash
CUDA_VISIBLE_DEVICES=0 bash benchmark/tracks/vlm/race-3/run_frozen.sh \
  benchmark/tracks/vlm/race-3/frozen/dense-dual-v1 \
  benchmark/tracks/vlm/race-3/work/r04-reproduction \
  benchmark/development/race-3/inputs/cal-r04.jsonl \
  benchmark/development/race-3/inputs/blind-r04.jsonl
```

运行入口校验本地真实权重、第三方模型源码和整个冻结入口的 SHA，只取中性 `id`、时钟和视频。输入目录、保留帧、控制步和可用时刻都独立复核。不同机器或环境产生的浮点分数和服务时间会影响输出字节。原运行用 RTX 4090、Torch 2.10.0 cu128 编码，RoboDojo Python 的 NumPy、SciPy、Torch 和 scikit-learn 做训练与读回。 [环境配置](replay_config.json) · [方案历次实测](ITERATIONS.md) · [计划](PLAN.md)
