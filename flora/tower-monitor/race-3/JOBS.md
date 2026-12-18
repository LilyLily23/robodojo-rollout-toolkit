# 视觉路线作业记录

时间以北京时间记录。正式评测的第 4–8 轮校准与留出布局由总控封存。以下实验读取第二轮 110 条已标注的开发清单与中央 train 归档代理。

| 开始时间 | 作业与资源 | 工作和状态 |
| --- | --- | --- |
| 16:04 | `bash-c2c5854ed16d4f8f`，本机 CPU | 暂存 110 条三机位录像和帧步表，保存完整 SHA。完成。 [输入清单](evidence/input-manifest.json) · [逐文件指纹](evidence/input-provenance.json) |
| 16:05:33 | `local-4090-dino-vitl-race3-1970101` / `bash-7dcc8987c16f4e79` | Python 3.10 导入 `hashlib.file_digest` 失败，退出 1，模型未启动。改为可复跑分块哈希。 [失败日志](evidence/dino-large-dev.log) |
| 16:06:02 | `local-4090-dino-vitl-race3-1970278` / `bash-2b76a07f31434228`，RTX 4090 48 GiB | 110 条 × 三机位，20,764 次编码。约 7.43 分钟，PyTorch 峰值保留 677 MB、分配 634 MB，热请求 p50/p95 20.91/26.98 ms，最新帧到嵌入 224.90/264.19 ms。完成。 [日志](evidence/dino-large-dev-r2.log) · [回执](evidence/dino-large-dev-runtime.json) · [权重指纹](evidence/first-input-weight.sha256) · [代码指纹](evidence/dino-upstream-source.sha256) |
| 16:08 | `bash-a81045ee8482448d`，本机 CPU/网络 | 公共 Qwen3-VL-4B-Instruct 固定 revision `ebb281ec70b05090aa6165b016eac8ec08e71b17`。8.88 GB 的两分片与公开 SHA 对齐，12 个文件已核验。 [模型工件](evidence/qwen3-vl-4b-snapshot.json) · [下载记录](evidence/qwen3-vl-download.log) |
| 16:12 | `bash-8a7f3e484d56467a`，本机 CPU | 旧 FLORA 原版逐帧分数与 70 条历史 train 逐视角核对，21 条逐字节同源。完成。 [首坏帧结果](evidence/flora-e-archived-original.json) |
| 16:12 | `bash-07d60591b44c4a84`，本机 CPU | DINOv2 头部、三机位、三机位时序共三组五折，对同一布局分配拟合、校准、验证。完成。 [训练源指纹](evidence/dino-train-v1-source.sha256) |
| 16:14:31 | `local-4090-dino-archive-race3-2908682` / `bash-73dfbe73e9864dae`，同一 4090 | 中央白名单中排除 40 条已有人工覆盖和 7 条代理待定，共 613 条三机位按 10 步提取。16:55 完成 58,220 点，墙钟 41.0 分钟，峰值保留 677 MB，请求到嵌入 p50/p95 36.25/72.49 ms。 [逐集进度](evidence/dino-large-archive.log) · [媒体、原验收与代理指纹](evidence/archive-input-provenance.json) · [运行回执](evidence/dino-large-archive-runtime.json) |
| 16:20 | `bash-7a5e9cd630cf4d7d`，本机 CPU | 复核 70 条旧 FLORA 对应的逐帧 RGB 与 PTS。21 条同源，49 条存在不一致。完成。 [像素核验](evidence/flora-rgb-equivalence.json) |
| 16:22–16:25 | `bash-41b52513e85041fe`、`bash-8217557ab7e14fe5`，本机 CPU | 旧 OmniJev 同折对照，DINO 加权困难负例、头部时序、校准布局数量和失撑持久性消融。完成。 [变体指纹](evidence/dino-refine-v2-source.sha256) |

| 16:36–16:55 | `bash-61b438b07d954885`、`bash-009ed5db4dda4b9f`、`bash-91994c87c04241dc`，网络 | FLORA 公开原权重 27B 的本地下载。客户端代理协议不支持后换分块 curl。镜像遇到长范围超时，官方公开站遇到 HTTP/2 CANCEL。共完成 80 个范围后改用已核验的旧实验同 revision 缓存。 [官方站日志](evidence/flora-local-download-official.log) |
| 16:42 | `bash-2b78bde744964dbb`，本机 CPU | 两条实际介入的同源原 FLORA 官方窗口、拼图、时间元数据、约束编码。共 10 窗，每窗 64 帧、1152×288、11,147–11,172 token。处理器预检完成。 [输入帧和 token](evidence/flora-same-source-processor/calls.jsonl) |
| 16:42–16:58 | `bash-6120c38e8e484736`、`bash-50fb7525d57e4da5`、`bash-9ecae99681af47c7`、`bash-265f2b2735c64c8b`，本机 CPU | 归档弱监督、独立终局判定、因果时序网络和同折两类头组合。均完成。 [归档训练指纹](evidence/retrained-with-archive.sha256) · [组合](evidence/dino-separate-heads/summary.json) |
| 16:55:53 | `local-4090-qwen4b-canary-race3-3928924` / `bash-8ac41ccad9534ad0`，RTX 4090 | 真权重 224 次状态读回，三条两模式。32.7 秒，峰值 9.08 GB。头部 p50/p95 156.6/195.1 ms，三机位 212.4/250.0 ms。完成。 [回执](evidence/qwen4b-dev-canary/summary.json) · [逐包核验](evidence/qwen4b-dev-canary-packet-audit.json) |
| 16:56:25 | `bash-013857545c2f4ade`，单条 SSH 和 rsync | 原权重旧缓存只读传至本机，既有本地分片原位补齐。19:18 按暂停指令停止，最后进度 43,921,504,189 字节，rsync 显示 79%，现有分片原位保存。V-JEPA 下载在开始前取消。停后核验 8/11 个分片，42,719,016,893 字节匹配公开 LFS 哈希。 [原始传输账](evidence/flora-local-cache-transfer.log) · [续传状态](evidence/flora-download-paused.json) |
| 16:57:23 | `local-4090-qwen4b-dev-race3-1468542` / `bash-90aec05b49f74fb4`，RTX 4090 | Qwen 双模式分段，与 canary 合到完整 110 条。17:19 完成，共 8,288 次读回、21.45 分钟，峰值 9.08 GB。头部请求 p50/p95 147.2/302.8 ms，三机位 203.8/366.1 ms。 [作业](evidence/qwen4b-dev-full.log) · [逐批与指纹](evidence/qwen4b-dev-full/summary.json) · [逐包审计](evidence/qwen4b-full-packet-audit.json) |
| 17:19:04 | `local-4090-dino-dense-race3-1761292` / `bash-1272a95c0d7045f5`，RTX 4090 | 110 条固定头部，各采样同时编码全幅和中央裁剪。完成 28,214 点，10.67 分钟，峰值保留 658.5 MB，热请求 p50/p95 18.37/54.05 ms，帧到嵌入 p95 201.01 ms。 [实跑](evidence/dense-head-dev-runtime.json) · [逐包审计](evidence/dense-head-dev-packet-audit.json) |
| 17:34:33 | `local-4090-dino-frozen-r04-2473818` / `bash-2617ce49b2334966`，同一 4090 | 冻结后一次 R04 中性 54 条，17:40:42 退出 0。GPU 回放 5.03 分钟，峰值保留 658.5 MB，热请求 p50/p95 17.71/50.57 ms，14,055/14,055 嵌入点在终点加 25 步可用。完成两个风险通道加独立终局，配对的仅失撑版本和时钟哈希已交总控。 [冻结](frozen/dense-dual-v1/frozen.sha256) · [逐包](evidence/r04-frozen-packet-audit.json) · [输出指纹](evidence/r04-frozen-receipt.sha256) |
| 17:42 | `bash-3fc2df94db1f4a59`，本机 CPU | 冻结 DINOv2-L 的真实相机 query JPEG 接口烟测。21 帧，q50 未覆盖短威胁窗，失撑持久性需要更密输入。处理 p50/p95 659.2/994.4 ms。 [查询原图回执](evidence/live-query-rgb-cpu.json) |
| 17:53–18:04 | `bash-d00d734a469f412e`、`bash-902995274926484e`、`bash-58679ef5b8aa4a6d`，本机 CPU | 二十个轮换拟合和校准布局。串行时钟保留，四票一致得到 9/20、15/20、5/51。以四组互斥校准布局冻结四个读回，训练数据入口完成 110 条逐票烟测。 [留布局实跑](evidence/dino-rotation-consensus-serial/summary.json) · [顺序与分数核验](evidence/consensus-development-vote-clock-audit.json) · [固定模型](frozen/dense-consensus-v2/frozen.sha256) |
| 18:08–18:18 | `bash-211394593ecf4c5f`、`bash-36669bf08ce7467d`，本机 CPU | 原头图每两步的 564 维颜色连通域和光流，共 28,214 点。提取请求 p50/p95 为 11.34/50.12 ms，纯几何 p50/p95 3.79/10.54 ms。复用同一失撑头，纯几何和几何加 DINO 未改善整体开发结果。 [纯几何](evidence/rgb-geometry-threat/summary.json) · [几何融合](evidence/dino-and-geometry-threat/summary.json) · [DINO 象限](evidence/spatial-dino-threat/summary.json) |
| 18:10 | `bash-d4134067f019421e`，本机 CPU | 原版 FLORA 两同源输入再次验证完整的五窗、三机位、64 帧、11,147–11,172 token。新的每窗回执含原始 prompt 与完整时钟。 [处理器回执](evidence/flora-same-source-processor-v2/summary.json) |
| 18:20–18:23 | `bash-889c0fefa6db4d50`、`bash-9816a040d4ab4791`、`bash-a0514e3242254114`，本机 CPU | 密头部失撑加入弱归档、独立读各机位的晚融合、扫板和夹爪接触分别学习。 [归档失撑](evidence/dino-dense-temporal-archive/summary.json) · [晚融合](evidence/dino-late-wrist-fusion/summary.json) · [分机制](evidence/dino-mechanism-heads/summary.json) |

| 18:35:57 | `local-4090-dino-v1-remaining-3202969` / `bash-8407497525494335`，同一 4090 | 探针 18:35:31 明确释放后，按原冻结首版仅回放匿名剩余 100 校准和 116 留出。GPU 13.55 分钟、峰值保留 658.5 MB、热请求 p50/p95 13.85/20.67 ms。18:49 编码退出，18:52:03 合并、逐包复核、配对消融与哈希全部完成。18:52:11 交回 GPU 给 live-prefix。 [追加逐包](evidence/r05-r08-frozen-packet-audit.json) · [追加耗时分解](evidence/r05-r08-delay-components.json) · [全体核验](evidence/full-panel-frozen-independent-check.json) · [合并哈希](evidence/full-panel-frozen-receipt.sha256) |

| 18:59:34 | `bash-14a84b1c9a084b22`，CPU | 总控同意用两批已逐包核验的中性特征跑先前锁定的四票模型。CPU PyTorch 两线程和 BLAS 一线程。19:01:54 两批输出、94,143 组逐票核验及合并结束。 [合并回执](evidence/full-panel-frozen-v2-cached-receipt.json) · [逐点配对](evidence/v1-v2-paired-observation-audit.json) |

视觉首阶段退出后 17:51 复核本机 GPU0 只有图形进程，释放回执已发探针和总控。探针明确归还后仅运行第二批正式预测，随后设备交给 live-prefix。视觉复用低优先级公网权重缓存，所有视觉 GPU 作业均在本机跑，共享 Slurm 用于中央仿真。
