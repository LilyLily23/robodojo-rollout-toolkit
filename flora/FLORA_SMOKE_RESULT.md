# FLORA Rewarder 在 A100 上的部署 + 小样本验证报告

> 执行时间：2026-11-02 21:13 → 23:40（约 2.5 小时）
> 机器：`ssh -p 41275 root@113.56.214.18`（8× A100-SXM4-80GB，驱动 550.163.01 / CUDA 12.4）
> 结论：**环境跑通，dense reward 输出可用，且在我们自己的仿真视频上给出了有意义的结果**（详见第 ④ 节）

---

## ① 环境（已就绪，可直接复用）

```
代码      /root/flora_work/Flora                     (commit 129a2ad, github 直连可用)
venv      /root/flora_work/flora-venv                (Python 3.12.3)
权重      /mnt/public/_flora_scratch/flora_cache/hub/models--nvidia--Flora-Rewarder/snapshots/031299e46e...
wheel 仓  /mnt/public/_flora_scratch/wheels/{,cu12/}  (cu129 全套，离线可装)
脚本      /root/flora_work/run_smoke3.sh             (可直接跑，见下)
```

实测版本（**和 requirements.txt 默认装出来的不一样**）：

| 组件 | 版本 | 说明 |
|---|---|---|
| torch | **2.11.0+cu129** | 默认装的是 cu130，驱动 12.4 跑不了 |
| vllm | **0.24.0+cu129** | 来自 `wheels.vllm.ai/0.24.0/cu129/` |
| torchvision / torchaudio | 0.26.0+cu129 / 2.11.0+cu129 | 必须同 cu129 构建 |
| transformers | 5.8.1 | requirements 原样 |
| flashinfer-python / cubin | 0.6.12 | JIT 编译需要 nvcc |
| av / decord / qwen-vl-utils | 19.0.2 / 0.6.0 / 0.0.14 | |

### 三个必踩的坑（都已解决，复现时照着做）

1. **驱动 550 / CUDA 12.4 → 所有 cu13 wheel 直接失败**
   `RuntimeError: The NVIDIA driver on your system is too old (found version 12040)`
   → 必须用 **cu129** 构建。`wheels.vllm.ai/0.24.0/` 下只有 `cu129/ cu130/ cpu/`，**没有 cu128**。

2. **pip 装 nvidia-cu12 依赖会 hang**（pypi.org 只有 4 KB/s；aliyun 走 pip 会卡死，但 curl 直连同文件有 8.6 MB/s）
   → 用脚本 `fetch_nvidia_wheels.py` 从 aliyun 镜像 curl 29 个 wheel，再 `pip install --no-index --no-deps`。
   → 且必须 `--no-deps`：torch 要 `cuda-bindings<13`，flashinfer 的 `cuda-tile[tileiras]` 要 `>=13`，**pip 解析器无解**。

3. **flashinfer JIT 找不到 nvcc**
   `RuntimeError: Could not find nvcc and default cuda_home='/usr/local/cuda' doesn't exist`
   → 容器里没有 CUDA toolkit，但 `/mnt/public/conda/envs/self_forcing` 有完整的 nvcc 12.9.86，指过去即可，
   还要补 `LIBRARY_PATH`（因为它没有 lib64），否则 `ld: cannot find -lcudart`：
   ```bash
   export CUDA_HOME=/mnt/public/conda/envs/self_forcing
   export PATH=$CUDA_HOME/bin:$PATH
   export LIBRARY_PATH=$CUDA_HOME/lib:$CUDA_HOME/lib/stubs
   export CPATH=$CUDA_HOME/targets/x86_64-linux/include:$CUDA_HOME/include
   ```
4. （附带）HF 下载必须 `HF_HUB_DISABLE_XET=1`，否则走 Xet 协议 `cas-server.xethub.hf.co` 401。

### 复现命令

```bash
CUDA_VISIBLE_DEVICES=4 CVD=4 UTIL=0.78 /root/flora_work/run_smoke3.sh
# 内部等价于：
python -m rewarder.batch_utils.dense_reward --model <本地snapshot> \
  --jobs jobs.jsonl --output dense.jsonl --gpu-memory-utilization 0.78 \
  --max-model-len 16384 --frame-scores
```

⚠️ **`/opt/aeon/container` 是只读挂载**（`/dev/sda4 ... (ro)`，`remount,rw` 报 write-protected），
df 显示 362G 但一个字节都写不进去。所有东西都在 `/mnt/public/_flora_scratch`（60G），**没有写 hhx/Sim**。

---

## ② 权重下载

| 项 | 值 |
|---|---|
| repo | `nvidia/Flora-Rewarder`（39 files，11 个 safetensors shard） |
| 实测大小 | **51.8 GB**（README 说 56GB 是含 captioner 的量级） |
| 耗时 | **41 分 08 秒**（2474.8 s） |
| 平均速度 | **21 MB/s**（峰值 ~30 MB/s） |
| 端点 | `HF_ENDPOINT=https://hf-mirror.com`，`HF_HUB_DISABLE_XET=1` |
| 路径 | `/mnt/public/_flora_scratch/flora_cache/hub/models--nvidia--Flora-Rewarder/snapshots/031299e46e452fc0cedb4e0975eb9fa95fc37783` |

中途 ~10 次 `429 Rate limited`，hf_hub 自动退避，未失败。

---

## ③ Smoke test：**跑通了**

- **没有 OOM**：单卡 A100 80G，`--gpu-memory-utilization 0.78`（62.4G），实测占用 **71.8G/82G**（vLLM 按总量算）
- 权重加载 51.75 GiB / 11 shards ≈ 70 s（GPFS 上 ~2 s/shard）
- 首次 torch.compile 51 s + flashinfer/triton JIT 若干分钟；**有 cache 后启动 ~110 s**
- **单条耗时：~4.8 s / 16s clip**（13 clips / 58 s，不含启动）
  - 20.4s episode（3 clips）≈ 14 s；11.5s（2 clips）≈ 10 s；32.6s（4 clips）≈ 19 s
- 三路视图顺序按 README 用 **left_wrist, head, right_wrist** → collage 1152×288
- 窗口切分符合预期：20.4s→3 clips，11.5s→2 clips，32.6s→4 clips

### 输出 JSON（`fc_sel2_l25` 完整样例，`frame_scores` 数组已省略）

```json
{"id": "fc_sel2_l25", "task": "Fold the clothes neatly.", "fps": 25.0, "num_frames": 288,
 "duration_s": 11.52, "worst_score": 1, "mean_score": 2.2847,
 "fraction": {"failure": 0.3576, "suboptimal": 0.0, "normal": 0.6424},
 "segments": [
   {"start_frame": 0,   "end_frame": 100, "start_s": 0.0, "end_s": 4.0,  "score": 3, "label": "normal",  "rationale": null},
   {"start_frame": 100, "end_frame": 203, "start_s": 4.0, "end_s": 8.12, "score": 1, "label": "failure",
    "rationale": "the right hand did not grasp the white cloth"},
   {"start_frame": 203, "end_frame": 288, "start_s": 8.12, "end_s": 11.52, "score": 3, "label": "normal", "rationale": null}],
 "per_second": [3,3,3,3,1,1,1,1,3,3,3,3],
 "clips": [
   {"start_s": 0.0, "end_s": 11.48, "quality": "33333333333311111111133333333333",
    "regions": [
      {"first_group": 1,  "last_group": 12, "score": 3, "label": "normal",  "start_s": 0.0,  "end_s": 3.64, "rationale": null},
      {"first_group": 13, "last_group": 21, "score": 1, "label": "failure", "start_s": 4.12, "end_s": 8.12,
       "rationale": "the right hand did not grasp the white cloth"},
      {"first_group": 22, "last_group": 32, "score": 3, "label": "normal",  "start_s": 8.62, "end_s": 11.48, "rationale": null}],
    "valid": true,
    "output": "Worst: 1\nQuality:\n33333333333311111111133333333333\nRationales:\n13-21 the right hand did not grasp the white cloth"},
   {"start_s": 0.0, "end_s": 11.48, "quality": "33333333311111111333333333333333",
    "regions": [...], "valid": true,
    "output": "Worst: 1\nQuality:\n33333333311111111333333333333333\nRationales:\n10-17 the right hand was not able to grasp the right sleeve of the white cloth"}],
 "invalid_clips": 0, "frame_scores": [3,3, ...]}
```

字段含义：`segments` 是拼接后的连续区间（带 rationale），`per_second` 是每秒中点取值（**给 interval_eval 用最方便**），
`clips[].output` 是模型原始回答，`fraction` 是三档时间占比，`frame_scores` 是逐帧档位。

### 档位分布（5 条 episode，2188 帧）

| 档位 | 帧数 | 占比 |
|---|---|---|
| 1 = failure | 944 | **43.1%** |
| 2 = suboptimal | 78 | **3.6%** |
| 3 = normal | 1166 | **53.3%** |

分 episode 看差异极大（失败集 36%–81% failure，成功集 0%–3%），所以**全局比例没有意义，必须分集合看**。

---

## ④ 与我们人工标注的定性对比（3 失败 + 2 成功）

> 人工标注 t 是 25fps 下的帧号，这里换算成秒；每条形如 (S 秒, N 秒)

| episode | 人工 | FLORA failure 区间 | 定性 |
|---|---|---|---|
| fold_clothes/selector0/layout52 (20.4s) | S@5.1, N@7.8 | **3.9 → 20.4**（81%） | 起点比 S 早 1.2s、比 N 早 3.9s；之后**再没回到 normal** |
| fold_clothes/selector2/layout25 (11.5s) | S@4.6, N@7.4 | **4.0 → 8.1**（36%） | **几乎严丝合缝**：把 S 和 N 同时框住，前后误差 0.6–0.7s |
| stack_bowls/selector2/layout48 (32.6s) | S@7.0, N@13.8 | **4.9 → 16.9**（51%），另 28.3→32.6 | 区间覆盖 S 与 N；起点比 S 早 2.1s、比 N 早 8.9s |
| stack_bowls/selector1/layout36 (11.2s) | success，无标注 | 无 failure；3.2–5.3 有 20% suboptimal | 假阳性轻微 |
| fold_clothes/selector2/layout48 (11.8s) | success，无标注 | 仅最后 1 帧 (11.8s) | 基本干净 |

**能说的（只陈述观察，不下结论）：**

1. **语义方向是对的**：3 条失败 episode 的 1 档**全部覆盖**了人工的 S 和 N 时刻；2 条成功 episode 的 1 档占比 0% / 3.4%。
   → 至少在当前 5 条样本上，**1 档的有无能分开成功/失败**。
2. **时间分辨率是"区间"不是"时刻"**：模型给的是 onset + 持续段，onset 普遍比人工 N **早 1–9 秒**，
   比人工 S 早 1–2 秒（1 条更晚）。它更像"从这里开始这局已经废了"，而不是"这一刻必须接管"。
   → 对我们的 N 语义（必须接管）是**提前量**，方向有利；但当阈值用时要考虑这 1–4s 的系统性提前。
3. **2 档（suboptimal）几乎不出现**（3.6%），模型倾向于直接判 1。这和论文说的"约 11% 正常步被误判 failure"方向一致，
   但在我们数据上更激进（fc_l52 一条 81% 都是 1，且不再恢复）。
4. **rationale 是具体、可用的**：`"the right hand did not grasp the white cloth"`、
   `"the right hand dropped the white bowl to the surface as it has poor grip"` —— 不是套话。
5. **域差存在但没崩**：仿真 ARX x5 双臂 + 三路视图，模型能正常识别"没抓住/掉了"这类事件。

**明显的问题（必须记住）：**
- 拼接处有 2 帧级的 2/3 抖动（sb_l48 的 20.8–23.2s），来自 clip 重叠区的逐帧最近邻分配，`segments` 会被切碎；
  用之前建议做 3–5 帧中值滤波或直接只用 `per_second`。
- 同一视频多 clip 的 anchor 有重复（11.5s 视频生成 2 个几乎相同的窗口，20.4s 生成 3 个），
  短 episode 会浪费算力，可以按 `--tail-trim` / 窗口长度自己裁。

---

## ⑤ 阻塞点 / 可疑现象汇总

| # | 现象 | 状态 |
|---|---|---|
| 1 | `/opt/aeon/container` 只读（设备级 write-protected） | **未解决**，改用 `/mnt/public/_flora_scratch`（60G） |
| 2 | 驱动 550 / CUDA 12.4 vs requirements 的 cu13 wheel | 已解决（cu129 全套） |
| 3 | pip 从 pypi/aliyun 装 nvidia wheel 会 hang | 已解决（curl + `--no-index --no-deps`） |
| 4 | flashinfer JIT 缺 nvcc / libcudart | 已解决（借 conda env 的 nvcc 12.9 + LIBRARY_PATH） |
| 5 | HF Xet 协议 401 | 已解决（`HF_HUB_DISABLE_XET=1`） |
| 6 | `/mnt/public` 实际是 **GPFS**（vLLM 日志自报） | 只影响加载速度（2s/shard），可接受 |
| 7 | 1 档占比过高（单条 81%） | **待评估**，需要更多样本才能判断是"域差"还是"这条确实全程废" |
| 8 | 短 episode 窗口重复 | 待优化（不影响正确性） |

**资源占用（已全部释放）**：GPU4 已回到 15.7G（原本就是别人的 15.7G），
GPU0/1/2/3/5/6/7 全程未动，6023–6026 四个专家服务未受影响。

---

## 建议的下一步

1. **扩到 20–30 条**（10 失败 + 10 成功），把 `per_second` 直接喂给 `interval_eval.py`，
   算 S/N 的命中率 / 提前量分布 —— 现在只有 5 条，**不能下结论**。
2. 加 **3–5 帧中值滤波** 再取 onset，看看能否消掉拼接抖动。
3. 如果 1 档仍然过判，试 **把 `--tail-trim` 调大**（少看未来）或对 `quality` 做滑动窗口多数投票。
4. 单卡 4.8 s/clip → 240 条 × (2–4) clips ≈ 40–80 分钟/卡；**多卡并行（GPU1/2/4）可以 3 倍速**，
   但每卡要独立进程（`--tensor-parallel-size 1`），不能共享一个 vLLM 实例。
