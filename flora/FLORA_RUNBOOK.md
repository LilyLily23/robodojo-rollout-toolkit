# FLORA Rewarder 部署 Runbook（A100 + 老驱动，已跑通）

> 实测环境：A100-SXM4-80GB × 8 · 驱动 550.163.01（CUDA 12.4）· Python 3.12.3
> 2026-11-02 跑通并开始推理

---

## 0. 一句话总结

**驱动 550 只能跑 cu12x。requirements.txt 默认给 cu13，必须显式换 cu129 全家桶，
且 nvidia-* 依赖要 curl 直下 + `--no-index --no-deps` 安装。**

---

## 1. 环境

```bash
cd /mnt/public/_flora_scratch          # 注意: 这其实是 GPFS，不是本地盘
git clone https://github.com/NVIDIA/Flora.git
python3.12 -m venv flora-venv
source flora-venv/bin/activate

# 环境变量（都必须）
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=/mnt/public/_flora_scratch/flora_cache
export FLORA_MODEL_CACHE=/mnt/public/_flora_scratch/flora_cache
export HF_HUB_DISABLE_XET=1            # ★ 不设会 401 (cas-server.xethub.hf.co)
```

---

## 2. 装依赖（4 个坑）

### 坑 1：驱动太老 → 必须 cu129
```bash
# A100 驱动 550.163.01 = CUDA 12.4 上限
# torch 2.11.0 默认是 cu13 → vLLM 报 "NVIDIA driver on your system is too old (found version 12040)"
pip install "vllm==0.24.0+cu129" \
  --extra-index-url https://wheels.vllm.ai/0.24.0/cu129/ \
  --extra-index-url https://download.pytorch.org/whl/cu129
pip install "torch==2.11.0+cu129" "torchvision==0.26.0+cu129" "torchaudio==2.11.0+cu129" \
  --extra-index-url https://download.pytorch.org/whl/cu129
```
**注意**：`wheels.vllm.ai/0.24.0/` 下只有 **cu129 / cu130 / cpu**，没有 cu128。

### 坑 2：torchvision 不同构建 → ABI 不匹配（很隐蔽）
```
如果 torch 是 cu129 但 torchvision 是别的构建:
  RuntimeError: operator torchvision::nms does not exist
→ 三个必须同时 cu129
```

### 坑 3：nvidia-* 依赖 pip 会卡死
```
pypi 现在 4KB/s；aliyun 的 pip 连接会 hang
修法: curl 直连 aliyun 镜像（实测 8.6MB/s）把 29 个 wheel 抓到本地
     再 pip install --no-index --no-deps <本地 wheel 目录>
```

### 坑 4：cuda-bindings 版本冲突
```
torch 依赖 cuda-bindings<13，但 flashinfer 依赖 cuda-tile -> cuda-bindings>=13
→ 必须 --no-deps 绕过（实测跑起来没影响）
```

---

## 3. 权重

```bash
python -c "from huggingface_hub import snapshot_download; \
  snapshot_download('nvidia/Flora-Rewarder')"
```
- **51.75 GiB**（README 说 56GB 是含 captioner 的量级）
- 41 分钟 / 21 MB/s（峰值 28-30），走 hf-mirror
- 偶发 429 限流，hf_hub 自动退避，不影响

---

## 4. 起推理

```bash
CUDA_VISIBLE_DEVICES=4 python -m rewarder.batch_utils.dense_reward \
  --model /mnt/public/_flora_scratch/flora_cache/hub/models--nvidia--Flora-Rewarder/snapshots/031299e46e... \
  --video <left_wrist.mp4> <head.mp4> <right_wrist.mp4> \
  --task "Stack the three bowls together." \
  --output dense.jsonl \
  --gpu-memory-utilization 0.78
```

**实测启动开销**：
```
权重加载 51.75 GiB / 11 shards ≈ 70s
torch.compile ≈ 34s
encoder cache 14336 tokens
GPU4 占用 71.8G / 82G
```

**视图顺序**（README 明确）：两路 `left,right`；三路 `left, center, right`
→ 我们是 head + 双腕 → 顺序 `left_wrist, head, right_wrist`

---

## 5. 磁盘记账

```
/mnt/public/_flora_scratch/  ≈ 57 GB（权重 51.75G + 视频 1.4G + 其他）
/（overlay）                  venv + 编译缓存 ~20G
→ 跑完可 rm -rf /mnt/public/_flora_scratch 一个目录删干净
```

---

## 6. 还没验证的

```
① 输出有没有区分度（全 normal / 全 failure = 域差灾难）
② 单条耗时
③ 和人工 S/N 的对应关系
→ 这三条是决定"能不能用"的关键，等 smoke 结果
```
