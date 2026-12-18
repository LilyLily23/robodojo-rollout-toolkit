# FLORA 能否直接解决我们的 offline DAgger timing？—— 可行性分析

> 论文：[FLORA: An Open Model Suite for Scaling Robotics Data Engines](https://arxiv.org/abs/2610.31779)（NVIDIA GEAR, 2026-10-22）
> 代码：https://github.com/NVIDIA/Flora · 权重：https://huggingface.co/nvidia/Flora-Rewarder
> 结论：**可以直接用，而且比我们手工做的 12 个触发器更对口。**

---

## 1. 为什么它正好是我们要的东西

FLORA 的 **Flora-Rewarder**（27B，基于 Qwen3.5-27B）一套权重支持三种奖励，用 prompt 切换。
其中 **dense reward** 输出的正是我们的标注协议：

| FLORA dense 输出（每 0.5 秒一格） | 论文定义 | 我们的 v2 标注 |
|---|---|---|
| **1 = failure** | major task failure / unsafe / destructive / **loss of task viability** | **N（必须接管）** |
| **2 = suboptimal** | hesitant, inefficient, imprecise, locally incorrect, **but recoverable** | **S（疑似）** |
| **3 = normal** | appropriate, safe, reasonably efficient | 好区间 **G** |

**而且论文明确说这批标签是"回顾性"的**：
> "Labels are retrospective: later frames may reveal a mistake, but a later recovery does not improve an earlier step."
> "These retrospective annotations are intended for **offline labeling**."

→ 这和用户定的标注语义**完全一致**（N = 事后看"此时不接管必然失败"）。
→ 论文还说 "Dense scores look a few seconds past each moment, so use them for **offline labeling and filtering, not as an online signal**" —— 我们正是离线。

---

## 2. 它比我们现有 12 个触发器的优势

| | 我们现在的触发器 | FLORA dense reward |
|---|---|---|
| 类型 | 12 种手工启发式（action 统计 / STAC / PCA / ensemble …） | **学出来的 27B VLM**，在机器人视频上专项 post-train |
| 语义 | 只有标量分数，要自己定阈值 | **直接给 1/2/3 三档 + 每段的原因文字** |
| 输出 | 单一分数序列 | **failure / suboptimal / normal 逐 0.5s 序列** |
| 可解释 | 无 | **有 rationale**（"夹爪没夹住红色积木"） |
| 我们的成绩 | CV joint 最好 0.808 / 早期检测 0.567 | 论文 DenseRewardBench: failure recall **53.3%**（最好 baseline 11.7%，GPT-6 Astra **0%**） |

→ 如果它在我们的 RoboDojo 视频上 work，**我们那 12 个触发器基本可以退成 baseline**。

---

## 3. ⚠️ 必须知道的限制（论文自己报的）

```
① failure recall 只有 53.3% —— 漏掉接近一半的失败步
② 约 11% 的正常步被误判成 failure（假阳性代价）
③ 训练数据是"真机遥操 + 人类第一视角"，我们是"仿真 ARX x5 双臂" → **有域差**
④ 窗口几何: 16s 一段（64帧 @ 4fps），每 10s 起一个窗口，非末窗口丢掉最后 4s
   → 我们 Episode 长 16-42s → 每条 **2-4 个窗口**
⑤ 权重 56GB，首次跑要编译 GPU kernel（几分钟）
⑥ License: NVIDIA 研究许可，**非商用**（我们是研究，OK）
```

**③ 是最大的未知数** —— 仿真视频比真机"干净"，可能表现更好，也可能因为渲染风格差异而崩。**必须先小样本验证。**

---

## 4. 硬件与网络可行性（已实测）

```
A100 服务器: 8× A100-SXM4-80GB ✓（H100 80GB 验证过，A100 80GB 应该能跑）
  gpu1/gpu2/gpu4 各只用 15-17G → 剩余 ~64G，够 27B bf16（~54G）
  Python 3.12.3 ✓（要求 3.12）
  磁盘: / 只剩 44G ✗ → 用 /opt/aeon/container **362G 可用** ✓
  网络: huggingface.co **不通**（DNS 指向 Facebook IP）
        **hf-mirror.com 通** ✓ → 设 HF_ENDPOINT=https://hf-mirror.com
```

**推断成本估算**：
```
240 条 × 2-4 窗口 = 约 500-1000 次窗口推理
27B VLM + 64 帧 → 单窗口估计 5-15s（A100）
→ **1-4 小时**（单卡）；多卡并行可以更快
```

---

## 5. 落地计划

```
第 0 步（0.5h）: 在 A100 布环境
  clone NVIDIA/Flora, 建 venv, 装 torch 2.11+cu128 和 rewarder 依赖
  export HF_ENDPOINT=https://hf-mirror.com
  export HF_HOME=/opt/aeon/container/flora_cache  (FLORA_MODEL_CACHE 同理)
第 1 步（1-2h）: 下载 56GB 权重（走 mirror）
第 2 步（0.5h）: 小样本验证 —— 3 条已知的人工标注 episode
  用人工 S/N 当 ground truth，看 FLORA 的 1/2 位置对不对得上
  如果对不上 → **立刻停**，不要一路跑到 240
第 3 步（1-4h）: 全量 240 条跑 dense reward
第 4 步（0.5h）: 转换 → 用 interval_eval.py 按 A/B/C/E/D 分档打分
第 5 步: 和 12 个启发式触发器同台排名
```

**第 2 步是关键关卡**：如果 FLORA 在仿真 ARX 视频上完全不 work（比如全判 normal 或全判 failure），
那我们就不该继续投入，要如实汇报。**不要为了"用上这个模型"而硬凑结果。**

---

## 6. 和现有工作的关系

- 我们原来打算做的 **E2 区间式评测**（interval_eval.py）**完全复用** —— 只是把"12 个触发器的分数序列"换成"FLORA 的 dense 档位序列"
- 我们原来打算的 **E3（用 arm4 反推 doomed 起点）** 也还能做，作为 FLORA 的独立校验
- **E1（成功 S 后缀作正样本）** 与 FLORA 无关，继续独立做

---

## 7. 一个更大的可能性（如果 FLORA work）

如果 dense reward 在仿真上可用，那么：

```
现在的流程:  π0.5 失败 → 人工标 S/N（贵） → 训练触发器 → 部署
可能的流程:  π0.5 失败 → FLORA dense 打分（$0.72/小时视频） → 直接得到接管时刻
```
→ 人工标注变成"验证集"而不是"训练集"，标注量可以大幅下降
→ 这也正好回应用户说的"数据成本贵点就贵点，主要希望能用于有效的 vla1 训练方法测试"

**但这一切的前提是第 2 步验证通过。** 不通过就如实说不通过。
