# 交接总文档（2026-11-02）

> 这份文档汇总 2026-10-31 ~ 11-02 的工作：数据生产、科学实验、故障与教训、运维规则。
> 最后更新：11-02 10:30（最终数字待 15:00 交付时更新）

---

## 一、最终交付物

### 1. DAgger 数据集 `dataset_v1`

| 项目 | 值 |
|---|---|
| 路径 | `/mnt/public/hhx/Sim/v2/dagger_v1/dataset_v1/` |
| 大小 | **15.68 GB**（截至 09:38；最终预计 ~17 GB） |
| episode 数 | **1217**（train 626 / neg 558 / broken 33） |
| 格式 | 每 episode: `meta.json` (42 字段) + `states.npz` + `actions.npz` + `cam_{head,left_wrist,right_wrist}.mp4` |
| 关键不变量 | **dataset 层：`n_frames == suffix_steps`**（1 帧 = 1 步）；**raw 层：`frames == steps+1`** 且 3 路相等 |
| 独立验证 | 随机 10 条 arm4 抽检，3 路视频帧数 **10/10 精确匹配**（见 `DATA_QA_20261102.md`） |

**每任务构成**（train = arm3 + arm4）：

| task | 专家 | arm3 | arm4 | neg | broken |
|---|---|---|---|---|---|
| fold_clothes | WallX | 100 | 130 | 282 | 24 |
| pour_liquid_into_cup | WallX | 1 | 11 | 35 | 0 |
| stack_bowls | VPP2 | 64+ | 122 | ~9 | 7（补跑中） |
| put_bottles_into_dustbin | VPP2 | 24+ | 72 | ~27 | 1 |
| make_kong | VPP2 | 1+ | 32+ | ~33 | 1 |
| build_tower | VPP2 | 11+ | 44+ | ~16 | 0 |

**数据契约（重要的安全设计）**：
- `span=suffix`：**只有后缀动作进训练**
- **npz 里没有 `prefix_action_*`** —— π0.5 的坏动作**绝不可能被误当成专家动作训练**
- `prefix_state_*` (30, 6) 保留，仅作上下文

### 2. 偏移实验（科学结果）

文档：`OFFSET_EXPERIMENT_RESULT.md`（v4，含 4 次修正历史）

**核心结论**：
1. **`post10`（晚 10 步）在 fold / VPP2 上都明显最差（35% / 45%）** —— 唯一鲁棒结论
2. **窗口形状高度依赖专家**：VPP2 左侧平坦（宽肩）/ WallX fold 峰值在 pre10-at，pre20 掉到 50%
3. **专家 a1 成功率越低，人标的 t\* 越偏晚**（mk 25%、pour 33% → 两者人标都是最差的点）
4. **窗口是统计性质**：62 条跑满 4 偏移的 rollout 中 **32 条（52%）非单调**
   → **这解释了触发器天花板低**（human 1.000 vs 最好方法 0.808）

### 3. v2 标注协议修正（`PROTOCOL_V2.md`）

| 任务类型 | 例子 | 建议 |
|---|---|---|
| 窗口宽（时机无信息量） | stack_bowls | 只标"疑似"，不标时机 |
| 强专家+明确失败时刻 | fold_clothes、build_tower | **完整标注**（强调"别标晚"） |
| 极窄且浅 | make_kong | 不让人标，固定 T=0.05L |
| 弱专家 | pour | 不标时机，固定早接管 |

→ **标注量可从 240 条降到 40-60 条**

---

## 二、今晚（11-01 22:00 → 11-02）遇到的 5 个静默故障

**共同点：故障不会自己出现在产格统计里，必须主动度量。**

| # | 故障 | 表现 | 根因 | 对策 |
|---|---|---|---|---|
| 1 | **Isaac 静默死锁** | 进程活着、CPU 121-221%、日志停在 `env.reset→render`、**不落格** | GPU 显存耗尽（9 sim 挤 8 卡，free 剩 26/52MB） | GPU free 守卫（<12G 拒绝启动） |
| 2 | **UnStableError 风暴** | 85% 的格在场景生成阶段 abort，**不写 episode.json** | 并发过高（8 sim）→ 场景 settle 超时 | 降并发 8→6；`cell_abort.jsonl` 日志 |
| 3 | **槽位漂移** | 8 个槽里少 1 个，不报错 | node2 无 monitor 托管 | 槽位摘要（每轮打印 `slots: mk 2 / bt 2 / …`） |
| 4 | **度量盲区** | "attempts/h" 分母里没有 abort 的格 | 只有成功的格写 json | `CELLABORT` 日志 + `worker_uptime_s` |
| 5 | **ffmpeg 编码死锁** | cells 1.5h 不落盘，无报错 | CPU 争用，ffmpeg 静默卡住 | `VIDEO_FINALIZE_TIMEOUT=120` + 标 `video_failed` |

### 还有一个"我们自己造成的"数据损坏
**6. kill 正在录制的 worker → 截断视频**（stack 7 条 broken 就是这么来的）
→ 对策：**所有 kill 改两阶段**（SIGTERM → 跑完当前格 → 90s 后才 SIGKILL）

---

## 三、建立的运维规则（OPS_NOTES）

1. **8 clients = 2/A100-server 封顶**（mk 6023 / bt 6024 / stack 6025 / putb 6026 各 2）
2. **GPU free < 12G 不启动新 worker**（`SKIP` 日志必须写，区分"资源不够"vs"卡住了"）
3. **守卫默认 log-only**：任何自动处置（kill/迁移）必须三段式 —— 先 log → 再降级 → 最后才 kill
   （一个会误杀的守卫比没有守卫更糟）
4. **多变量故障要分开**：实验（A/B）证明"降并发"和"重启"哪个起作用
5. **任何 >1G 的删除先报 Lead**（删除不可逆，今晚出过媒体缺失→broken）
6. **口径纪律**：
   - 统计必须注明 source（`farm_sync` 有 7 个源，同一 traj 可能被同步到多个 → **必须 traj_md5 跨源去重**）
   - 分类必须互斥（一个样本只能落一个桶）
   - 聚合前必须检查每格 n（n=1 的格子会抬高结论）
   - 字段名必须自解释（`n_train` vs `n_arm4_only` 混淆过一次）
7. **决策指标是 `cost per success`**（不是成功率）：
   `cost per arm4 = 总 wall / 成功数`；a1 vs b3 按这个选

---

## 四、关键教训（工程）

1. **"配置了" ≠ "生效了"** —— 增量导出会跳过已导出的 broken 样本（媒体修好后不会自动重导）
2. **"进程活着" ≠ "在干活"** —— 必须看**产出速率**，不是进程数/CPU
3. **"显存够" ≠ "卡能用"** —— gpu5 是 CUDA bad-state 卡（torch 探针都过，Isaac 渲染层失败）
4. **"能分配张量" ≠ "能渲染"** —— Isaac 层坏卡只能从 Isaac 日志发现
5. **Isaac 的 GPU 健康日志是节点级的**，不能按 GPU 归因（按 GPU 归因只能靠进程退出/失败）
6. **长时间运行的自动化必须有清单**：今晚 3 次"僵尸自动化"（autoupdate 停了 / pool 降级 / node1 farm 自愈一直在跑）
7. **实验任务会悄悄吃掉主线产能**：offset 启动时以为"用空闲 slot"，实际挤掉了 DAgger 6.5 小时

---

## 五、待办 / 如何继续

### 今天剩余
```
12:45  VPP2 arm4 收尾
13:00  wallx_fix（38 格，救回 10-12 条 fold）
14:45  wallx_fix 报表
15:00  ★ 最终交付快照
```

### 未完成的事（明后天）
1. **arm3 补齐**：VPP2 四任务 arm3 只有 stack 64 / putb 24 / bt 11 / mk 1（目标 ~100/任务）
2. **arm4 补齐**：bt 44/141、mk 32/150 距离目标较远（受 b3 成本和 abort 限制）
3. **v2 标注**：等用户有空（协议已按偏移实验修正，标注量 40-60 条）
4. **node2 monitor**：已写好，等 Isaac 守卫改成"进程退出信号"后部署
5. **TCR 评估**（trigger-conditioned recoverability）：设计未跑
6. **Auto-t\***（从专家分歧度自动推断接管点）：设计未跑

### 如何重启生产
```bash
# node1（VPP2）
ssh -p 43905 root@guangdong-b-is.cloud.infini-ai.com
# monitor: n1_expert_monitor.py（含 GPU free 守卫 / 槽位摘要 / 周期回收）
# node2: n2_dagger_worker.sh × 5（无 monitor，需手动 supervisor）

# wallx
# phase_wallx_fix.sh（8s 错峰 + a1-only + VIDEO_FINALIZE_TIMEOUT=120）
```

### 重要文档索引
| 文档 | 内容 |
|---|---|
| `dataset_v1/DELIVERY.md` | 数据集交付说明（每任务统计、配比实验建议、已知缺陷） |
| `OFFSET_EXPERIMENT_RESULT.md` | 偏移实验 v4（含 4 次修正历史） |
| `DATA_QA_20261102.md` | **Lead 独立验证**（帧数 10/10、schema、instruction） |
| `PROTOCOL_V2.md` | v2 标注协议（含偏移实验引出的修正） |
| `MORNING_BRIEF.md` | 11-01 早间的完整成果汇报 |
| `triggers/OVERNIGHT_HANDOFF.md` | 逐小时运维记录（含所有决策与口径修正） |
| `local_farm/ARM1_ACCOUNTING.md` | arm1 四源去重统计 + 7 源定义 |

---

## 六、如何正确读这份数据的数字（重要）

### ① 三个口径数（交付文档 §1f，各自带时间戳）
```
train_files   磁盘上 arm3+arm4 的样本目录数
train_groups  train 层去近重复后的独立 (task, traj_md5, arm, T) 组数   ← **训练用这个**
all_groups    全层级（含 d2neg/broken）的独立组数                    ← **不是训练样本数**
```
> ⚠️ `all_groups` 不是训练样本数；训练请用 `train_groups`。
> 数字随生产持续增长，**必须连同时间戳一起读**。

### ② 为什么 `traj_md5` 不能单键去重
```
traj_md5 标识的是"源 rollout（seed）"，不是"样本"
同一个 seed 可以被：
  · 专家从头做（arm3, T=0）
  · 专家在 T=0.5L 接管（arm4）
  · 从不同来源重跑（vpp2 / vpp2_n2 / wallx / wallx_src2 …）
→ 同 md5 多条是**正常且有意保留**的
→ 去重必须用 (task, traj_md5, arm, T)  —— index 里已提供 dedupe_key / dedupe_group_id / preferred
→ 用 md5 单键去重会误删 ~31% 的训练数据（实测 691→467）
```

### ③ 速率怎么读
```
✗ 不要用"两次 dataset 快照的目录数差 ÷ 时间"  —— 导出是每 12 分钟批量，呈阶梯跳变
✓ 真实速率看 raw attempts/h 与 arm4 增量/h
实测（2026-11-02 稳定期）: raw ≈ 50 attempts/h；arm4 ≈ 10-14/h（成功率 ~45%）
```

### ④ broken 的三类（不要混为一谈）
```
no_media      完全没媒体（0 帧）           → 只能重录
truncated     视频帧数 < steps+1           → 只能重录
missing_cams  帧数正常但只有 1 路相机       → 已标 usable_2cam=true，主 train 不含
```

### ⑤ 两层视频判据（不要混用）
```
raw 层（attempt{N}_cam_*.mp4，完整 episode）: frames == steps + 1，且 3 路必须相等
dataset 层（exporter 裁剪+重采样后）        : n_frames == suffix_steps
```
