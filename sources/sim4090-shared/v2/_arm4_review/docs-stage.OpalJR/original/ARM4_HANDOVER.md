# arm4（接管数据）现状交接 —— 供审查用

> 生成 2026-11-21 10:15 (+08)。目标读者：要独立审查/纠正这套接管数据的外部 AI。
> **本文只写事实与位置，不写结论性辩护。所有数字都可复算。**

---

## 0. 一句话现状

**arm4 = 专家在接管点 T 接手的成功数据，620 格。**
其中 **409 格的视频已用新配方重新渲染并替换**（392 pass + 17 放宽规则 pass），
**209 格因 PhysX 层阻塞未能重渲、保留修复前视频并已打标**，**2 格 fail**。
物理/动作/成功判决**一行未改**；改的只有视频画面。

---

## 1. 服务器访问方式

| 机器 | SSH | GPU | 备注 |
|---|---|---|---|
| **本机** | 本机直连 | 1× 4090 48GB | 开发主机 |
| **node1** | `ssh -p 43605 root@guangdong-b-is.cloud.infini-ai.com` | 8× 4090 24GB | 共享机，卡常被租户抢 |
| **node1（备用端口）** | `ssh -p 42785 root@183.233.148.6` | 同上 | **2026-11-21 起 connection-refused，别用** |
| **node2** | `ssh -p 43905 root@guangdong-b-is.cloud.infini-ai.com` | 8× 4090 24GB | 共享机 |
| **A100** | `ssh -p 41275 root@113.56.214.18` | 8× A100 80GB | 推理/大模型 |

**文件系统关系（关键，容易搞错）**
```
node1 与 node2  **共享同一个 /mnt/public**（yrfs，7.0T，已用 96%）
A100 的 /mnt/public 是**另一块盘**（gpfs 50T，已用 100%，实余 ~418G）
本机**没有**挂载 /mnt/public —— 看共享卷必须 ssh
```
所以：**node1 和 node2 是同一份数据**；A100 需要单独同步；本机是第三份。

---

## 2. 材料位置

### 2.1 交付数据集（三份，内容一致，已互验 sha256）

```
本机   /media/star/Work/Sim/delivery_20261118/
node1  /mnt/public/hhx/Sim/delivery_20261118/
A100   /mnt/public/hhx/Sim/delivery_20261118/
```

**目录结构**
```
delivery_20261118/
  README.md            ← 数据集总说明（含 §9.0 重渲说明，必读）
  ARMS.md              ← 四臂定义（arm1/arm2/arm3/arm4）
  TAKEOVER.md          ← 接管点约定
  OBJSTATE.md          ← objstate 字段/加载/restore 说明
  E_RULES.md           ← E 点计算规则（4 条公式）
  SCHEMA.md            ← 数据 schema
  MANIFEST.tsv         ← 2034 条 episode 级清单
  takeover_cells.tsv   ← 1014 行接管队列（权威进度口径）
  camcheck.tsv         ← 120 个抽检格
  flora_web_v3.json    ← 2034 条记录（E 点 + FLORA 逐帧分）
  flora_raw_v3.jsonl   ← FLORA 原始完整输出（2034 行）
  flora_viewer.html    ← FLORA 打分查看器
  takeover_effect_v2.html ← ★ 接管效果查看器（三段式：原 rollout / FLORA 打分+E / 接管视频）
  md5sums.txt          ← 文档 md5（22 个）
  verify_node2.txt · verify_a100.txt
  scripts/             ← objstate.py · compute_E.py · verify_dataset.py · gen_manifest.py …
  data/
    farm_clean_r1/  1020 cell   arm1+arm2，pass clean1
    farm_clean_r2/  1020 cell   arm1+arm2，pass clean2
    arm4/
      wallx/   607 格
      vpp2/     13 格
      MANIFEST.tsv        620 行（policy/pass/task/selector/layout/t/switch_step/task_L/attempts/…）
      COUNTS.md           按 policy × task 计数
      DUPLICATES.tsv      34 行（同格多路线成功）
      CHECKSUMS.sha256    620 行（over 每格 meta.json）
      RERENDER.tsv        ★ 620 行，本次重渲的权威台账
```

**arm4 路径约定**
```
data/arm4/<wallx|vpp2>/<clean1|clean2>/<task>/selector<N>/layout<M>/t<T>/
   meta.json                     每格元数据（含 rerender 块）
   best_of_3.json                三次尝试的台账（success / attempts / outcomes）
   attempt<N>_cam_{head,left_wrist,right_wrist}_success.mp4   ← 当前生效的视频
   attempt<N>_suffix.npz         录好的 suffix 动作与状态（臂+夹爪，无物体位姿）
   attempt<N>_episode.json · attempt<N>_drift.json
   _old/                          ★ 重渲前的原始视频（只移动，从未删除）
```
> ⚠️ 加了 `clean1|clean2` 这一层**比原始需求多一层**：有 108 格两个 pass 都成功，
> 不加会互相覆盖。policy 仍是第一层，其余顺序（任务/selector/layout/t）符合要求。

### 2.2 重渲工具链与产出

```
node1 (与 node2 共享)  /mnt/public/hhx/Sim/v2/_rerender_stage/
  out/                 409 个重渲格的产出（<policy>/<pass>/<task>/selector<N>/layout<M>/t<T>/）
                       每格含 rerender.json（attempt/switch_step/success/final_score/
                       suffix_steps/gate/videos/npz/objstate/wall_s/utc）
  out_weak_recipe/     ★ 已作废的一轮（配方未真正生效，结果双稳态，不要用）
  batches/             manifest_all.json / _a / _b / _b1 / _b2 / _fold_remain / _pilot
                       （pour 的 145 格已从中摘除并备份 .bak_*）
  bin/rerender_arm4.py 重渲 driver（逐字照搬生产路径，只改三处）
  worker_rerender.sh   单格 worker
  supervise_rerender.sh / resume_rerender.sh   supervisor 与重启
  publish_rerender.py  ★ 发布脚本（--dry-run 默认，--apply 才改交付树）
  ghost_scan.py        box 指标 + gate（★ 只能用串行/随机访问模式）
  dfrac.py             参考相对指标 dFrac 的尺度基准
  audit_f0.py          串行重测 f0（因数次测量事故而写）
  cropcmp.py / montage.py  视觉证据
```

### 2.3 生产接管管线（未改动）

```
node1/2 共享  /mnt/public/hhx/Sim/v2/
  takeover_wallx/scripts/objstate.py   ★ **唯一的生产 objstate.py**
                                       四条线共用（node1 WallX / vpp2 / vpp2bt / node2 wallx）
                                       现 md5 d7fee87f（含全部修复 + 环境旋钮）
  takeover_restore/bin/takeover_restore.py      WallX driver
  takeover_vpp2/bin/takeover_restore_vpp2.py    VPP2 make_kong driver
  takeover_vpp2/bin/takeover_restore_bt.py      VPP2 build_tower driver
  takeover_wallx/takeover_wallx.py
  takeover_4090/out/<route>/                    全部接管原始产出（含 mp4）
```

### 2.4 历史决策与踩坑记录

```
本机  /media/star/Work/Sim/timing_value_rd/triggers/OVERNIGHT_HANDOFF.md
      append-only · 470+ 节 · **所有决策、实测数字、踩坑原因都在这里**
      搜关键词最快（ghost / warm / PhysX / shadowing / bistable / E_rule …）
本机  /media/star/Work/Sim/timing_value_rd/triggers/GHOST_CELLS.tsv
      171 行：交付原件的幽灵普查（cell / attempt_mp4 / ghost_px / band）
本机  /media/star/Work/Sim/ASSETS.md      四台机器资产清单
本机  /media/star/Work/Sim/_verify_arm4/evidence/   5 格的 before/after 帧对比图
```

---

## 3. 目前进度（RERENDER.tsv 口径，620 行）

### 3.1 总表

| gate | 格数 | 含义 |
|---|---:|---|
| `pass` | **392** | 新视频通过 box 指标 gate，已替换 |
| `pass_relaxed` | **17** | 放宽「不比原件差 >0.02」规则后补发 |
| `fail` | **2** | 见 §3.4 |
| `not_rerendered` | **209** | PhysX 层阻塞，保留修复前视频 |
| **合计** | **620** | |

### 3.2 按任务

| 任务 | pass | pass_relaxed | fail | not_rerendered | 交给 |
|---|---:|---:|---:|---:|---|
| build_tower | 160 | 6 | 0 | 0 | ✅ 全渲 |
| stack_bowls | 101 | 5 | 0 | 0 | ✅ 全渲 |
| make_kong | 17 | 0 | 0 | 0 | ✅ 全渲 |
| put_bottles_into_dustbin | 53 | 5 | 1 | 0 | ⚠️ 1 fail |
| fold_clothes | 61 | 1 | 1 | 64 | ⚠️ 1 fail + 64 未渲 |
| pour_liquid_into_cup | 0 | 0 | 0 | 145 | ❌ 全未渲 |

### 3.3 not_rerendered 的原因（**已更正**，2026-11-21 外部复核后）

**旧说法（不准确，勿再引用）**：曾把这些格归为「PhysX 阻塞」。这个归因**过度概括**了 ——
日志里存在 **14 次完整的倒液重放**，说明 pour 并非全部崩溃。

**准确的分层：**

| 层次 | 任务 | 格数 | 表现 |
|---|---|---:|---|
| **A. 画面内容不可信**（主因） | pour_liquid_into_cup | 141 | 重放能跑完、能判 success，但画面出现原片没有的积液 |
| A. 画面内容不可信（主因） | fold_clothes | 64 | 布料同样不可信 |
| B. PhysX 崩溃 | 两者都有部分 | — | `Scene state is corrupted` / `Particle system contact buffer overflow`（多发生在 GPU 显存分配失败之后） |

**A 类的根因（关键）：**

```
objstate 的设计是完整的 —— 采集侧与写入侧都覆盖布料与流体:
  _TYPE_ORDER = (rigid, dynamic, articulation, garment, geometry, fluid)
  objstate.restore_objstate() 有 garment 段(L862) 与 fluid 段(L902)
  生产路径 takeover_restore.py:378 也确实调用了 restore_objstate

缺口在 schema: **布料和流体只记录位置，不记录速度**
  rigid   : rigid_pos / rigid_quat / **rigid_linvel / rigid_angvel**        <- 有速度
  robot   : robot_arm_pos / **robot_arm_vel** / robot_grip_pos / **robot_grip_vel**  <- 有速度
  garment : garment_<i>_points + garment_root                                <- **无速度**
  fluid   : fluid_<i>_particles                                              <- **无速度**

=> 恢复后位置对、**速度为零**、PhysX 粒子求解器的内部状态也没有
=> 刚体与机器人动力学完全正确（故关节误差仅 ~0.00023 rad）
=> 但液体/布料的动力学从零速度重新起步 -> 重放发散 -> 出现原片没有的积液 / 形态错误
```

**实测佐证**（`out/n1/clean1/pour_liquid_into_cup/selector0/layout0/t0.1175/attempt1_episode.json`）：
```
restore_report.types.rigid  = {n: 2, restored: 2}
restore_report.types.fluid  = {'fluid/wuliangye/wuliangye_0_4#0': 'ok'}   <- 报告"成功"
restore_report.types.robot  = {left/right: arm_err_rad 0.0}
```
即 **fluid 恢复自报成功，画面仍然不对** —— 说明写进去的位置没有带来正确的后续动力学。

这些格保留的是**修复前带幽灵的视频**（`RERENDER.tsv` 里 `gate=not_rerendered` 明确标注）。
**保留原片是正确决定**：重渲画面里的液体/布料不是录制时的真实状态，比重渲前更不可信。

### 3.4 2 个 fail

| cell | 原因 |
|---|---|
| `fold_clothes` layout41 | restore 本身就失败（solo 重试 3/3 也失败）：`objstate restore incomplete for row 368: garment/Top_Long/Top_Long_4_2#0`。且可见性翻转对粒子布料是 no-op |
| `put_bottles_into_dustbin` layout44 | 无参考帧：farm 目录只有 `rollout_cam_head_success.mp4`，**没有 `*_fail.mp4`**，objstate 无像素 → dFrac 构造上未定义。替代测量: 旧 f17 box frac 0.0000 vs 新 f0 0.0000 |

---

## 4. 修的是什么问题（供审查判断是否解决）

### 4.1 现象
接管视频**开头 ~40 帧**，被 restore 传送走的物体以**半透明残影**画在它 **reset（传送前）的旧位姿**上，然后淡出。
用户原话：*"第一个长条明明放上去了，但是接管视频中还模糊地存在"*

### 4.2 实测结论（推翻过两个错误假设）
```
✗ 假设1「teleported_prims 漏 prim」→ 证伪
   逐 prim 消融：172 个 mesh prim 逐个隐藏，d_frac 全是 0.000
   restore_report.usd_render = {ok:8} 在 36/36 格成立
   USD pose − PhysX pose = 0.00000 m
✗ 假设2「warm-up 放错位置」→ 必要但不充分

✓ 真因：**只存在于 streaming 路径的时域渲染历史**
   warm_render_to_convergence()（render_for_capture）**完全不会老化它**
   （24 遍平台停在 12-15 灰阶）；**只有 env.get_obs() 会推进它**
   残留 = 一整幅冻结帧的均匀混合（α 图空间相关 .952-.985，逐像素比值恒 .72/.95）
   且 stream 单独用有 α≈0.27 地板 → **stream 不是杠杆**
```

### 4.3 有效配方
```
**3 帧可见性翻转 × 全部刚体 prim（all_rigid）+ 200~300 帧 stream warm**
  翻转用 MakeInvisible/MakeVisible —— **纯渲染属性，不是 SetActive，PhysX 完全不动**
  机制：整幅变化量足够大 → TAA 历史被**确定性**丢弃
  实测 5/5 格 dFrac → 0.0000；32 prim×3 帧把整个过程从"掷硬币"变成确定性
```

### 4.4 ★ 一个必须知道的陷阱（曾导致整轮白跑）
```
worker_rerender.sh 的 PYTHONPATH 把 _rerender_stage/scripts/objstate.py（旧件）
排在了 takeover_wallx/scripts/objstate.py（修好的）**前面**
→ 旧件遮蔽新件 → 所有 RD_TKO_* 环境旋钮**静默失效**
→ 日志看不出来（除非检查有无 scope/n_paths 字段）
→ 弱 flip 下结果是**双稳态**：同格同配置 dFrac ∈ {0.0008, 0.152, 0.348, 0.505, 0.756, 0.778}
  这制造了假的"干净→幽灵回归"，整轮结果作废重做

★ 审查时请特别注意：任何"修复没效果"的结论，先确认修复**真的被加载**
  （看日志字段，不要看文件 md5 是否存在）
```

### 4.5 另一个测量陷阱
```
4 路并行 ghost_scan **误解码** 13 个新片 f0（报 0.33-0.874，实际全 0.000）
伪装成"干净→幽灵回归"
→ 全部改用**串行随机访问 + 重试**重测（audit_f0.py），6/6 抽检一致
★ 审查时请用串行测量；并行扫描的结论不可信
```

---

## 5. 指标定义（复核时用这套，别用驱动自带的 gate）

```
dFrac = box_frac(新片 f0) − box_frac(参考 rollout 在对齐 switch step 的帧)

box:  cam_head · 通道均值 · bbox x240-420 y264-300 · frac(grey>150)
参考帧索引: frame = round(step · num_frames / steps_recorded) ≈ round(step · 1.02)
   （recorder 写 25 fps，但仿真循环是 24.51 Hz；实测 argmin 落在映射帧 +0…+4
     旧 index 在 switch 248-307 时早 5-8 帧）
空桌基线: 103-105 灰阶（判读时用）

pass 条件（三条同时满足）:
  ① dFrac ≤ 0.05
  ② 不比交付原件差 > 0.02        ← 这条在交付基线为负时会产生假阴性，见 pass_relaxed
  ③ clip_frames == suffix_steps

⚠️ rerender.json 里的 `gate` 块**不能用于发布**：
   它在 200 帧 stream warm **之前**读 obs_pixels（仍看得到幽灵），且用未对齐 index
```

---

## 6. 完整性证据（可自行复算）

```
本机:   sha256sum -c data/arm4/CHECKSUMS.sha256   → exit 0（620/620 OK）
node1:  同上 → 620/620 OK
A100:   同上 → 620/620 OK · md5sum -c md5sums.txt 全 OK

mp4 总数          3048
_old/ 里原始视频  1188（只移动，从未删除）
rerender 块       409（在 meta.json 里）
RERENDER.tsv      620 行

★ 本次重渲只改了视频文件；以下文件 **0 个被修改**（mtime 仍是 11-15/11-16）：
  best_of_3.json · attempt*_suffix.npz · attempt*_episode.json · attempt*_drift.json
★ 每个被替换的格都有 meta.json `rerender` 块，含:
  timestamp · objstate_md5 · recipe · clip_frames · clip_start_frame(=switch_frame)
  · dropped_rewarm_frames(17) · ghost_metric_f0_before/after · gate_pass
★ pass_relaxed 的 17 格出处**双写**（不涂改历史）:
  TSV: gate=pass_relaxed · reason=gate_rule_relaxed · note 保留 prior_verdict=regression + 旧 dFrac
  meta: gate_rule · gate_rule_text · prior_gate_verdict · prior_gate_reason · dfrac_remeasured
```

---

## 7. 已知副作用 / 需要审查者判断的点

```
① 片段长度 401 → 383 帧
   丢了开头 17 帧 re-warm 帧，让片段**从真正的 switch frame 开始**
   理由：re-warm 帧是 restore 方法的产物，不属于录制 episode；
        接管点规则是 switch_frame = max(0, E_frame − 25)，片段 frame0 == switch_frame 才是正确对齐
   ★ 若审查者认为应保留 401 帧，需要重新出片

② 63 个 fold 格日志是 {'prims':0, 'n_paths':0, 'reason':'no_teleported_prims'}
   → 可见性翻转对**粒子布料是 no-op**
   → 它们的 pass **只说明 stream-warm 让 box 指标对上参考**，
     **不能证明布料幽灵被真正修好**（README §9.0 已明写）

③ 205 格保留原片（141 pour + 64 fold），原因见 §3.3 更正版：
   **不是「PhysX 阻塞」，而是布料/流体只恢复位置、不恢复速度，动力学发散**
   只在 TSV 里打标，未做任何画面处理

④ pour 与 fold 的 PhysX 崩溃（145 + 64）是**独立问题**，本次未修
   若要修，方向：restore 后重建 scene / 降低粒子接触缓冲 / 分进程隔离

⑤ dFrac 只测 **cam_head 的 f0** 一个 box
   它是"幽灵是否还在"的必要条件，**不是画面质量的充分条件**
   若审查者认为需要更全面的判据（多相机 / 多帧 / 整帧 diff），请指出
```

---

## 8. 审查时建议的复算命令

```bash
# 1. 交付树完整性
cd /media/star/Work/Sim/delivery_20261118/data/arm4
sha256sum -c CHECKSUMS.sha256 --quiet; echo "exit=$?"

# 2. gate 分布
awk -F'\t' 'NR>1{print $5}' RERENDER.tsv | sort | uniq -c | sort -rn

# 3. 按任务看
awk -F'\t' 'NR>1{split($1,a,"/"); print a[3]"\t"$5}' RERENDER.tsv | sort | uniq -c

# 4. 抽一格看 before/after
ls data/arm4/wallx/clean1/build_tower/selector0/layout0/t0.292381/
ls data/arm4/wallx/clean1/build_tower/selector0/layout0/t0.292381/_old/
python3 -c "import json;print(json.load(open('.../meta.json'))['rerender'])"

# 5. 自己重算幽灵指标（串行！）
ssh -p 43605 root@guangdong-b-is.cloud.infini-ai.com
cd /mnt/public/hhx/Sim/v2/_rerender_stage && python3 dfrac.py --help
```

---

## 9. 一句话给审查者

**物理和动作数据从来没被这个问题影响过**（restore 8/8 误差 0、re-warm 漂移 1.4e-4 m、
suffix.npz 只存臂+夹爪无物体位姿、success 判决与渲染历史无关）。
**这次修的纯粹是视频画面**：409 格已换新片，209 格保留旧片并打标。
**请重点审 ①片段长度 401→383 是否可接受 ②dFrac 单点判据是否够 ③209 格如何处置 ④63 个 fold 格的 pass 是否算数。**

---

## 10. 【2026-11-21 更正】幽灵的真正解法是 FXAA，不是暖机

外部复核得到的关键结论，**推翻本文 §4.3 的"有效配方"作为最优解**（保留原文以供对照）：

```
**FXAA 没有时域历史；DLAA 有。**
残影的本质就是 TAA/DLAA 的**历史缓冲**在传送后仍持有旧内容。

暖机 + 可见性翻转（§4.3）= **对抗**时域历史
  -> 双稳态：同格同配置 dFrac 可在 .0008/.152/.348/.505/.756/.778 之间跳
FXAA = 机制上**不存在**这个历史
  -> **确定性**，不需要拧参数、不需要翻转
```

**"短暂切 FXAA 再回 DLAA"为什么失败**：切回 DLAA 等于重新开启时域累积，
历史缓冲从仍带陈旧内容的帧重新播种，切换那一刻也不会追溯性地使已存在的逐 prim 历史失效。
**必须全程 FXAA。**

**实测**（头相机 `x240:420, y264:300`，RGB 均值阈值 150，前 60 帧亮像素比例）：
```
layout0  旧片 56%  ->  短切换方案首帧 41.0%  ->  全程 FXAA **0%**
layout13 旧片(旧配方) 0.6269  ->  短切换方案首帧 44%  ->  全程 FXAA **0%**
```

**两个遗留问题需要处理：**
1. 原 farm rollout 是 **DLAA** 渲染，新接管片是 **FXAA** → AA 模式不同，边缘像素特性有差异
2. **生产接管管线若仍用 DLAA，未来新格还会出现幽灵** → 要么生产也切 FXAA，要么保留 §4.3 的翻转修复

---

## 11. 给上位 AI 的猜测：205 格的问题**可能只是加载/写入方式不对**

> 以下是我的猜测，未验证。请优先证伪。

`restore_report` 自报 `fluid: ok`、`rigid 2/2`、关节误差 0.0，但重放画面出现原片没有的积液。
这说明**写入调用没抛异常，但写进去的状态没有被后续物理步采用**。

我怀疑是 **`set_particle_positions()` 只改了渲染/缓冲侧的粒子位置，没有同步到物理求解器**，
或者求解器在下一步用自己的内部（速度/邻域/接触）状态重新推进，于是零速度起步 → 液体乱流。

**建议按这个顺序查（每条都可证伪）：**

1. **接口层**：`FluidObject` 除了 `set_particle_positions` 还有没有对应的
   `set_particle_velocities` / `set_velocities` / `apply_particle_state`？
   如果只有位置接口，那"无速度"就确认是能力缺口而不是调用错误。

2. **一步一致性实验（最有力的判据）**：
   在 restore 后立刻取粒子位置 `P0`（应与 objstate 第 k 行逐点相等）；
   然后**只步进 1 个物理步**再取 `P1`；
   再与 objstate 第 `k+1` 行的记录 `P1_ref` 比较。
   - 若 `P0 == P_ref` 但 `P1` 与 `P1_ref` 差得远 → **恢复正确、动力学错**（确认是无速度/求解器状态问题）
   - 若 `P0 != P_ref` → **加载本身就错了**（可能是 `particle_step_index` 取错行、
     或 `index["fluid"][j]` 顺序与记录不一致 —— 注意 garment 分支会校验 `_ik != key` 并回退按名查找，
     **fluid 分支没有这个校验**，多个流体或顺序变化时会把粒子写进错的对象）

3. **`fluid_step_idx` / `particle_every`**：
   `fk = particle_step_index(data, step)` 是取最近帧。若某格 `particle_every > 1`，
   `Kp != K`，恢复用的是近似行 → 液面本来就不准。逐格检查 `Kp == K` 是否成立。

4. **渲染源 vs 物理源**：
   布料段有注释说明"在这个 CPU 后端布料**是从 USD points 属性渲染**的，
   所以写 points 能复现 rollout 帧"（canary: strong-diff 0.09% vs replay 2.60%）。
   **流体的渲染是否也从粒子缓冲读？还是从求解器读？**
   如果渲染读的是 A、物理用的是 B，而 `set_particle_positions` 只写 A，
   那就完全解释了"画面里多出积液"——**看到的是错的物理状态**。

5. **对照实验**：同一格，restore 后**不重放任何动作**，直接连续采集 30 帧，
   与原片同区间的帧对比。若静止时液体就已经不对 → 问题在恢复；若静止对、一动就错 → 问题在动力学。

**如果上述任何一条指向"加载方式错误"（尤其第 2、4 条），那么这 205 格是可救的**，
而且比现在更快：不需要重跑策略，只需要修正 restore 的流体/布料写入方式再重渲。
