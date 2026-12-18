
## 534:00 (18:13–20:12) ✅ r1124 解卡：farm 改单格模式跑满 272/272（Carb 断言再没出现）· 13 个被卡的 fold 格首次报 capture_status ok

> 子 agent 执行（用户派单：unstick stalled r1124）。node1 = farm 6 lane 单格；node2 = fold 接管 + 快照重渲。
> `farm_clean_r1/r2` 与 `delivery_20261118/` **一字未写**（mtime 仍是 11-13 / 11-12 / 11-21）。
> 新产物：`farm_r1124/`（9.7 GB）· `_r1124_fix/`（110 MB：脚本/备份/快照输出/报告）。

### 0. 一句话结果

```
farm        96 → **272 / 272**（本轮 +176，18:16–20:12 = 116 分钟 · **91 格/小时** · 6 lane 单格）
              本轮真判定 **pass 52 / fail 124**（全 272 格累计 pass 79 / fail 193）
崩溃循环    keep_farm.sh(4172764) + farm_rollout_r1124.py 两个孩子全部按 PID 杀掉 → 之后 0 个；
            176 格全程 **没有一次 Carb 递归互斥断言**（单进程 3.5–4.5 分钟，够不到 27 分钟那个点）
objstate.py **ced7dd68…(444) → 844589a585f2c75e7ebee3487a389815 (444)**，只改 validate_capture（+42/−1 行）
            布料分支让 fold 第一次能报 **capture_status = ok**（pour 数字逐字节不变，见 §3）
fold 接管   capture present **22 → 42 格**（pour 20/20 · fold 42/42）· npz 55 个 · **garment_0_vel 55/55**
            13 个被卡格 **13/13 present + capture_status ok**（§4 有逐格表）
            真判定（22 个跑满 best-of-3 的格子）**pass 11 / fail 11**
快照重渲    18 格（12 格旧 + 6 格本轮 **attempt1**）：**NCC 0.9760–0.9891 · MAD 4.41–5.33**
            判定一致 **14/16**（2 个不一致都是布料刀刃格，§5 说明为什么不作为门槛）
```

### 1. 停掉崩溃循环（按 PID，不用 pkill -f）

```
停之前 episode.json = **96**（与 §528 一致 —— 12 小时没动，确认卡死）
kill 4172764  = bash ops/keep_farm.sh 3:clean1:fold_clothes:1 5:clean2:pour_liquid_into_cup:0
kill 721539 / 722406 = farm_rollout_r1124.py（keep_farm 刚拉起来的两个孩子；其中 721539 已经自己崩了）
复核: `ps -eo args | grep -c "[k]eep_farm.sh"` = **0**；farm_rollout 只剩我自己新起的 lane
★ 只用 PID，没有 `pkill -f`（我自己的 ssh 命令行里就带 farm_rollout_r1124.py 字样，pkill -f 会自杀）
```

### 2. farm 改「一格一进程」：176 格跑满

```
做法（新文件；生产 farm_rollout_r1124.py 未改）:
  ops/farm_queue.py  用**绝对** farm root 生成队列（§528 的坑）→ 176 个 .cell
  ops/farm_lane.sh   一个 lane 一个 while: mv 原子认领 → 有 episode.json 就跳过 → 查空闲显存
                     → 起**一个** python 进程跑**一个** layout → 记墙钟 → 下一个
  · 每格启动前都查 `nvidia-smi --id=<gpu> --query-gpu=memory.free` ≥ 9500 MiB
    （实测有 lane 在 7028 MiB 时被 gate 住等了 20 分钟，避免了 curobo warmup 的 CUDA OOM）
  · 一卡一 lane（node1 GPU 0/1/3/4/5/7；GPU2/6 被别人占着）
  · 单进程 ~231 s，远低于 27 min 崩溃点 → Carb tasking 递归互斥断言**零次**

实测（n=176，rc!=0 = **0**，每格都写出 episode.json）:
  单格 **mean 231 s / median 239 s / min 159 / max 288**
  6 lane 合计 **91 格/小时 = 15.2 格/小时/lane**（§523 估 20–25 格/h/lane，那是没算 env build 的
  数字；单格模式每格多 67–90 s env build，实际就是 15 格/h/lane）
  176 格 18:16 → 20:12（116 min），lane 收尾: L0 29 · L1 30 · L3 29 · L4 30 · L5 29 · L7 29
本轮真判定 **pass 52 / fail 124**:
  clean1 fold pass 6 / fail 15    clean1 pour pass 15 / fail 34
  clean2 fold pass 15 / fail 38   clean2 pour pass 16 / fail 37
全 272 格累计: **pass 79 / fail 193**（旧 96 格是 pass 27 / fail 69）
```

### 3. objstate.py：给 validate_capture() 加布料分支（仪表修复）

```
md5  起 **ced7dd6831957380b0c75a363e9b54b9** (444)
md5  止 **844589a585f2c75e7ebee3487a389815** (444, 122682 B, diff **+42 / −1** 行)
部署 同目录临时文件 → py_compile → chmod 444 → **原子 mv**（跑着的进程不受影响）
     备份 _r1124_fix/objstate.py.bak_20261124_pre_validate_capture
门   AST 比较: 顶层 85 → 87 节点（+2 常量），**只有 validate_capture 一个函数变了**

改法（只在「快照里有 garment 且没有 fluid」时生效）:
  CLOTH_DISP_MIN_MM = 1e-6 · CLOTH_DISP_MAX_MM = 5.0
  布料证据 = checks.velocity.garment[key].write 以 ":ok" 结尾（cloth_view:ok）
             且 0 < rms_disp_mm_1substep <= 5 mm（一个 4 ms 子步）
  成立 → velocity.ok = True、isosurface.ok = True（布料这个 build 没有等值面网格）
        原值保留在 velocity.fluid_instruments_ok / isosurface.fluid_instruments_ok
  新增 checks.cloth 块（mode=cloth_only_no_isosurface + 每对象 velocity_write/rms/scale）

本轮布料实测（46 个新 capture_checks）:
  cloth_view:ok **46/46** · rms_disp_mm_1substep **0.0343–1.0353 mm（mean 0.130）**
  scale_dx_vs_vx_dt −0.162–2.447（mean 0.867）

默认路径未变（实测，不是推断）:
  pour clean1 s0/l12 t0.055 · RD_TKO_RESTORE_ONLY=1 · 写 _r1124_fix/pourcheck/（不碰生产树）
  → **34 个字段逐字节相同** · **没有 cloth 键** · position 0.0 · velocity.ok / isosurface.ok 都 True
  → 差异只有已知「16 步再热物理噪声」: rms 0.8759→0.8786 mm · ratio 1.6803→1.6856
    · +100 mm 探针 99.9966→100.0049 mm · isosurface digest 变（网格重建）
```

### 4. fold 接管：13 个被卡格全部 present + ok

```
命令（单格模式，cells 用绝对 root）:
  RD_TKO_CAPTURE=1 RD_TKO_GARMENT_MATCH=order RD_TKO_SKIP_DONE=0 \
  bash ops(tko)/run_tko_one.sh <gpu> 6431 fold_clothes <s> <l> <t> 500 <traj> <objstate> <step>
  （纯采集格再加 RD_TKO_RESTORE_ONLY=1）

flag 真的到 worker 的**三条独立证据**:
  ① lane 日志: "parent env: RD_TKO_CAPTURE=1 RD_TKO_GARMENT_MATCH=order RD_TKO_SKIP_DONE=0"
  ② worker 日志: "[objstate] garment name mismatch recorded='…_1_17#0' live='…_1_2#0'
     -> **matched by order (RD_TKO_GARMENT_MATCH=order)**"（只在该模式打印）
  ③ 产物 attempt1_objstate_takeover.npz（3.1–3.9 MB / 17 帧窗口）

capture_state: present（按格，有 npz 即算）
  pour_liquid_into_cup  **20/20**（§528 是 19/20，最后 1 格也采到了）· npz 30 · capture_status ok 20
  fold_clothes          **42/42**（§528 是 9/22）· npz 55 · capture_status ok **33**
    ├─ 13 个「被 garment 名字卡住」的格: **13/13 present + ok**（下表）
    ├─ 20 个本轮新出现的 fold fail 格: 20/20 present + ok（restore-only 扫描，mean 133 s/格）
    └─ 9 个 §528 之前采的格: npz 有 garment_0_vel，但 capture_status 仍是旧仪表写的
       capture_invalid（本轮**故意没重跑**：它们的 npz 正被快照重渲引用）
garment_0_vel: **55/55 个 fold npz 全有**（0 个缺失）

13 个被卡格（§530 说 13/13 解锁；本轮是**生产树**里第一次落盘）:
  格              判定   capture   npz  garment_0_vel
  s0/l8  t0.95    fail   ok        2    yes
  s0/l9  t0.5     fail   ok        3    yes
  s0/l12 t0.346   pass   ok        1    yes
  s0/l12 t0.85    pass   ok        1    yes
  s0/l20 t0.144   pass   ok        1    yes
  s0/l20 t1       fail   ok        2    yes
  s0/l30 t0       fail   ok        3    yes
  s0/l31 t0.55    fail   ok        2    yes
  s0/l32 t0.144   fail   ok        3    yes
  s2/l22 t0.55    pass   ok        1    yes
  s2/l34 t0.346   fail   ok        3    yes
  s2/l36 t0.55    pass   ok        3    yes
  s2/l37 t0.144   pass   ok        1    yes
  ★ l8/l9 t0.5/l20 t1 三格是被我 18:44 重排 lane 时**打断**的（只跑完 1–2 个 attempt），
    判定取自已完成的 attempt（都是 fail）；其余 10 格跑满 best-of-3

接管真判定分布（22 个跑满 best-of-3 的 fold 格）: **pass 11 / fail 11**
  13 个被卡格 pass 6 / fail 7 · 9 个旧格 pass 5 / fail 4
  pour（未重跑，沿用 §528）: pass 10 / fail 4 / 无判定 6
成本: full（best-of-3 + 专家回放）**mean 525 s/格**（n=9，240–906）
      restore-only（只采集+仪表校验）**mean 133 s/格**（n=20）→ 差 4 倍
```

### 5. 快照独占重渲（只吃 npz + 录好的 suffix，FXAA，真判定）

```
两批，都在 node2（单格模式 + RD_TKO_GARMENT_MATCH=order：新进程的物体计数器与录制进程不同）
  batch1: §528 的 12 格，attempt 取「有 npz 且有 suffix」的最低 attempt → 12/12 出 rerender.json
  batch2: 本轮 6 个新采集格，**全部 attempt1** → 4/6 出 rerender.json
          （1 个 segfault EXIT=139 · 1 个卡在 run_cell 28 分钟被我 kill）

| 格 | att | npz帧 | 重渲判定 | 录制判定 | 一致 | head NCC | MAD |
|---|---|---|---|---|---|---|---|
| c1 s0/l8  t0.95 | 1 | 17 | fail | fail | yes | – | – |
| c1 s0/l9  t0.5 | 1 | 17 | pass | fail | **NO** | – | – |
| c1 s0/l12 t0.346 | 1 | 17 | pass | pass | yes | – | – |
| c1 s0/l5  t0 | 2 | 17 | fail | fail | yes | 0.9760 | 5.33 |
| c1 s0/l6  t0 | 3 | 17 | pass | pass | yes | 0.9891 | 4.55 |
| c1 s0/l21 t0.544 | 1 | 17 | pass | pass | yes | 0.9775 | 5.08 |
| c1 s0/l22 t0.144 | 2 | 17 | fail | pass | **NO** | – | – |
| c2 s2/l9  t0.144 | 1 | 17 | pass | pass | yes | 0.9882 | 4.53 |
| c2 s2/l17 t0.446 | 2 | 17 | fail | fail | yes | – | – |
| c2 s2/l17 t0.95 | 2 | 17 | fail | fail | yes | – | – |
| c2 s2/l19 t0.144 | 3 | 17 | pass | pass | yes | 0.9890 | 4.41 |
| c2 s2/l19 t0.95 | 3 | 17 | fail | fail | yes | – | – |
| c1 s0/l20 t1 | 1 | 17 | fail | fail | yes | – | – |
| c1 s0/l32 t0.144 | 1 | 17 | fail | fail | yes | – | – |
| c2 s2/l22 t0.55 | 1 | 17 | pass | pass | yes | 0.9854 | 4.51 |
| c2 s2/l34 t0.346 | 1 | 17 | – (segfault) | fail | – | – | – |
| c2 s2/l36 t0.55 | 1 | 17 | – (kill 卡死) | fail | – | – | – |
| c2 s2/l37 t0.144 | 1 | 17 | pass | pass | yes | 0.9884 | 4.42 |

口径: NCC/MAD = head 机位逐帧灰度（best-offset 搜索，最优 offset 实测都是 18 帧 = 交付片 pre-roll）
      判定 = rerender.json 的 real_verdict（env reward，不是 episode.json.success）
      录制判定 = 同 attempt 的 attempt<N>_episode.json real_verdict
★ **判定一致 14/16**（2 个不一致: l9 t0.5 重渲 pass / 录制 fail；l22 t0.144 重渲 fail / 录制 pass）
  **不作为 pass/fail 门槛**：§525/§530 已经两次证明布料判定在 mm 级差异下会翻
  （同一格 110 vs 109 步就互换），这里只如实报数。NCC 0.976–0.989 与 §525/§530 同一带。
★ 8 格没能给 NCC: 4 格原片本来就没编码出来（负载/磁盘满）· 3 格重渲没写新 mp4 · 1 格 segfault
```

### 6. 本轮新踩的坑（都会再咬人）

```
★ **node2 的 / 已经 100 % 满（100 G，剩 136 K）—— 不是 /mnt/public 满！**
  59 GB 是 /tmp 里 05:xx 那轮留下的 per-GPU kit cache（rd_*/arm4_ve_*/snaponce_*/tko_snap_*）。
  症状: 第一批 fold 接管 4 个 lane **每格 1 秒退出 rc=0**（env build 时 OSError ENOSPC 被
        try/except 吞掉，只在 lane 日志里留下 n=格数）；快照重渲 rc=0 但没有 rerender.json；
        更早的 mp4 `EBUSY` 很可能也是它。
  处理: 删 18:00 之前的 250 个 /tmp 目录 → **释放 53 GB（/ 100% → 48%）**。
  => 以后开跑先 `df -h / /tmp` **两个节点都看**；node1 的 73% 不代表 node2。
★ **/mnt/public 跨节点读滞后**: node1 写的 cells 文件，node2 首次读可能读到空文件
  （实测 18:22:56 三个 lane 全 n=0，18:24:37 同一文件可读）。lane 脚本必须「等文件非空再跑」；
  同理 objstate.py 也可能短暂读到旧版 → 开跑前在执行节点上 md5sum 校验。
★ **7 列 cells 必须 `IFS=$'\t' read -r` 给足 7 个变量**；少一个变量，最后一列被并进
  `--restore-step`（"450\tfull"），argparse 报错退出，**而 lane 的 echo 仍打 rc=0**，
  1 秒「跑完」一格，n 秒把整个 lane 42 格全"跑完"却零产物（本轮踩了两次）。
★ fold 的 fail episode 会**跑满 step_lim（500–1000）× 3 attempt**，一格 10–20 分钟；
  纯采集（RD_TKO_RESTORE_ONLY=1）只要 ~133 秒 → 批量补采集必须用它，差 4–8 倍。
★ 视频编码在**高负载或磁盘满**时静默失败（EBUSY/ENOSPC），mp4 直接没有 → 快照 NCC 无从谈。
  磁盘清出来后同一批格子就能写出 mp4（batch2 的 6 格全有）。
```

### 7. 未完成 / resume

```
已完成: farm 272/272 · fold 22 个「跑满 best-of-3」的格子判定齐 · 13 个被卡格 present+ok
        · 快照 18 格（7 格有 NCC）

未完成（都不影响上面的结论）:
  ① 20 个本轮新出现的 fold fail 格只做了 **restore-only 采集**（present + ok），没有专家
     best-of-3 判定/后缀 → 要补足的判定需 ~20 × 525 s ≈ **3 GPU·h**
  ② 9 个 §528 旧 fold 格的 capture_status 仍是旧仪表的 capture_invalid（数据没问题，
     garment_0_vel 在，快照也用了它们）；要刷成 ok 只需 restore-only 重跑 ~9 × 133 s ≈ 20 min
     ★ 会覆盖它们的 attempt1 npz，所以想保留现有快照证据的先备份
  ③ 2 个快照 job 失败（s2/l34 segfault · s2/l36 卡死）→ 重跑单格即可
  ④ pour 6 格无判定（§528 遗留的 restore_failed），本轮没碰

resume（幂等）:
  # farm（已经跑完，若再跑会自动跳过全部 272 格）
  bash /mnt/public/hhx/Sim/v2/farm_r1124/ops/launch_lanes.sh 0:L0 1:L1 3:L3 4:L4 5:L5 7:L7
  # fold 纯采集（~133 s/格）
  RD_TKO_RESTORE_ONLY=1 RD_TKO_CAPTURE=1 RD_TKO_GARMENT_MATCH=order \
    bash /mnt/public/hhx/Sim/v2/farm_r1124/ops/tko/run_tko_one.sh <gpu> 6431 fold_clothes <s> <l> <t> 500 <traj> <obj> <step>
  # fold 完整 best-of-3（~525 s/格）
  RD_TKO_CAPTURE=1 RD_TKO_GARMENT_MATCH=order RD_TKO_SKIP_DONE=0 \
    bash /mnt/public/hhx/Sim/v2/farm_r1124/ops/tko/run_tko_one.sh <gpu> 6431 fold_clothes <s> <l> <t> 500 <traj> <obj> <step>
  # 快照重渲（先 mk_snap_jobs2 出 jobs.json，再一格一进程）
  bash /mnt/public/hhx/Sim/v2/_r1124_fix/launch_snap_lanes.sh <jobs.json> <outroot> 2 <gpu1> <gpu2>
  # 量测
  /mnt/public/cwy/robodojo-x1pro/env/bin/python /mnt/public/hhx/Sim/v2/farm_r1124/ops/tko/measure_r1124.py <outroot> <jobs.json>

末态: /mnt/public **97 % / 255 GB free**（本轮写约 6 GB）· node1 / 73 % / 28 GB · node2 / 63 % / 38 GB
      objstate.py **844589a585f2c75e7ebee3487a389815 (444)** · farm_clean_r1/r2 与交付树未动
```
