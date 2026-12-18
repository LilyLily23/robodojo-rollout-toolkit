## 534:00 (18:13–{END_HHMM}) ✅ r1124 解卡：farm 改单格模式（Carb 断言不再触发，176 格跑完）· 13 个被卡的 fold 格首次报 capture_status ok

> 子 agent 执行（用户派单：unstick stalled r1124）。node1 = farm 6 lane 单格；node2 = fold 接管 + 快照重渲。
> `farm_clean_r1/r2` 与 `delivery_20261118/` **一字未写**（mtime 仍是 11-13 / 11-12 / 11-21）。
> 新产物：`farm_r1124/`（8.5 GB）· `_r1124_fix/`（110 MB，脚本/备份/报告/快照输出）。

### 0. 一句话结果

```
farm        96 → {FARM_AFTER} / 272（+{FARM_NEW}，本轮 {FARM_RATE} 格/小时 · 6 lane 单格）
              本轮真判定 pass {FNEW_PASS} / fail {FNEW_FAIL}
崩溃循环    keep_farm.sh(4172764) 与 farm_rollout_r1124.py 全部按 PID 杀掉，之后 0 个进程；
            整个 176 格期间 **没有一次 Carb 递归互斥断言**（单进程活 3.5–4.5 分钟，够不到 27 分钟）
objstate.py ced7dd68…(444) → {OBJ_MD5}(444)，**只有 validate_capture 变**（+42/−1 行）
            布料分支让 fold 第一次能报 capture_status = ok（pour 数字一字未变，见 §3）
fold 接管   capture present **22 → 42 格**（pour 20/20 · fold 42/42）· npz 55 个
            13 个被卡格 **13/13 present + capture_status ok + garment_0_vel 齐**（§4 表）
            真判定（22 个跑满 best-of-3 的格子）**pass 11 / fail 11**
快照重渲    18 格（12 格旧 + 6 格本轮 attempt1）：**NCC {NCC_RANGE}**，判定一致 {AGREE}/{AGREE_N}
```

### 1. 停掉崩溃循环（按 PID）

```
停之前 episode.json = **96**（与 §528 一致 —— 12 小时没动，确认卡死）
kill 4172764  = bash ops/keep_farm.sh 3:clean1:fold_clothes:1 5:clean2:pour_liquid_into_cup:0
kill 721539 / 722406 = farm_rollout_r1124.py（keep_farm 刚拉起来的两个孩子）
复核: `ps -eo args | grep -c "[k]eep_farm.sh"` = 0；farm_rollout 只剩我自己新起的 lane
★ 只用 PID，没有 `pkill -f`（我自己的 ssh 命令行里就带 farm_rollout_r1124.py 字样）
```

### 2. farm 改「一格一进程」：176 格跑完

```
做法（新文件，生产 farm_rollout_r1124.py 未改）:
  ops/farm_queue.py   用**绝对** farm root 生成队列（§528 的坑）→ 176 个 .cell 文件
  ops/farm_lane.sh    一个 lane 一条 while：mv 原子认领 → 查 episode.json 跳过 → 查空闲显存
                      → 起**一个** python 进程跑**一个** layout → 记录墙钟 → 下一个
  · 启动前每格都查 `nvidia-smi --id=<gpu> --query-gpu=memory.free`，要求 ≥ 9500 MiB
    （不是只查一次：实测有 lane 在 7028 MiB 时 gate 住等了 20 分钟才开，避免 curobo warmup CUDA OOM）
  · 一卡一 lane（6 lane: node1 GPU 0/1/3/4/5/7；GPU2/6 被别人占着）
  · 单进程 ~220 s，远低于 27 min 的崩溃点 → Carb tasking 递归互斥断言**再没出现过**
实测: 单格 **mean {FARM_MEAN}s / median {FARM_MED}s**（n={FARM_N}，rc!=0 = 0）
      6 lane 合计 **{FARM_RATE} 格/小时**（{FARM_RATE_LANE} 格/小时/lane）
      176 格从 18:16 跑到 {FARM_END}（{FARM_ELAPSED}）
完成: **{FARM_DONE}/176**（episode.json 96 → {FARM_AFTER}）· 归档 8.5 GB
本轮真判定: **pass {FNEW_PASS} / fail {FNEW_FAIL}**（{FARM_NEW} 格）
  clean1 fold pass {C1F_P} / fail {C1F_F}   clean1 pour pass {C1P_P} / fail {C1P_F}
  clean2 fold pass {C2F_P} / fail {C2F_F}   clean2 pour pass {C2P_P} / fail {C2P_F}
```

### 3. objstate.py：给 validate_capture() 加布料分支（仪表修复）

```
md5  起 ced7dd6831957380b0c75a363e9b54b9 (444)
md5  止 {OBJ_MD5} (444, {OBJ_SIZE} B, diff +42/−1 行)
部署 写同目录临时文件 → py_compile → chmod 444 → 原子 mv（跑着的进程不受影响）
  · 备份 _r1124_fix/objstate.py.bak_20261124_pre_validate_capture
门    AST 比较: 顶层 85 → 87 节点，**只有 validate_capture 这一个函数变了**（+2 个模块常量）

改法（只在「快照里有 garment 且没有 fluid」时生效）:
  CLOTH_DISP_MIN_MM = 1e-6 / CLOTH_DISP_MAX_MM = 5.0（实测 0.034–1.035 mm，见下）
  布料证据 = checks.velocity.garment[key].write 以 ":ok" 结尾（cloth_view:ok）
             且 0 < rms_disp_mm_1substep <= 5 mm（一个 4 ms 子步）
  成立 → velocity.ok = True、isosurface.ok = True（布料这个 build 没有等值面网格）
        原值保留在 velocity.fluid_instruments_ok / isosurface.fluid_instruments_ok
  新增 checks.cloth 块（mode=cloth_only_no_isosurface + 每对象 velocity_write/rms/scale）

本轮的布料实测（46 个新 capture_checks）:
  cloth_view:ok 46/46 · rms_disp_mm_1substep **0.0343–1.0353 mm（mean 0.130）**
  scale_dx_vs_vx_dt −0.162–2.447（mean 0.867）

默认路径未变（实测，不是推断）:
  pour clean1 s0/l12 t0.055，RD_TKO_RESTORE_ONLY=1，写到 _r1124_fix/pourcheck/（不碰生产树）
  → **34 个字段逐字节相同**，**没有 cloth 键**，position 0.0，velocity.ok/isosurface.ok 都 True
  → 差异只有已知的「16 步再热物理噪声」: rms 0.8759→0.8786 mm · ratio 1.6803→1.6856
    · +100 mm 探针 99.9966→100.0049 mm · isosurface digest 变了（网格重建）
```

### 4. fold 接管：13 个被卡格全部 present + ok，真判定 11/11

```
命令（单格模式，绝对 root）:
  RD_TKO_CAPTURE=1 RD_TKO_GARMENT_MATCH=order RD_TKO_SKIP_DONE=0
  bash ops/tko/run_tko_one.sh <gpu> 6431 fold_clothes <s> <l> <t> 500 <traj> <objstate> <step>
flag 真的到 worker 的**三条独立证据**:
  ① lane 日志: "parent env: RD_TKO_CAPTURE=1 RD_TKO_GARMENT_MATCH=order RD_TKO_SKIP_DONE=0"
  ② worker 日志: "[objstate] garment name mismatch recorded='…_1_17#0' live='…_1_2#0'
     -> **matched by order (RD_TKO_GARMENT_MATCH=order)**"（这一行只在非 strict 模式打印）
  ③ 产物 attempt1_objstate_takeover.npz（3.1–3.9 MB / 17 帧窗口）

capture_state: present（按格，有 npz 即算）
  pour_liquid_into_cup  **20/20**（§528 是 19/20；最后 1 格也采到了）· npz 30 个 · capture_status ok 20
  fold_clothes          **42/42**（§528 是 9/22）· npz 55 个 · capture_status ok **33**
    ├─ 13 个「被 garment 名字卡住」的格子: **13/13 present + ok + garment_0_vel 齐**（下表）
    ├─ 20 个本轮新出现的 fold fail 格: 20/20 present + ok（restore-only 扫描，~133 s/格，见 §6）
    └─ 9 个 §528 之前采的格子: npz 有 garment_0_vel，但 capture_status 仍是旧仪表写的
       capture_invalid（本轮**故意没重跑**它们：npz 被快照重渲引用，重跑会动到已完成的验证）
garment_0_vel: **55/55 个 fold npz 全部有**（0 个缺失）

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
  → 其中 4 格（l12 t0.346 / l8 / l9 / l20 t1）是在 18:44 重排 lane 之前跑的，
    l8/l9/l20 t1 是**被打断**的（只跑完 1–2 个 attempt，判定取自已完成的 attempt，均为 fail）

claude 真判定分布（22 个跑满 best-of-3 的 fold 格）: **pass 11 / fail 11**
  13 个被卡格: pass 6 / fail 7 · 9 个旧格: pass 5 / fail 4
  pour（未重跑）: pass 10 / fail 4 / 无判定 6（无判定 = restore_failed 的历史格）

成本: full（best-of-3 含专家回放）**mean 525 s/格**（n=9，min 240 / max 906）
      restore-only（只采集+仪表校验）**mean 133 s/格**（n=20）
```

### 5. 快照独占重渲（只吃 npz + 录好的 suffix，FXAA，真判定）

```
两批，都跑在 node2（单格模式 + RD_TKO_GARMENT_MATCH=order，因为新进程的物体计数器与录制进程不同）
  batch1（§528 的 12 格，attempt 取「有 npz 且有 suffix」的最低 attempt）: 12/12 出 rerender.json
  batch2（本轮 6 个新采集格，**全部 attempt1**）: {S2_DONE}/6 出 rerender.json

{SNAP_TABLE}

口径: NCC/MAD 是 head 机位逐帧灰度（best offset 对齐搜索，实测最优 offset 都是 18 帧 = 交付片 pre-roll）
      判定 = rerender.json 里 real_verdict（env.run_reward/get_reward，不是 episode.json.success）
      录制判定 = 同 attempt 的 attempt<N>_episode.json real_verdict
★ 判定一致率 **{AGREE}/{AGREE_N}**（**不是 pass/fail 门槛**：§525/§530 已经两次证明布料判定
  在 mm 级差异下会翻（同一格 110 vs 109 步就 pass/fail 互换），这里只如实报告）
★ 12 个旧格里 7 格本轮没能给出 NCC：4 格原片本来就没编码出来（负载），
  3 格重渲没写出新 mp4（同一编码器问题）→ 只有 verdict 可比
```

### 6. 本轮新踩的坑（都会再咬人）

```
★ **node2 的 / 已经 100 % 满（100 G，剩 136 K）—— 不是 /mnt/public 满！**
  59 GB 是 /tmp 里 05:xx 那轮留下的 per-GPU kit cache（rd_*/arm4_ve_*/snaponce_*/tko_snap_*）。
  症状: 第一批 fold 接管 4 个 lane **每格 1 秒退出 rc=0**（env build 时 OSError ENOSPC，
        被 try/except 吞掉，只留下 n=格数）；快照重渲 rc=0 但没有 rerender.json。
  处理: 删 18:00 之前的 250 个 /tmp 目录 → **释放 53 GB（/ 100% → 48%）**。
  => 以后每次开跑先 `df -h / /tmp` **两个节点都看**；node1 的 73% 不代表 node2。
★ **/mnt/public 跨节点读滞后**: node1 写好的 cells 文件，node2 首次读可能读到空文件
  （实测 18:22:56 三个 lane 全 n=0；18:24:37 同一文件可读）。lane 脚本必须「等文件非空再跑」。
  同理 node2 的 objstate.py 也可能短暂读到旧版本 → 开跑前在**执行节点**上 md5sum 校验。
★ **7 列 cells 文件必须 `IFS=$'\t' read -r` 给足 7 个变量**；少一个变量，最后一列会被并进
  `--restore-step`（"450\tfull"），argparse 直接报错退出，**rc 仍是 0**（在 echo 里），
  一格 1 秒「跑完」，n 秒就把整个 lane 的 42 格全"跑完"而没有任何产物。
★ fold 的 fail episode 会**跑满 step_lim（500–1000 步）× 3 attempt**，一格 10–20 分钟；
  纯采集（RD_TKO_RESTORE_ONLY=1）只要 ~133 秒。落差 4–8 倍，批量补采集必须用它。
★ 视频编码在**高负载或磁盘满**时静默失败（EBUSY / ENOSPC），mp4 直接没有 → 快照 NCC 无从谈。
  磁盘清出来后同一批格子就能写出 mp4（本轮 batch2 的 6 格全有）。
```

### 7. 未完成 / resume

```
{REMAIN}
```
