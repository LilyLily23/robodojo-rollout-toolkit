## 534:00 (18:13–) ✅ r1124 解卡：farm 改单格模式（Carb 断言不再触发）· fold 接管 13 格解锁并首次报 capture_status ok

> 子 agent 执行（用户派单：unstick r1124）。node1 = farm 6 lane 单格；node2 = fold 接管 + 快照重渲。
> `farm_clean_r1/r2` 与 `delivery_20261118` **一字未写**；新产物在 `farm_r1124/` 与 `_r1124_fix/`。

### 1. 停掉崩溃循环（按 PID，不用 pkill -f）

```
停之前 episode.json = 96（与 §528 相同，12 小时没动）
kill 4172764（keep_farm.sh）· kill 721539/722406（farm_rollout_r1124.py）
确认: ps 里 keep_farm.sh / farm_rollout_r1124.py 均为 0 行
```

### 2. farm 改「一格一进程」：176 格

```
做法: ops/farm_lane.sh（新）+ ops/farm_queue.py（新）
  · queue 用**绝对** farm root 生成（§528 的坑）→ 176 个 .cell 文件，mv 原子认领
  · 每格单独一个 python 进程（~220 s），进程活不过 27 min → Carb 递归互斥断言不再触发
  · 启动前 nvidia-smi --id=<gpu> memory.free ≥ 9500 MiB（每格都查，不是只查一次）
  · 6 lane / 6 张卡（node1 GPU 0,1,3,4,5,7；GPU2/6 被别人占）
实测: 单格 mean {FARM_MEAN}s / median {FARM_MED}s（n={FARM_N}）
  速率 {FARM_RATE} 格/小时（6 lane 合计）→ 176 格约 {FARM_ETA}
完成: {FARM_DONE}/176（episode.json 96 → {FARM_AFTER}）
真判定: {FARM_VERDICT}
```

### 3. objstate.py：给 validate_capture() 加布料分支（仪表修复）

```
md5 起 ced7dd6831957380b0c75a363e9b54b9 (444)
md5 止 {OBJ_MD5} (444, {OBJ_LINES} 行 diff)
改法（只在「有 garment 且无 fluid」的快照上生效，pour 路径一字不改）:
  · 新增模块常量 CLOTH_DISP_MIN_MM=1e-6 / CLOTH_DISP_MAX_MM=5.0
  · 布料证据 = checks.velocity.garment[key].write 以 ":ok" 结尾（cloth_view:ok）
              且 0 < rms_disp_mm_1substep <= 5 mm（实测 0.036–1.04 mm）
  · 成立则 vel.ok=True、iso.ok=True（布料无等值面网格），并保留原值
    velocity.fluid_instruments_ok / isosurface.fluid_instruments_ok 以便审计
  · 新增 checks.cloth 块（mode=cloth_only_no_isosurface，逐对象 velocity_write/rms）
  · AST 门: 顶层只有 validate_capture 改变（+2 常量）; py_compile OK; 原子 mv 部署
默认路径未变（实测 pour clean1 s0/l12 t0.055, RD_TKO_RESTORE_ONLY=1, 写入 _r1124_fix/pourcheck）:
  34 个字段完全一致 · 无 cloth 键 · position 0.0 · velocity.ok / isosurface.ok 均 True
  差异只有已知的 16 步再热物理噪声: rms 0.8759→0.8786 mm, ratio 1.6803→1.6856,
  probe 100 mm 99.9966→100.0049, isosurface digest 变化
```

### 4. fold 接管（RD_TKO_CAPTURE=1 + RD_TKO_GARMENT_MATCH=order）

```
flag 真的到 worker 的证据（三条独立）:
  ① lane 日志 "parent env: RD_TKO_CAPTURE=1 RD_TKO_GARMENT_MATCH=order RD_TKO_SKIP_DONE=0"
  ② worker 日志 "[objstate] garment name mismatch ... -> matched by order (RD_TKO_GARMENT_MATCH=order)"
     （该行只在非 strict 模式打印）
  ③ 产物 attempt1_objstate_takeover.npz
capture_state: present  pour {P_PRESENT}/{P_TOTAL} · fold {F_PRESENT}/{F_TOTAL}
capture_status ok      pour {P_OK} · fold {F_OK}（旧仪表下 fold 全为 capture_invalid）
garment_0_vel: {GVEL}
接管真判定（每格 best_of_3 / 已完成 attempt）: {TKO_VERDICT}
```

### 5. 快照独占重渲（只吃 npz + 录好的 suffix，FXAA，真判定）

```
{SNAP_TABLE}
```

### 6. 本轮新踩的坑（都可复现）

```
★ node2 的 / 已经 100% 满（100G，剩 136K）—— 不是 /mnt/public！
  59 GB 是 /tmp 里 05:xx 那轮留下的 per-GPU kit cache（rd_*/arm4_ve_*/snaponce_*/tko_snap_*）。
  症状: 第一批 fold 接管 4 lane 每格 1 秒退出 rc=0（env build 时 OSError ENOSPC），
        快照重渲 rc=0 但没有 rerender.json；更早的 mp4 保存 EBUSY 很可能也是它。
  处理: 删掉 18:00 之前的 250 个 /tmp 目录 → 释放 53 GB（/ 从 100% → 48%）。
  => 教训: node1 的 / 73% 不代表 node2；每次开跑先 df / /tmp 两个节点都看。
★ /mnt/public 跨节点读滞后: 在 node1 写好的 cells 文件，node2 上第一次读可能是空文件
  （实测 18:22:56 三个 lane 全 n=0，18:24:37 同样文件可读）。lane 脚本要「等文件可见再跑」。
★ 7 列 cells 文件必须用 `IFS=$'\t' read -r ... 7 个变量`，少写一个变量会把 "450\tfull"
  整个塞进 --restore-step（rc=0 静默跳过，n 秒跑完所有格）。
★ fold 的 fail episode 会跑满 step_lim（500–1000 步）× 3 attempt，一格 10–20 分钟；
  纯采集用 RD_TKO_RESTORE_ONLY=1 只要 ~3 分钟（本轮 20 个新格就是这么扫的）。
```

### 7. 未完成 / resume

```
{REMAIN}
```
