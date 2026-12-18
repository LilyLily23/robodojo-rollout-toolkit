# WallX 线 —— 过夜交接（2026-10-30 22:40 by wallx-ops）

## TL;DR（今晚结论）
1. **make_kong 跨专家对照（本晚核心实验）**：同一批 π0.5 失败 seed，`selector2`，L=600，attempt1-only：
   - **WallX t0（无接管，专家自己做）= 0/4（l0/l1/l2/l3 全 FAIL，600 step 跑满，554-821s）**
   - VPP2 t0 = 6/6（Lead/ponr-study 数据）→ **WallX 在 make_kong 的裸能力远弱于 VPP2**。
   - takeover 格（WallX）：`l0 t0=FAIL, l0 t0.02=FAIL(1200步), l0 t0.05=**SUCCESS**(364步), l0 t0.1=**SUCCESS**(365步)`
   - 对照 VPP2 同 seed：`l0 t0.02=SUCCESS, l0 t0.05=FAIL, l0 t0.1=FAIL` → **交叉反转（n=1）**。
   - **结论状态：从"决定性"降级为"单 seed 交叉反转，尚不能归因"**（Lead 已确认撤回强结论）。
2. **M7（首 chunk 状态敏感度，我的公式）**：
   - WallX l0 t0.05 vs t0：**L 0.00054 / R 0.00090**；WallX l0 t0.1：**L 0.1982 / R 0.0016**（T=0.1 反而 L 臂大）
   - VPP2 l0 t0.02/0.05/0.1：**L 0.0009/0.0007/0.0010, R 0.0006/0.0005/0.0005**
   → 两专家"首 chunk 都接近开环"（≈1e-3）；**T=0.1 的 WallX 是个例外（0.198）**，需 ponr-study 用权威脚本复核。
3. **长程 divergence（`scripts/mk_divergence.py`，vs 同 seed T=0，K=16/chunk）**：
   - 两者形态一致：chunk1 开环(≈0.001) → chunk2-3 左臂先起 → chunk10+ 右臂才动。
   - VPP2 T=0.02 前 3 chunk 完全开环(≈0.0008)，chunk5/10 才动 → **T 越小越开环**。
   - ⚠️ caveat：混入"结局路径不同"，纯状态敏感度需 pert（同 plan 只扰初始状态）→ 明早做。
4. **pour A/B 终版**：6020 vs 6027 无 server 效应。r1: 6020 3/8(38%) vs 6027 0/7(0%)，
   同 GPU 交叉 gpu1→6020 2/2 vs gpu1→6027 1/2 → 差异来自 GPU/噪声，不是 server。
   **pour attempt1 天然 ≈33-38%，数据不作废**。

## 当前链（22:40 已全部停掉，GPU 归还）
- 停掉前在跑：t0 l1/l2/l3 已全部完成（见上 0/4）。无未完成格；无 running client。
- WallX servers 都还在（A100）：`:6020`(fold) `:6027`(pour) `:6028`(make_kong, gpu0, deploy.yml 已加 ws_ping 30/600)。
- node1 隧道：6020/6027/6028 均在（`ss -ltnp | grep 602`）；断了用
  `setsid nohup ssh -N -L <port>:127.0.0.1:<port> -o ServerAliveInterval=30 -o ServerAliveCountMax=6 -o ExitOnForwardFailure=yes -p 41275 root@113.56.214.18 > /tmp/tunnel_<port>.log 2>&1 &`

## 落地产物
- make_kong WallX: `/mnt/public/hhx/Sim/v2/takeover_wallx/make_kong/selector2/layout{0,1,2,3}/t{0,0.02,0.05,0.1,0.2}/`
  （每格 `attempt1_episode.json` + `attempt1_suffix.npz` + `best_of_3.json`；attempt1-only 模式）
- pour/fold: `/mnt/public/hhx/Sim/v2/takeover_wallx/<task>/selector0/layout*/t*/`
- 脚本：`scripts/takeover_wallx.py`（含 3 个 patch：WALLX_MAX_ATTEMPTS、失败标记+3-strike、ws ping 禁用）、
  `scripts/run_plan_chain.sh`、`scripts/cells_pending.py`、`scripts/mk_divergence.py`、`scripts/wallx_mk_m7.py`、
  `scripts/wallx_table.py`、`scripts/prod_queue.sh`、`scripts/run_tko_batch_srv.sh`
- 计划 cells：`cells_wallx_make_kong.txt`（Lead 推的 10 格）、`cells_mk_trim5.txt`、`cells_mk_t0_123.txt`、
  pour: `cells_pour_p0_min.txt` / `cells_pour_p1_min.txt`(39) / `cells_pour_p2_min.txt`(24)
- **坑位文档：`WALLX_NOTES.md`**（1011 ping、UnStableError 3-strike、b3vs attempt1、M7 定义、GPU 基线）

## 明早第一件事（按优先级）
1. **pert 版（M7_pert，最高价值）**：`/mnt/public/hhx/Sim/v2/control_arms/cells_wallx_make_kong_pert.txt`
   （σ=0.01, K=5；**只跑 t0.05 一档**的裁剪版，Lead 会让 ponr-study 出裁剪 cells；输出根用
   `/mnt/public/hhx/Sim/v2/takeover_wallx_pert_s0.01`，别和 baseline 混）。启动：
   `WALLX_MAX_ATTEMPTS=1 setsid nohup bash scripts/run_plan_chain.sh <gpu> make_kong 600 6028 <裁剪cells> <log> &`
2. **fold p1/p2**（早 T，窗口宽）：`/mnt/public/hhx/Sim/triggers_plan/cells_plan/fold_clothes_p1.txt`(12) + `_p2.txt`(9)，
   `run_plan_chain.sh <gpu> fold_clothes 500 6020 ...`；已有 `fold s0l0 T=0.05 = SUCCESS(a1)`。
3. **pour p0/p1**（PONR）：`cells_pour_p0_min.txt`(5) → `cells_pour_p1_min.txt`(39)，
   `run_plan_chain.sh <gpu> pour_liquid_into_cup 400 6020 ...`
4. 之后按 v3：找 T*（专家成功率≥80% 的最晚 T），在 T* 上产 100 条成功。

## GPU 现状（归还前）
- node1 gpu0/gpu1 已释放（最后两组链已 kill）；gpu2/gpu4/gpu5 = n1-expert；gpu3 不可见容器。
- gpu0 基线约 14-16G（他人）→ **只能 1 sim**；gpu1 基线约 6G → 可 2 sims（23G 接近上限，注意）。
- 启动一律 `setsid nohup ... < /dev/null &`（dsh 重启不影响）。
