# 资产清单 —— 本机 / node1 / node2 / A100

> 生成 2026-11-19 00:15 (+08)。供后续 agent 上手用。**简短版，只列能用的。**

---

## 0. 一分钟速查

| 机器 | SSH | GPU | 用途建议 |
|---|---|---|---|
| **本机** | 本机直连 | **1× 4090 48GB** | RoboDojo 仿真 · π0.5 推理 · 小模型训练 · 数据处理 |
| **node1** | `ssh -p 43605 root@guangdong-b-is.cloud.infini-ai.com` | **8× 4090 24GB** | RoboDojo 仿真（共享机，卡常被别的租户抢）|
| **node2** | `ssh -p 43905 root@guangdong-b-is.cloud.infini-ai.com` | **8× 4090 24GB** | 同上 |
| **A100** | `ssh -p 41275 root@113.56.214.18` | **8× A100 80GB** | 大模型推理 / 训练（带宽差，小数据用）|

**node1 与 node2 共享同一个 `/mnt/public`（yrfs 7T）**——同一路径、同一块盘。
**A100 的 `/mnt/public` 是另一块盘**（gpfs 50T），路径相同但内容不同，不要假设共享。

---

## 1. 本机（开发 + 单卡）

```
GPU   1× RTX 4090 48GB（Max-Q 版，实际可用 ~44GB）
CPU   —    RAM —
磁盘  /media/star/Work  1.9T · 已用 796G · **剩 987G**
Python 3.13.11（系统）
conda /home/star/miniconda3/envs: RoboDojo · behavior · depthsplat · dgsg · hovsg · lrec · mvsplat · rr …
```

**关键目录**
```
/media/star/Work/Sim/
  projects/RoboDojo/          RoboDojo 官方仓库（XPolicyLab 在里面的独立 git repo）
  delivery_20261118/          ★ 交付数据集（arm1+arm2 30GB · arm4 620 格）
  flora_videos/               4037 个原始 rollout head-cam mp4 · 22GB
  takeover_videos_local/      4371 个接管 attempt mp4 · 5.75GB
  takeover_effect_v2.html     ★ 接管效果查看器（file:// 直接开）
  flora_web_v3.json           2034 条 episode 记录（E 点 / FLORA 逐帧分）
  flora_raw_v3.jsonl          FLORA 原始完整输出
  takeover_cells.tsv          1014 行接管队列
  farm_clean_r1/ farm_clean_r2/  arm1+arm2 数据（各 1020 cell · 15GB）
  _restore_scratch/           接管 driver（restore+anchor）
  triggers/OVERNIGHT_HANDOFF.md  ★ 全部历史决策与踩坑记录（append-only，430+ 节）
```

**已装关键环境**：`RoboDojo` conda env（Isaac Sim + torch，π0.5 与 WallX 都在这里跑）

---

## 2. node1（8×4090，共享机）

```
host  is-ddrjxz6yfwo4ariy-devmachine-0
GPU   8× RTX 4090 24GB（共享，常被别的租户占）
CPU   112 核    RAM 920GB
磁盘  /        100G · **仅剩 13G** ← 危险，/tmp 涨满会静默杀 worker
      /mnt/public  7.0T · 已用 **94%**
```

**关键资产**（`/mnt/public/hhx/Sim/`）
```
  projects/RoboDojo/                    官方仓库
  delivery_20261118/                    交付副本（doc + data/arm4）
  flora_videos/ · farm_clean_r1|r2/     原始数据
  v2/takeover_4090/                     接管产出 + cells 列表 + watchdog.py
  v2/takeover_restore/bin/              ★ takeover_restore.py + restore_a.py（WallX driver）
  v2/takeover_vpp2/bin/                 ★ VPP2 driver 副本（vpp2 / bt）
  v2/takeover_wallx/scripts/objstate.py ★ **唯一的生产 objstate.py**（四条线共用）
  v2/_rerender_stage/                   重渲工具链（worker/supervisor/ghost_scan/dfrac…）
  env_cfg/                              XPolicyLab 需要的兄弟目录
```
**conda**：`/mnt/public/hhx/miniconda3/envs/{wallx, vpp2, …}`

---

## 3. node2（8×4090，共享机）

```
host  is-ddrgpukwfkezrg6e-devmachine-0
GPU   8× RTX 4090 24GB（共享）
CPU   128 核    RAM 896GB
磁盘  /        100G · 剩 25G
      /mnt/public  7.0T · 已用 **94%**（与 node1 同一块盘）
```

**资产与 node1 完全一致**（共享 `/mnt/public`）。**不要在两个节点各拷一份，会重复占空间。**

---

## 4. A100（8×80GB，推理/训练）

```
host  is-ddplqpn3y4nkbmb5-devmachine-0
GPU   8× A100-SXM4-80GB
CPU   112 核    RAM 920GB
磁盘  /mnt/public  50T · 已用 **100%**（gpfs，与 4090 机器**不是**同一块盘）
```

**关键资产**
```
  /mnt/public/hhx/Sim/                  交付副本 + 数据
  /mnt/public/hhx/Sim/delivery_20261118/ 完整交付（含 data/arm4）
  /mnt/public/_flora_scratch/           FLORA 打分缓存与 farm 数据
  /mnt/public/conda/envs/               fastvideo · self_forcing · roboaug · robotransfer · lagernvs_fjr
  /mnt/public/hhx/miniconda3/envs/vpp2  VPP2 推理环境（含权重，48GB VRAM 占用）
```

**FLORA 打分怎么跑**（A100 专用）：
```
HF_HOME=/mnt/public/_flora_scratch/flora_cache
conda env: /mnt/public/conda/envs/self_forcing
模型: nvidia/Flora-Rewarder（snapshots/031299e4…）
命令: python -m rewarder.batch_utils.dense_reward --model <M> --jobs <jsonl> \
        --output <out> --gpu-memory-utilization 0.85 --max-model-len 16384 --frame-scores
需要 ~52GB VRAM/卡 -> 只有 gpu3/gpu4 常空
```

---

## 5. 跨机注意事项（踩过的坑）

```
① node1 / node2 的 /mnt/public 是**同一个 yrfs 卷**（7T，94% 满）
   -> 不要双份拷贝；磁盘增长要盯

② A100 的 /mnt/public 是**另一块盘**（gpfs 50T，100% 满）
   -> 同路径不同内容；传输实测 node1->A100 ~15MB/s（3 路并行最优，8 路反而慢）

③ 本机 /mnt/public **没有挂载** -> 想看共享卷必须 ssh

④ node1 的 / 只有 13G 空闲
   warp 会把 LUT kernel 编译到 $HOME/.cache -> 盘满时 worker 静默 rc=0 死掉

⑤ 共享机 GPU 随时被租户抢
   -> watchdog 要 VRAM-gated 等待，绝不 crash-loop
   -> 用 nvidia-smi 查 free，不要假设卡是你的

⑥ `pkill -f "<pattern>"` 会匹配你自己的 ssh 命令行 -> 用 pid
   `ps -eo pid,args | grep "[p]attern" | awk '{print $1}'`

⑦ ssh 命令行里 `setsid nohup ... &` 会被杀 -> 先 scp 启动脚本再 setsid

⑧ node2 时钟比本机慢约 10 分钟 -> ETA 用实测时长，不用墙钟
```

---

## 6. 想跑 RoboDojo 仿真时最快的路径

```
本机：
  conda activate RoboDojo
  cd /media/star/Work/Sim/projects/RoboDojo
  # env_cfg/ 必须是 XPolicyLab 的兄弟目录

node1/node2：同上，但用 /mnt/public/hhx/Sim/projects/RoboDojo
  conda 用 /mnt/public/hhx/miniconda3/envs/wallx（或 vpp2）

π0.5 推理服务器：见 /mnt/public/hhx/Sim/v2/takeover_4090/bin/ 里的部署脚本
WallX 服务器  ：setup_eval_policy_server.sh（在 projects/RoboDojo/XPolicyLab/policy/WallX/）
VPP2 服务器   ：同上目录 /VPP2/，需要 A100（14B 视频模型）
```

---

## 7. 数据集速查（delivery_20261118）

```
data/
  farm_clean_r1/  1020 cell  arm1+arm2 pass clean1（π0.5 跑第 1 轮）
  farm_clean_r2/  1020 cell  arm1+arm2 pass clean2（第 2 轮）
  arm4/
    wallx/  607 格（有 3 路 mp4）
    vpp2/    13 格（只有 json/npz，driver 不采视频）
    MANIFEST.tsv · COUNTS.md · DUPLICATES.tsv · CHECKSUMS.sha256

每个 cell: objstate.npz + traj.npz + episode.json + 3 路 rollout_cam_*.mp4
arm1 = π0.5 成功（998）· arm2 = π0.5 失败（1036）· arm4 = 专家在 T 接管
接管点 T = max(0, E_frame − 25)   E = min(E_flora, E_drop)   详见 E_RULES.md / TAKEOVER.md
```

**6 个任务**：build_tower · fold_clothes · make_kong · pour_liquid_into_cup · put_bottles_into_dustbin · stack_bowls

---

## 8. 别的 agent 接手 build_tower 时最该看的东西

```
① /media/star/Work/Sim/delivery_20261118/README.md   数据集全貌
② delivery_20261118/E_RULES.md                        E 点怎么算（4 条公式）
③ delivery_20261118/TAKEOVER.md                       接管点约定
④ delivery_20261118/OBJSTATE.md                       objstate 字段/加载/restore
⑤ /media/star/Work/Sim/takeover_effect_v2.html        接管效果可视化（含原 rollout vs 接管）
⑥ /media/star/Work/Sim/timing_value_rd/triggers/OVERNIGHT_HANDOFF.md
   全部历史决策与踩坑（append-only · 430+ 节 · 搜关键词最快）
```
