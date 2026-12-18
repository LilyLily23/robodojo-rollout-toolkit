# WallX（WALL-OSS-1.0-lite）本地 4090 部署记录 — 暂停/恢复手册

> 状态：**已按 Lead 指示暂停（2026-10-30 17:40）**。保留全部成果、不删数据；本地 GPU/CPU 已让路给
> π0.5 farm 生产线。WallX 生产验证改走 **A100 6020 server + node1 客户端**路径（见 `WALLX_NOTES.md` §3）。
> 本文件是本地恢复的唯一入口：照 §6 顺序执行即可续跑。

---

## 1. 机器当前状态快照（2026-10-30 17:41 CST）

| 项 | 值 |
|---|---|
| GPU | RTX 4090 49GB：used **2.3GB**（全部是桌面基线：sunshine 394MB + Xorg/Chrome，**我们的进程 0 个**）；util 22%（桌面） |
| CPU | load 0.21/0.30/0.20；无我们的进程（v3 下载器、flash-attn 编译、pip 均已停止） |
| 内存 | 94G 总，used 9G，available 84G |
| 磁盘 | `/media/star/Work` 1.9T 中已用 469G，**剩 1.3T** |
| 代码/数据 | `/media/star/Work/Sim/{ckpts,wallx_run,wall-x}` 均保留，未删除 |

> 结论：机器已干净。GPU 的 2.3GB 是桌面常驻（sunshine 串流 + 桌面合成），不是 WallX 残留；
> 若 Lead 要求 <1G，需要停桌面串流软件（sunshine），非本任务范畴。

## 2. 已完成（可复用，不要重做）

| 项 | 位置 / 状态 |
|---|---|
| WallX ckpt（**部分**） | `/media/star/Work/Sim/ckpts/wall-oss-1.0-lite-robodojo/`（**15.954 GB / 24.433 GB**，分块状态见 §3）；`config.json/yml`、`global_step.pth`、`assets/` 已完整 |
| wall-x 代码 pin | `/media/star/Work/Sim/wall-x/`（commit `39fa65b9c9e95b0316db0fc9dbe41211e3a0d4cc`，PR #128） |
| XPolicyLab 适配器树 | `/media/star/Work/Sim/wallx_run/XPolicyLab/`（PR #193 `policy/WallX/`，另有本地 RoboDojo 副本：`/media/star/Work/Sim/projects/RoboDojo/XPolicyLab/policy/WallX/`） |
| conda env `wallx` | py3.10.22；**torch 2.10.0+cu128（4090 验证 `cuda.is_available()=True`, cap (8,9)）**；CUDA 12.8.93 工具链（nvcc sm89 编译+运行测试通过，手工解包自本地 pkgs 缓存）；transformers 5.2.0 / fla 0.4.2 / triton 3.6.0 / 全部 requirements；XPolicyLab editable 已装 |
| wall-x CUDA ops | **已编译好**：`/media/star/Work/Sim/wall-x/wall_x/model/core/ops/_cuda_ext_bin*.so`（sm89，`TORCH_CUDA_ARCH_LIST=8.9`，import 验证 OK） |
| flash-attn | **未装**（源码编译被暂停；sdist 已存 `/media/star/Work/Sim/ckpts/flash_attn-2.8.1.tar.gz`） |
| server/probe/eval 脚本 | `timing_value_rd/ops/wallx_server_local.sh`、`wallx_probe_local.py`、`wallx_eval_1ep_local.sh`（参数已按本地 4090/host 改好） |
| 下载/恢复脚本 | `ckpts/finish_wallx_v3.py`（64MB 分块 16 并发、断点续传；支持 `WALLX_HF_URL_FILE` 指定签名 URL 文件）、`ckpts/fetch_wallx_ckpt.sh`（A100 8 路前缀，已被 v3 取代） |

## 3. ckpt 分块状态（恢复的核心）

目标文件：`checkpoint/model.safetensors`，**N = 24,433,177,504 B**；按 8 份切：`BASE = 3,054,147,188 B`
（part0–6 各 BASE，part7 = N − 7×BASE）。

当前 `checkpoint/parts/` 内容（三部分可直接拼接复用的连续数据）：

| 类型 | 含义 | 大小 |
|---|---|---|
| `part_00 … part_07` | A100 8 路并行下载的**每份前缀** | 8.860 GB |
| `part_XX.hf_tail` | 每份前缀后紧跟的**连续尾段**（HF CDN） | 3.344 GB |
| `chunks/part_XX__<start>.bin` | v3 下载的 64MB 分块（**60/187 个已完成**） | 3.749 GB |
| **合计** | 有效数据 | **15.954 GB（65.3%）** |

规则：part i 的最终字节 = `part_i` + `part_i.hf_tail` + 该 part 的 chunks（按 start 升序）；
`finish_wallx_v3.py` 会自动只补缺失的 64MB chunk、全部完成后自动按此规则拼接、校验大小。
**恢复时不要改 parts 目录结构**（脚本按文件大小自动续传，无需状态文件）。

## 4. 未完成清单

1. ckpt 剩余 **约 8.48 GB**（127 个 64MB chunk）+ 拼接 + 校验；
2. flash-attn 2.8.1 源码编译（无 cp310+torch2.10 预编译 wheel，必须源码编译）；
3. import 自检（torch/transformers/fla/flash_attn/wall_x/XPolicyLab）；
4. 起 server（gpu0:6020, fold_clothes_random）+ probe 3 chunks；
5. 官方 eval 1 集（`src/eval_client/main.py`, num_envs=1）。

## 5. 恢复命令（按顺序复制执行）

### 5.1 补完 ckpt（网络 ~15-30 分钟，取决于共享带宽）
```bash
# 1) 刷新 HF 签名 URL（有效期 1h；hf-mirror HEAD -> Location）
cd /tmp
curl -sSI --max-time 20 'https://hf-mirror.com/x-square-robot/wall-oss-1.0-lite-robodojo/resolve/main/checkpoint/model.safetensors' \
  | grep -i '^location:' | head -1 | sed 's/^[Ll]ocation: //' | tr -d '\r\n' > /tmp/wallx_hf_url.txt
wc -c /tmp/wallx_hf_url.txt   # ~1000 字节，非 0 即成功

# 2) 续传（自动补 chunk + 拼接 + 大小校验）
cd /media/star/Work/Sim/ckpts
setsid nohup env WALLX_HF_URL_FILE=/tmp/wallx_hf_url.txt python3 finish_wallx_v3.py \
  > finish_wallx_v3_resume.log 2>&1 < /dev/null &
tail -f finish_wallx_v3_resume.log      # 期待最终 "[v3] DONE ..."

# 3) 校验：大小 + safetensors 可加载（A100 sha256 尚未取到，可选补算对比）
ls -la /media/star/Work/Sim/ckpts/wall-oss-1.0-lite-robodojo/checkpoint/model.safetensors  # 必须 24433177504
/home/star/miniconda3/envs/wallx/bin/python - <<'PY'
from safetensors import safe_open
p='/media/star/Work/Sim/ckpts/wall-oss-1.0-lite-robodojo/checkpoint/model.safetensors'
with safe_open(p,'pt') as f:
    ks=list(f.keys()); print('tensors',len(ks), ks[:3])
PY

# 4) 确认 config/assets 完整（当时已完整）
ls /media/star/Work/Sim/ckpts/wall-oss-1.0-lite-robodojo/{checkpoint,assets}
```

### 5.2 编译 flash-attn（CPU ~20-40 分钟，MAX_JOBS 按空闲核心调）
```bash
source /home/star/miniconda3/etc/profile.d/conda.sh && conda activate wallx
export CUDA_HOME=/home/star/miniconda3/envs/wallx && export PATH=$CUDA_HOME/bin:$PATH
export FLASH_ATTENTION_FORCE_BUILD=TRUE    # 关键：禁用从 GitHub 下预编译 wheel（本机连不上 + 无 cp310/torch2.10 wheel）
export FLASH_ATTN_CUDA_ARCHS=89            # 只编 4090 sm89
export MAX_JOBS=20
pip install --no-build-isolation --no-cache-dir /media/star/Work/Sim/ckpts/flash_attn-2.8.1.tar.gz
python -c "import flash_attn; print(flash_attn.__version__)"   # 期待 2.8.1
```

### 5.3 import 自检
```bash
source /home/star/miniconda3/etc/profile.d/conda.sh && conda activate wallx
export CUDA_HOME=/home/star/miniconda3/envs/wallx && export PATH=$CUDA_HOME/bin:$PATH
python - <<'PY'
import torch, transformers, fla, flash_attn, wall_x, XPolicyLab
import wall_x.model.core.ops._cuda_ext_bin as b
from XPolicyLab.policy.WallX.model import Model
print('torch', torch.__version__, 'cuda', torch.cuda.is_available())
print('transformers', transformers.__version__, 'fla', fla.__version__, 'flash_attn', flash_attn.__version__)
print('wall_x', wall_x.__file__, 'cuda_ops', b.__file__)
print('ALL IMPORTS OK')
PY
```

### 5.4 起 server（gpu0:6020；~19GB 显存）
```bash
cd /media/star/Work/Sim/timing_value_rd/ops
setsid nohup bash wallx_server_local.sh fold_clothes_random 0 6020 \
  > /media/star/Work/Sim/timing_value_rd/logs/wallx_server_6020.log 2>&1 < /dev/null &
sleep 60; tail -50 /media/star/Work/Sim/timing_value_rd/logs/wallx_server_6020.log
# 期待: "[Model] WallX ready: ckpt=.../checkpoint chunk=32 replan=16 memory=..."
nvidia-smi --query-gpu=memory.used --format=csv     # 期待 ~19-20GB（+桌面基线）
# 显存不够时：先确认没有别的任务占卡（farm 期间本机要给 Pi_05，勿起）
```

### 5.5 probe（真推理 3 chunks：len=32 + EE16 keys + 延迟）
```bash
source /home/star/miniconda3/etc/profile.d/conda.sh && conda activate wallx
cd /media/star/Work/Sim/timing_value_rd/ops
PYTHONPATH=/media/star/Work/Sim/projects/RoboDojo/XPolicyLab:/media/star/Work/Sim/timing_value_rd/ops \
  python wallx_probe_local.py 6020
# 期待: reset ok / update_obs ok / get_action#0-2: len=32, keys=left_ee_pose/right_ee_pose/left_ee_joint_state/right_ee_joint_state
```
注：`wallx_probe_local.py` 用的是 RoboDojo 原生 update_obs→get_action 对（服务端 legacy 路径，与官方 deploy 的
`infer` 不同，但可用于 3-chunk 协议/延迟验证；**真实 rollout 必须用 deploy.py 的 infer + client 侧 keyframe memory**）。

### 5.6 官方 eval 1 集
```bash
cd /media/star/Work/Sim/timing_value_rd/ops
setsid nohup bash wallx_eval_1ep_local.sh fold_clothes_random 0 6020 1 \
  > /media/star/Work/Sim/timing_value_rd/logs/wallx_eval_1ep.log 2>&1 < /dev/null &
tail -f /media/star/Work/Sim/timing_value_rd/logs/wallx_eval_1ep.log
# 关键行: "[Model] WallX ready"（server 侧）、"eval finished"、结果 eval_result/RoboDojo/fold_clothes_random/WallX/...
# 注意: 该脚本直接用 main.py（num_envs=1, headless, enable_cameras, EVAL_NUM=1），不走 robodojo.sh 的 10-env 默认
```

## 6. 已知坑（本轮实测，恢复时别再踩）

1. **conda create 默认会装成 GraalPy**：必须 `conda create -y -n wallx python=3.10.22`（显式版本号），否则 `python` 指向 graalpy。
2. **conda nvidia 源极慢（~40KB/s）**：CUDA 工具链改用本地 pkgs 缓存手工解包（`conda_package_handling.api.extract(dest_dir=...)`），
   解包后把 `targets/x86_64-linux/{include,lib}` 里的 CUDA 头/库软链到 `$CONDA_PREFIX/{include,lib}`，nvcc 才能被 torch cpp_extension 找到。
3. **flash-attn**：官方 2.8.1 release **没有 cp310+torch2.10 的预编译 wheel**（cp310 只到 torch2.7），
   setup.py 会先尝试从 GitHub 下载 wheel（本机直连 GitHub 不通、gh-proxy 也 404）→ 必须 `FLASH_ATTENTION_FORCE_BUILD=TRUE` 源码编译。
4. **TAR 分块下载经验**：`--speed-limit 200000 --speed-time 20` 让慢连接快速失败重试；每次 curl 后**无论成功失败都把
   已有临时文件 append 到目标**（本机 WAN 抖动大，否则一断就全丢）。HF 签名 URL **1 小时过期**，长任务需中途刷新。
5. **本机 WAN 上限 ~11-14MB/s**（Wi-Fi），A100 直连单流仅 1.8-3MB/s、8 路也只有 3MB/s；HF CDN 多连接才能跑满。
6. **本机同时有 Lead 侧 archive 传输**（node1→本地 `archive_2task_20261030`，~4.5MB/s）会抢带宽，恢复 ckpt 前可先确认其是否已完成。
7. wall-x 的 editable 安装把 `.so` 编译产物放**源码树**（`wall-x/wall_x/model/core/ops/`），不在 site-packages；确认 .so 存在且 import 可加载。
8. 官方 eval client 的 WallX deploy 需要 **client 侧 keyframe memory**（`memory_client.KFMemClientState`）：WallX 副本已放进
   `/media/star/Work/Sim/projects/RoboDojo/XPolicyLab/policy/WallX/`，`robodojo.sh`/`main.py --policy_name WallX` 才能 import；
   `deploy.yml` 里 `eval_batch: true`（num_envs=1 时会走 batch 分支但单 env，OK）。
9. 本机 RoboDojo 的 `env_cfg/sim/sim_config.yml` 默认 `num_envs: 10`；本次验证用 `main.py --num_envs 1` 直接覆盖，未改仓库文件。
10. server 端是**无状态**（keyframe memory 在 client、随请求走），理论上多 client 可用；但 R²SI 的"1 client/server"教训仍在，
    多 worker 前先做 2-client 探针。WallX server ~19GB，80G 卡可多实例；**4090 上只起 1 个**。

## 7. 资源与让路说明（2026-10-30 17:40 暂停时执行）

- 已停止：ckpt v3 下载器（死于 50/187 chunk，日志留在 `ckpts/finish_wallx_v3.log`）、flash-attn 编译（未完成，sdist 已保留）、
  所有 pip/curl/nvcc 进程；
- 已保留：ckpt 15.954GB 分块 + config/assets、wall-x 代码与已编译 CUDA ops、wallx conda env、全部脚本；
- 已清理：`/tmp/hftest`（HF 半成品）、pip 临时包缓存；
- 本机 GPU/CPU/内存现状见 §1；**未启动任何 WallX server，WallX 生产改走 A100 6020 + node1 客户端**。

## 8. 相关文件索引

| 用途 | 路径 |
|---|---|
| A100 侧部署笔记（pin/env/启动/坑） | `timing_value_rd/WALLX_NOTES.md`（本地副本） |
| 本机暂停/恢复手册（本文件） | `timing_value_rd/WALLX_LOCAL_NOTES.md` |
| 调研报告（模型/榜单/互补性） | `timing_value_rd/MODEL_RESEARCH_WALLX_R2SI.md` |
| ckpt 分块与恢复脚本 | `ckpts/finish_wallx_v3.py`、`ckpts/fetch_wallx_ckpt.sh`、`ckpts/flash_attn-2.8.1.tar.gz` |
| server / probe / eval 脚本 | `timing_value_rd/ops/wallx_server_local.sh`、`wallx_probe_local.py`、`wallx_eval_1ep_local.sh` |
| 代码树 | `wallx_run/XPolicyLab/`（PR #193）、`wall-x/`（PR #128 @39fa65b）、`projects/RoboDojo/XPolicyLab/policy/WallX/`（client 用副本） |
