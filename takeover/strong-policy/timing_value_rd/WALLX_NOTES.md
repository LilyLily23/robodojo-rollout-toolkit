# WallX（wall-oss-1.0-lite-robodojo）接入记录 — 2026-10-30

> 目标：A100 验证 → 4090 本地化（推理+仿同一机，消除 WAN 瓶颈）。
> 状态：A100 环境已装好；ckpt 下载收尾；server 待起。

## 1. 版本 pin（必须精确一致）
| 组件 | pin / 版本 |
|---|---|
| ckpt | HF `x-square-robot/wall-oss-1.0-lite-robodojo`（24.45GB F32，Apache-2.0；`checkpoint/model.safetensors` + `config.json/yml` + normalizers + `assets/processor/`） |
| wall-x | `StarrickLiu/wall-x` 分支 `starrick/robodojo-serving` **commit `39fa65b9c9e95b0316db0fc9dbe41211e3a0d4cc`**（X-Square-Robot/wall-x PR #128，未合并） |
| XPolicyLab 适配器 | PR #193 fork `StarrickLiu/XPolicyLab` 分支 `starrick/wallx-policy` **commit `8e7838e9e076862737922cc54429ec6d42ef2c2d`** → 目录 `policy/WallX/` |
| Python | 3.10 |
| torch | **2.10.0+cu128**（torchvision 0.25.0 / torchaudio 2.10.0） |
| transformers | **5.2.0** |
| flash-linear-attention | **0.4.2**（不可 0.5.x） |
| flash-attn | **2.8.1**（本地编译；`FLASH_ATTN_CUDA_ARCHS=80` A100 / `89` 4090） |
| causal-conv1d | 1.6.2.post1（可选：wall-x 自带 torch fallback；A100 上未装成功但可运行） |

## 2. A100 安装步骤（已实测）
### 2.1 CUDA 工具链（系统无 nvcc 时的解法）
```bash
conda install -y -n wallx -c nvidia -c conda-forge cuda-nvcc=12.8 cuda-cudart-dev=12.8 cuda-crt=12.8 cuda-cccl=12.8
export CUDA_HOME=$CONDA_PREFIX; export PATH=$CUDA_HOME/bin:$PATH   # nvcc 12.8.93
```
### 2.2 依赖
```bash
conda create -y -n wallx python=3.10 && conda activate wallx
pip install -r wall-x/requirements.txt          # torch 2.10.0+cu128 等（USTC 镜像 ~14MB/s）
export FLASH_ATTN_CUDA_ARCHS=80
MAX_JOBS=32 pip install --no-build-isolation flash-attn==2.8.1      # 112核机器建议 32+；8 太慢（>1h）
MAX_JOBS=16 pip install --no-build-isolation causal-conv1d==1.6.2.post1   # 可选
MAX_JOBS=16 pip install --no-build-isolation -e wall-x              # 编译 wall-x CUDA ops
cd wallx_run/XPolicyLab && pip install -e .                          # XPolicyLab editable
```
### 2.3 工作树（不污染共享树）
- `/mnt/public/hhx/timing_value_rd/wallx_run/XPolicyLab` = 复用 rsi_run 骨架（`utils/client_server/scripts` 软链共享树）+ `policy/WallX`（来自 PR #193 sparse checkout）
- `/mnt/public/hhx/timing_value_rd/wall-x` = pin `39fa65b` checkout

## 3. 启动 server（A100 gpu2）
```bash
cd /mnt/public/hhx/timing_value_rd/wallx_run/XPolicyLab/policy/WallX
WALLX_REPO=/mnt/public/hhx/timing_value_rd/wall-x \
WALLX_CHECKPOINT=/mnt/public/hhx/timing_value_rd/ckpts/wall-oss-1.0-lite-robodojo/checkpoint \
bash setup_eval_policy_server.sh RoboDojo fold_clothes_random wall-oss-1.0-lite-robodojo arx_x5 ee 0 2 wallx 6020 0.0.0.0
```
- `deploy.yml`：`policy_name=WallX`、`eval_batch=true`、`action_chunk_length=32`、`replan_steps=16`、`image_resize=serving`、`capacity=22`、`num_candidates=16`、`select_stride=48`
- 显存 ~19GB（10 env batch）；单 client 亦可

## 4. probe 验证（真推理）
```bash
PYTHONPATH=/mnt/public/hhx/projects/RoboDojo/XPolicyLab:/mnt/public/hhx/timing_value_rd/s4_ops:/mnt/public/hhx/timing_value_rd/ops \
/mnt/public/hhx/miniconda3/envs/vpp2/bin/python s4_ops/wallx_probe.py 6020
```
期望：`len=32`、keys=`left_ee_pose[7]/right_ee_pose[7]/left_ee_joint_state[1]/right_ee_joint_state[1]`、记录 `latency_ms`。

## 5. 4090 部署（sm_89）
- 4090 需重新编译 CUDA 扩展：**`TORCH_CUDA_ARCH_LIST="8.0;8.9"`**（同时兼容 A100 sm80），或仅 `"8.9"`（只 4090）
- 环境重建建议直接复用本文件 §2.2（把 `FLASH_ATTN_CUDA_ARCHS=80` 换成 `"80;89"` / `TORCH_CUDA_ARCH_LIST="8.0;8.9"`）
- ckpt：24.45GB，需放 node2 本地盘（集群 `/mnt/public` 已 100% 满，48G 剩余，勿放共享盘）
- 实测数字待补（A100 延迟、4090 延迟、单步耗时目标 <0.5s）

## 6. 当前状态（2026-10-30 10:35，**停工待命**）

### 已完成（可复用）
- **ckpt 已完整下载**：`ckpts/wall-oss-1.0-lite-robodojo/checkpoint/model.safetensors` = **24,433,177,504 B**（24.43GB，校验完整；另有 config.json/yml、normalizers、assets/processor）——目录共 23G；
- **代码 pin 已拉好**：wall-x `39fa65b`（21M）；XPolicyLab PR #193 `8e7838e`（sparse，`wallx_run/XPolicyLab/policy/WallX`）；均在本机，不依赖网络；
- **wallx conda env 已装好**（`/mnt/public/hhx/miniconda3/envs/wallx`）：py3.10、torch 2.10.0+cu128、transformers 5.2.0、fla 0.4.2、**flash-attn 2.8.1（已编译安装）**、wall-x（CUDA ops 已编译）、XPolicyLab editable；causal_conv1d 未装（wall-x 有 torch fallback）；
- 工作树：`wallx_run/XPolicyLab`（复用 rsi_run 骨架 + `utils/client_server/scripts` 软链共享树）、`wall-x/` pin checkout。

### 未完成（恢复时从这继续）
1. **未起 server**（6020 未启动、无推理验证）→ 恢复命令见 §3；
2. **未跑 probe**（EE16/chunk32/延迟未测）→ `s4_ops/wallx_probe.py 6020`；
3. **未跑官方 eval 单集**（fold_clothes_random 未执行）；
4. **4090 未部署**：ckpt 未传 node2（共享盘 48G 满，**改用 node2 本地盘 `/opt/wallx_local`**，overlay 63G free；node2 主动从 A100 拉、限速 ~20MB/s）；4090 env 未重建（需 `TORCH_CUDA_ARCH_LIST="8.0;8.9"`、`FLASH_ATTN_CUDA_ARCHS="80;89"`）。

### 恢复命令（A100 单集验证）
```bash
# 1) 起 server（gpu2:6020，~19GB）
cd /mnt/public/hhx/timing_value_rd/wallx_run/XPolicyLab/policy/WallX
WALLX_REPO=/mnt/public/hhx/timing_value_rd/wall-x \
WALLX_CHECKPOINT=/mnt/public/hhx/timing_value_rd/ckpts/wall-oss-1.0-lite-robodojo/checkpoint \
bash setup_eval_policy_server.sh RoboDojo fold_clothes_random wall-oss-1.0-lite-robodojo arx_x5 ee 0 2 wallx 6020 0.0.0.0
# 2) probe
PYTHONPATH=/mnt/public/hhx/projects/RoboDojo/XPolicyLab:/mnt/public/hhx/timing_value_rd/s4_ops:/mnt/public/hhx/timing_value_rd/ops \
/mnt/public/hhx/miniconda3/envs/vpp2/bin/python /mnt/public/hhx/timing_value_rd/s4_ops/wallx_probe.py 6020
# 3) node2 官方 eval（隧道 7241→A100:6020，policy_name=WallX，task fold_clothes_random，seed 0）
```

### 4090 部署注意（恢复 4090 方案时）
- ckpt 落 node2 **本地盘** `/opt/wallx_local`（**不要写共享盘**，yrfs 仅剩 48G）；
- 编译参数：`TORCH_CUDA_ARCH_LIST="8.0;8.9"` + `FLASH_ATTN_CUDA_ARCHS="80;89"`（同 env 兼容 A100/4090）；或仅 `8.9`（只 4090）；
- 源码：node2 `git clone -b starrick/robodojo-serving https://gh-proxy.com/https://github.com/StarrickLiu/wall-x` + checkout 39fa65b；适配器 `/mnt/public/hhx/Sim/wallx_xpl/XPolicyLab/policy/WallX`（node2 已复制并 import OK）；
- 部署后目标：1 卡 WallX + 7 卡 Isaac（localhost），单步 <0.5s。

### A100 当前（停工态）
- 8 卡全部 **1 MiB 空闲**；6011/6020/6021-6026 全 **000**；guard 已停；6×VPP2 未重启（按指示保持释放）；
- `a100_health` 会报 **RED（VPP2 not-listening）——这是停工预期**；恢复产线见 `R2SI_NOTES §22`（`a100_servers.sh` + guard 启动）；
- 数据已冻结交付（`data_raw_cluster` 13G / `data_raw_local` 5.7G / `s4_data` 6.9G，`DELIVERY_PATHS_20261030.md`）；raw sync 循环已停。

## 7. A100 实测记录（2026-10-30 16:00，server 热待命）

### 已完成验证
- **A100 WallX server 已跑起来**（gpu5 :6020，与 VPP2 6022 同卡：VPP2 51G + WallX ~15G = 66.5G）：
  - 启动成功日志：`[Model] WallX ready: ckpt=… chunk=32 replan=16 memory=['capacity','num_candidates','select_stride']`
  - probe（官方 infer 协议，3 chunks）：**actions len=32、EE16 keys**（left/right_ee_pose[7] + left/right_ee_joint_state[1]）
  - **infer 延迟：首 chunk 冷启动 ~43s，暖机后 987ms / 1400ms per chunk**（replan 16 → server 侧等效 ~62–88ms/step，不是瓶颈）
  - 缺失模块自动 fallback：flash_qla/flash_attn_3 缺失 → FA2/fla；causal_conv1d 缺失 → torch fallback；不影响推理
- 启动命令（注意 conda 环境变量坑）：
```bash
# 前置：wallx env 的 cuda-nvcc activate hook 会因 set -u 报 unbound（已 mv 禁用：~cuda-nvcc_activate.sh.disabled）
# 若重装 env 需重新禁用；或启动前 export NVCC_PREPEND_FLAGS=
setsid nohup bash -c "source /mnt/public/hhx/miniconda3/etc/profile.d/conda.sh && \
  cd /mnt/public/hhx/timing_value_rd/wallx_run/XPolicyLab/policy/WallX && \
  WALLX_REPO=/mnt/public/hhx/timing_value_rd/wall-x \
  WALLX_CHECKPOINT=/mnt/public/hhx/timing_value_rd/ckpts/wall-oss-1.0-lite-robodojo/checkpoint \
  PYTHONUNBUFFERED=1 bash setup_eval_policy_server.sh RoboDojo fold_clothes wall-oss-1.0-lite-robodojo arx_x5 ee 0 5 wallx 6020 0.0.0.0" \
  > logs/wallx_server_6020.log 2>&1 &
# 验活：curl 127.0.0.1:6020 = 426
```
- **官方客户端协议要点**：WallX 走 `infer(obs)`（不是 update_obs/get_action）；obs 必带非空 `task_id`、`sim_frame`、`kfmem_client_state_v1`、`kfmem_history`（memory 在客户端，`policy/WallX/memory_client.py`）；`get_action()` 不接受 obs。
- probe 脚本：`s4_ops/wallx_probe2.py`（官方 infer 协议 3 chunks）。

### 待办
- 第一集端到端验证（fold_clothes，官方 eval）：Lead 决定在**本地 4090 部署**做（node2 farm 优先，不跑）；A100 6020 保持热待命 0 成本。
- 第二实例 WallX `pour_liquid_into_cup` → **gpu3 :6025**（VPP2 6021 51.2G，剩 30.5G，放 WallX 后余 15.5G；Lead 已同意），**等第一集验证通过后起**。
- 4090 部署：node2 本地盘 `/opt` 53G 可放 ckpt，但当前无 ≥20G 空闲 4090（farm/外部租户占）→ 暂缓。
