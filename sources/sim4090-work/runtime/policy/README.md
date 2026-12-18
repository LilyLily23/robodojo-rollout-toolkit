# RoboDojo 策略运行环境

代码根为 `/shared/home/hehexie/Projects/Sim`，checkpoint 与模型处理文件根为 `/shared/public/hehexie/Sim`。两个策略均由各自 XPolicyLab 工作树的 `setup_policy_server.py` 提供 WebSocket 服务。

| 项目 | π0.5 | WallX |
| --- | --- | --- |
| Python 环境 | `.venv-pi05`，Python 3.11 | `.venv-wallx`，Python 3.10 |
| 模型框架 | Torch 2.7.0+cu128，JAX CUDA12 0.5.3，Transformers 4.53.2 | Torch 2.10.0+cu128，Transformers 5.2.0，FlashAttention 2.8.1 |
| 代码根 | `projects/RoboDojo` | `v2/takeover_restore/wallx_run` |
| 模型入口 | `XPolicyLab/policy/Pi_05/deploy.yml` | `XPolicyLab/policy/WallX/deploy.yml` |
| 默认端口 | `6410` | `6420` |
| 动作 | `arx_x5` joint14，预测 50 步 | `arx_x5` EE16，预测 32 步、执行 16 步再请求 |
| 客户端请求 | `reset`，`update_obs`，`get_action` | `reset`，`infer` 携带本 episode 的 keyframe memory |

## 重建环境

```bash
cd /shared/home/hehexie/Projects/Sim/runtime/policy
uv venv --python 3.11 --allow-existing ../../.venv-pi05
p=../../.venv-pi05/bin/python
uv pip install --offline --python "$p" --index https://download.pytorch.org/whl/cu128 -r pi05-torch.txt
uv pip install --python "$p" -r pi05-requirements.txt
uv pip install --python "$p" --no-deps -r pi05-lerobot.txt

uv venv --python 3.10 --allow-existing ../../.venv-wallx
p=../../.venv-wallx/bin/python
uv pip install --python "$p" -r wallx-requirements.txt
uv pip install --python "$p" --no-deps wheels/flash_attn-2.8.1-cp310-cp310-linux_x86_64.whl
```

π0.5 使用旧运行环境的 LeRobot 数据集导入子集。`lerobot==0.4.4` 按 `--no-deps` 安装，`pi05-requirements.txt` 列出推理所需的包，包括旧 OpenPI fork 在模块导入阶段用到的 `pytest`。首次未命中 Torch wheel 时，保留原索引并去掉 `--offline`。安装使用集群配置的 uv 下载缓存及链接方式。工作树通过 `PYTHONPATH` 加载，运行时缓存留在本目录的 `cache/`。

WallX 的 wheel 由旧节点实际安装的 `flash_attn/`、`flash_attn_2_cuda.cpython-310-x86_64-linux-gnu.so` 和 `flash_attn-2.8.1.dist-info/` 重封装。旧 `RECORD` 校验了 73 个文件，扩展二进制 SHA256 是 `962f947affe27127961edfe960355d4e3fc7c31ffcb3a8693364f968a7b69e97`。wheel 的 SHA256 是 `b452183598eeafa30a34a03f815d1aab07d0c9d0a8beadf6d3bf30ecf509e419`。WallX 工作树同时需要旧源码附带的编译后二进制 `wall_x/model/core/ops/_cuda_ext_bin.cpython-310-x86_64-linux-gnu.so` 和 `_cuda_ext_exact_bin.cpython-310-x86_64-linux-gnu.so`。

## 验证与启动

```bash
./policy.sh pi05 check
./policy.sh wallx check
./policy.sh pi05 assets
./policy.sh wallx assets
./policy.sh pi05 dry-run pour_liquid_into_cup 6410
./policy.sh wallx dry-run pour_liquid_into_cup 6420
```

`check` 测试实际入口配置和模型导入，并通过临时回环服务验证 RGB 图像和返回值往返。测试模型返回固定数组用于验证传输。`cuda` 方式执行实际 GPU 小张量操作，WallX 同时验证 FlashAttention 和编译算子。`assets` 核对旧模型文件尺寸、tokenizer 或 normalizer 哈希和 WallX safetensors 头部。

以下是依次运行的单卡短测命令。`GPU_UUID` 设为已协调的空闲卡。`smoke.sh` 会在回环启动单个模型，先用 `ss` 确认测试进程监听端口，再验证真实 WebSocket 动作形状与有限数值。脚本结束时关闭测试服务。模型日志、监听状态、显存和动作 JSON 留在 `logs/model-*/`。

短测前用 `gpus` 和 `nvidia-smi` 确认空闲卡。π0.5 默认的 XLA 比例在 48 GiB 卡上对应约 19.2 GiB 预留量。旧日志在 24 GiB 卡使用 `0.75` 时记录约 18.6 GB，首个真实请求另有 JIT 开销。旧 WallX 4090 实测模型进程约 13.4–15.4 GB 显存，旧不同节点的首次模型加载约 101–258 秒。根据新短测的实际采样估算调度资源。

```bash
CUDA_VISIBLE_DEVICES="${GPU_UUID:?}" ./policy.sh pi05 cuda
CUDA_VISIBLE_DEVICES="${GPU_UUID:?}" ./policy.sh wallx cuda
CUDA_VISIBLE_DEVICES="${GPU_UUID:?}" ./smoke.sh pi05 pour_liquid_into_cup 6410
CUDA_VISIBLE_DEVICES="${GPU_UUID:?}" ./smoke.sh wallx pour_liquid_into_cup 6420
```

需要长时间使用服务时，在已分配单卡的 Slurm 作业里运行对应 `serve` 方式，沿用 Slurm 的 `CUDA_VISIBLE_DEVICES`。`serve` 前台启动，默认绑定 `127.0.0.1`。给 π0.5 每个客户端独立实例与端口，旧测试观察到共用 `observation_window` 会使多客户端动作串扰。

```bash
./policy.sh pi05 serve pour_liquid_into_cup 6410
./policy.sh wallx serve pour_liquid_into_cup 6420
```

启动器接受 `POLICY_DATA_ROOT`、`POLICY_HOST`、`PI05_SOURCE`、`PI05_CHECKPOINT`、`PI05_TOKENIZER`、`WALLX_SOURCE` 和 `WALLX_CHECKPOINT` 覆盖默认落点。π0.5 沿用旧活跃实例的 `XLA_PYTHON_CLIENT_MEM_FRACTION=0.40`，WallX 沿用 `WALLX_VISION_ATTN_IMPLEMENTATION=sdpa`。显式预检后，π0.5 将已迁移的 tokenizer 放入私有 OpenPI 缓存，OpenPI 的目录权限初始化发生在该缓存里。

## 新机验证证据

- `logs/check-pi05.log` 记录实际入口、配置与 adapter 导入，机器人动作维度 `{arm_dim: [6, 6], ee_dim: [1, 1]}`，以及回环 WS 的 `reset/update_obs/get_action`、RGB 校验和固定响应 `[1.0, 2.0]`。
- `logs/cuda-pi05.log` 记录 dev GPU7 RTX 4090（SM 8.9）上的 Torch dot 和 JAX JIT dot 都等于 14，JAX BF16 卷积输出 `(1, 1, 6, 6)` 且值为 9，编译 HLO 选用了 cuDNN。测试起止均为 1 MiB 显存。
- `logs/check-wallx.log` 记录 Python 3.10.19、Torch 2.10.0+cu128、CUDA 12.8、CXX11 ABI=True、`uv pip check` 的 134 个包兼容、真实 adapter / Keyframe Memory / Qwen3.5 VLA / 两个旧扩展成功导入，以及回环 WS `reset/infer` 的 RGB 校验和固定响应。
- `logs/cuda-wallx.log` 记录 dev GPU7 上 FlashAttention BF16 输出 `(1, 64, 4, 64)`，与 Torch SDPA 最大绝对误差 0。WallX `silu_and_mul` 和 `pos_embed_interp` 使用各自编译扩展，`pos_embed_interp` 与预期逐位一致。
- `logs/cuda-wallx-fla.log` 和 `logs/cuda-wallx-fla-warm.log` 记录 Qwen3.5 使用的 FLA/Triton GatedDelta prefill，输出 `(1, 64, 1, 64)` 并全等于预期 `0.125`。冷启动首次在 55 秒时限附近产出正确结果，热缓存复测 7 秒并完成清理。
- `logs/wallx-abi-files.log` 记录两个 WallX 扩展和 FlashAttention 的 SHA256、ELF 依赖与 CPython SOABI。WallX 的 Torch 库硬链接计数为 2。
- π0.5 的 Torch 从新集群缓存离线命中，`libtorch_cpu.so` 的硬链接计数为 17。`uv pip check` 仍会列出精简版 LeRobot 未装的训练/录制依赖，以及其 `hub` 和 `packaging` 版本范围差异。实际使用的 `lerobot.datasets.lerobot_dataset` 已随策略导入验证。

### WallX 权重短测

2026-11-25 11:44–11:48 中国标准时间，dev GPU7 跑 `pour_liquid_into_cup`。`logs/model-wallx.EHofYd/` 保存了四项证据。

- `server.log` 显示读取了 step 14500 的实际 safetensors，加载了 252 个 refiner twin tensors，主干用 SDPA，视觉塔用 FlashAttention 2。服务就绪配置为 `chunk=32 replan=16`。
- `health.log` 显示启动约 225 秒后，Python PID 2372679 在 `127.0.0.1:6420` 监听。
- `probe.log` 是真实 WS 请求返回。动作为有限的 `(32, 16)`，范围 `[-0.1077369, 0.9999987]`，客户端 keyframe memory 更新到 frame 4，含 `ring_plan`。含首次 JIT 的请求耗时 `54.164 s`。
- `gpu.log` 记录服务就绪 `13,586 MiB`，一次推理后 `15,064 MiB`，两次采样最大值 `15,064 MiB`。脚本退出后端口已关闭，GPU7 回到 `1 MiB`。

### π0.5 权重短测

2026-11-25 11:50 中国标准时间，dev GPU7 跑 `pour_liquid_into_cup`。`logs/model-pi05.12Y4mf/` 保存监听状态、动作以及显存记录，`logs/assets-pi05.log` 记录 18 件 checkpoint 共 `12,440,992,402 B` 和两份校验值。

- `health.log` 显示启动 14 秒后，Python PID 2382541 在 `127.0.0.1:6410` 监听。
- `probe.log` 是实际 WS `reset/update_obs/get_action` 返回的 `(50, 14)` 有限 joint 动作，左右臂各 6 维、夹爪各 1 维。值域 `[-0.1566640, 0.9729035]`，含首次 JIT 的请求耗时 `15.671 s`。
- `gpu.log` 记录模型就绪 `19,796 MiB`，推理后 `19,822 MiB`，两次采样最大值 `19,822 MiB`。

两套短测结束后复核确认 PID `2372679` 和 `2382541` 已退出，`6410` 和 `6420` 无监听，GPU7 无计算进程，显存 `1 MiB` / 利用率 `0%`。显存最大值取模型就绪和推理后两次 `nvidia-smi` 进程采样，瞬时峰值未测。

## 迁移来源

旧两个节点共享 `/mnt/public`。旧源项目根为 `/mnt/public/hhx/Sim`。下列 checkpoint 和资产在新数据根保留同样的相对路径。

- π0.5 使用 `pi05_ckpt/RoboDojo-sim-arx_x5-joint-0/59999`，包括 `_CHECKPOINT_METADATA`、Orbax `params/` 与 `assets/arx_x5_sim/norm_stats.json`。tokenizer 为 `pi05_cache/big_vision/paligemma_tokenizer.model`，4,264,023 B，MD5 `1420adc9856720a559e8a87284b195e2`。模型来自 ModelScope `RoboDojo-Benchmark/RoboDojo`。
- π0.5 使用 RoboDojo 工作树的 `projects/RoboDojo/XPolicyLab/policy/Pi_05/openpi`，训练配置 `pi05_base_aloha_full_sim_arx-x5_seed_0`，资产 ID `arx_x5_sim`。旧目录为同步副本，没有 Git 元数据。其关键源文件和本地 RoboDojo `f57e1633ffed59761bc8e568cfe7530c4b33381c` 及 XPolicyLab `5d0be1499634d3176258c8f2e31f5fe816497b0a` 工作树相符。本地工作区、旧端和新端的 OpenPI model/client 69 个 Python 文件树 SHA256 同为 `6d18e556d3f7c902b8607d8ed5361c6b71ba3da5b3a8d012a7f2e041c84f4025`。旧和新 OpenPI `uv.lock` SHA256 同为 `2ffa14b9cb4c46791b11785cab6a003cca70fa696f8db3af52fc6e745a15b1e8`。
- WallX 使用旧运行副本 `v2/takeover_restore/wallx_run`。其中 `wall-x` 源自 `StarrickLiu/wall-x`，提交 `39fa65b9c9e95b0316db0fc9dbe41211e3a0d4cc`。XPolicyLab 提交为 `8ab86c35d1f2b5c62cf2e59381fba4ef9b537df8`，`policy/WallX/` 为单独迁移的 adapter。旧 `deploy.yml` 设 `ws_ping_interval_s=30.0` 和 `ws_ping_timeout_s=600.0`。 旧和新 WallX 服务、adapter、工具与 `wall_x` 共 223 个 Python 文件树 SHA256 同为 `502a1745b4ce8a7429d7d2cd95c22a6dfdf9dbf7f4de6793f23d93cb88c374af`。
- WallX 模型仓为 `x-square-robot/wall-oss-1.0-lite-robodojo`，整个目录为 `v2/takeover_4090/ckpts/wall-oss-1.0-lite-robodojo`。入口接收其 `checkpoint/` 子目录，其中 `model.safetensors` 为 24,433,177,504 B，旧 `CKPT_READY` 的 SHA256 是 `771b82f375eedcd55a24f5a5327a2dab6b84daf142be025f7faa1fd1146a8940`。保留同级 `assets/processor` 和 checkpoint 内的 normalizer、配置及步数文件，模型从本地 processor 路径加载。
- VPP2 在旧共享卷可见策略源码 `projects/RoboDojo/XPolicyLab/policy/VPP2` 以及作业记录 `v2/takeover_vpp2`。旧 node1 仍有 `127.0.0.1:19960` 历史监听记录。旧 A100 独立卷记录的 ModelScope `haodong123/VPP2` 权重目录为 `/mnt/public/hhx/projects/RoboDojo/XPolicyLab/policy/VPP2/checkpoints`，包含 `Wan2.1-I2V-14B-480P` 和 `joint2b_s100000`，旧实例约 50.1 GB 显存。
