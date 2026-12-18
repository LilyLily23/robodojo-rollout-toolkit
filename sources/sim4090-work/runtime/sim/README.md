# RoboDojo 仿真环境

从 `~/Projects/Sim` 运行以下命令。`setup.sh` 用系统 uv 创建 `.venv-sim`，优先从集群共享缓存安装。环境的依赖版本记录在 `requirements-isaac.txt`、`requirements-cu128.txt` 和 `requirements-pypi.txt`。最后一步从 `projects/robodojo-x1pro/third_party` 安装六个 IsaacLab 扩展及 cuRobo。可编辑安装所需的临时构建元数据在 `runtime/sim/sources`，Python 源码和扩展数据通过符号链接读取迁入工作树。

```bash
cd ~/Projects/Sim
runtime/sim/setup.sh
```

环境包含 CPython 3.11、Isaac Sim 5.1.0.0 及 Kit/SDK/PhysX 扩展缓存、PyTorch 2.7.0+cu128、IsaacLab 核心扩展 0.54.3 和 cuRobo v2 源码。旧生产发布源码为 `564b0935ccece118b16aa786d6dc55ba304f3853`，IsaacLab 为 `afca7b09d60d8beb9c1cb28b43066499940b969b`，cuRobo 为 `d17b54ce32cba095c0b000c4c58777075d11de0e`。单独导入 Warp 时使用已固定的 wheel 1.11.0。Kit 启动后加载 Isaac Sim 自带的 Warp 扩展 1.8.2，旧 arm4 生产日志也加载该版本。新环境沿用 Isaac Sim 声明的 NumPy 1.26.0 和 Torch CUDA wheel 声明的 cuDNN 9.7.1.26。IsaacLab 固定 Starlette 0.49.1，`uv pip check` 会报告它超出 Isaac Sim 的 FastAPI 0.115.7 声明范围。

在 dev 用 `gpus` 选一张空卡，然后运行短测。测试启动 IsaacLab、验证 Torch 与 Warp 的 CUDA 计算、读取 arm4 X5 的 USD、推进最小 PhysX 场景并运行一个 cuRobo 正向运动学调用。以 `SIM_SMOKE_PASS` 和命令退出码 0 为通过依据，日志记录在 `runtime/sim/checks`。

```bash
runtime/sim/smoke.sh --dev-gpu "$GPU"
```

计算节点由 Slurm 分配。下面演示验证任务的资源规模。生产规模由相应任务的 CPU、显存、内存和时长需求决定。

```bash
srun --ntasks=1 --gres=shard:2 -c 4 --mem=6G --time=00:03:40 \
  "$PWD/runtime/sim/smoke.sh" --physics-only
```

`runtime/sim/run.sh --dev-gpu "$GPU" /absolute/script.py ...` 在 dev 选择物理卡。Slurm 作业中用 `runtime/sim/run.sh /absolute/script.py ...` 接收调度器分配的一张卡。启动器按 CUDA、Vulkan 的 UUID 匹配渲染索引，通过 `RD_KIT_ARGS` 传给 RoboDojo 入口，CUDA 和 PhysX 使用进程内的 `cuda:0`。自定义 AppLauncher 入口也可以使用 `SIM_KIT_ARGS`。`RD_ROOT` 默认指向 `projects/RoboDojo`。有额外 Python 路径的入口可以通过 `SIM_PYTHONPATH` 显式传入。运行状态和日志放在 `runtime/sim/state` 对应主机、GPU 和 Slurm 作业中，Warp、CUDA、NVIDIA shader 和 Torch 扩展缓存按物理 GPU 复用。

系统提供 NVIDIA Vulkan 驱动和图形库，`/usr/bin/ffmpeg` 提供 RoboDojo 视频写入使用的 `libx264`。cuRobo 由 `cuda-core` 用环境内的 NVRTC 和 CUDA 头文件编译内核。

完整 IsaacLab 渲染体验还依赖 Kit 扩展仓库的 `omni.kit.pip_archive` 和 `isaacsim.asset.importer.urdf` 2.4.31。启动器从 `runtime/sim/kit-extensions` 复用新集群下载的扩展。首次 RTX shader 编译可能长于普通冷启动。

## 本机验证

- dev GPU 6 在 `checks/20261125T110241/smoke.log` 中于 91.817 秒完成 Isaac Sim 启动。Kit 的 Vulkan 表只标记 GPU 6 为 active，Torch CUDA 张量运算和 Kit Warp CUDA 拷贝均通过。这个首次启动日志没有完整场景通过标记。
- Slurm 作业 14029 在 node2 分配一张物理 GPU 的 2 份 shard、4 CPU、6 GB 内存。`checks/node2-20261125T111941-Dipvoq/smoke.log` 记录 CUDA 与 Vulkan 都选择进程内 GPU 0，X5 的 `/X5A` USD 含 10 个关节，GPU PhysX 八步将测试刚体从 z=0.791825 推进到 0.650125，cuRobo 完成 7 自由度正向运动学。检查用时 22.07 秒，峰值 RSS 为 2,888,224 KiB，Slurm 状态为 `COMPLETED`，退出码 0。
- 物理短测完成断言后，Kit 关闭 stage 阻塞到脚本 12 秒清理时限。`SIM_CLEANUP_TIMEOUT` 记录这一行为。通用启动器将关闭行为交给具体应用。完整渲染冷启动曾在 RTX shader 编译期间达到 195 秒看门狗，首轮 `restore-only` 相机输出由集成验证单独确认。
- 启动器保留 HOME。Kit 的便携运行数据、日志与 XDG 路径都写入 `runtime/sim/state`。该版本的 Kit 还会在 HOME 下创建两个空的 `.nvidia-omniverse` 子目录 `logs` 和 `pycache`。
