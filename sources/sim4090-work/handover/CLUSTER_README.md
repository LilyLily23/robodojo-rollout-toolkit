# GPU 集群使用说明

集群共 5 台机器，每台 8 张 RTX 4090（48 GB 显存）、2 颗 Xeon 8570（112 核224线程）、512 GB 内存。


| 机器          | 用途                                | 登录     |
| ----------- | --------------------------------- | ------ |
| dev         | 开发机：写代码、装环境、调试，8 张卡直接用            | 所有人    |
| node1–node4 | 计算节点：在 dev 上通过 Slurm 提交任务（见第 5 节） | 不能直接登录 |


## 1. 账号与登录

找管理员开账号，管理员会告诉你初始密码。

```bash
ssh -p 65301 <用户名>@112.49.20.163
```

第一次登录后请马上用 `passwd` 改掉初始密码。没有 `sudo` 权限，需要装系统软件时找管理员。

## 2. 存储

所有机器挂载同一个共享文件系统 `/shared`（CephFS，约 30 TB 可用）。在任何一台机器上看到的都是同样的内容。


| 目录                         | 谁能访问             | 配额     | 放什么                              |
| -------------------------- | ---------------- | ------ | -------------------------------- |
| `/shared/home/<你>`（就是 `~`） | 只有你自己            | 100 GB | 代码、配置、Python 环境                  |
| `/shared/public/<你>`       | 所有人可读写，只有所有者可以删除 | 2 TB   | 实验输出、checkpoint、大数据、要给别人的东西      |
| `/shared/data`             | 所有人可读写，只有所有者可以删除 | 不单独限制  | 公共数据集、模型权重，建议按 `data/<数据集名>/` 组织 |


- **public 和 data 带 sticky bit**：谁放的文件只有谁能删改；`public/<你>` 的主人可以删除别人放进来的文件。
- **public 是公开的**，不要放密钥、token、账号密码。
- **互传数据**：把文件放进对方的 `/shared/public/<对方>/`，或者放在自己的 public 里让对方来拿。
- **home 每天自动快照，保留 7 天。** 误删的文件可以从 `~/.snap/` 下对应日期的目录里自己复制回来。public 和 data 没有快照，删了就没了。
- 配额满了会写入失败。用 `cdu` 查看占用（见下文）。

### 查看目录大小：用 `cdu`，不要用 `du`

`du` 要逐个访问文件，在共享盘上非常慢，还会拖慢所有人。`cdu` 直接读取文件系统记录的统计值，瞬间出结果：

```bash
cdu                 # 当前目录下每一项的大小和文件数
cdu ~ ~/Projects    # 指定目录
```

## 3. 环境：用 uv 和 pixi

集群统一用 [uv](https://docs.astral.sh/uv/) 管理 Python，已经全局配置好，**不需要任何设置**：

- **共享下载缓存**：同一个包全集群只下载一次，装环境很快。
- **硬链接安装**：环境里的包文件链接到缓存，几乎不占你的配额（一个 19 GB 的 Isaac 环境只算几百 MB）。
- **可用的 Python**：3.8 到 3.14 都已装好，`uv venv -p 3.11` 或在项目里 `requires-python` 指定即可。需要其他版本找管理员。

常用操作：

```bash
uv init myproj && cd myproj && uv add torch     # 新项目
uv sync                                         # 按 uv.lock 装环境
uv run train.py                                 # 在项目环境里运行
uv venv -p 3.12 .venv && uv pip install xxx     # 不用项目文件的临时环境
```

**几条规则：**

1. **用** `uv pip`**，不要用** `pip`**。** pip 不走共享缓存，会重新下载、复制一遍。
2. **不要修改环境里 site-packages 下的文件。** 这些文件和别人共用，已设为只读，改会报 Permission denied。要改第三方包的源码，clone 下来用 `uv pip install -e <路径>`。
3. **不要自己改 uv 的缓存位置或链接模式**（`UV_CACHE_DIR`、`UV_LINK_MODE`），否则就用不上共享缓存了。

**需要 conda 包时用 pixi。** 只有 conda 才有的包或非 Python 依赖（特定系统库、编译工具链等）用 [pixi](https://pixi.sh)，已经全局装好并配置：和 uv 一样，同一个 conda 包全集群只下载一次，环境里的文件硬链接到共享缓存；PyPI 依赖走上面 uv 的共享缓存；conda-forge 自动走清华镜像。

```bash
pixi init myproj && cd myproj
pixi add python=3.12 numpy        
pixi run python train.py
```

规则和 uv 一样：不要修改环境（`.pixi/envs`）里的包文件；不要运行 `pixi clean cache`；不要设置 `PIXI_CACHE_DIR`。用系统的 pixi，不要自己再装一份或 `pixi self-update`，升级找管理员。

**在 Slurm 作业里用 pixi**：先在 dev 上装好环境（`pixi install`），作业里只用 `pixi run`。

**系统 CUDA**：系统里没有装 CUDA toolkit。PyTorch 等包会自带对应的 CUDA 运行库；需要 nvcc 编译扩展时，在环境里装与 torch 对应版本的 `nvidia-cuda-nvcc-cu12`。驱动是 580 系列（支持到 CUDA 13.0）。

**启动速度**：第一次在某台机器上启动一个大环境会慢一些（`import torch` 约 10 秒，Isaac Sim 约 70–80 秒），之后再启动就接近本地盘（约 2 秒 / 20 秒）。

## 4. 使用 GPU

- dev 上的 8 张卡没有调度，大家共用；剩下的 4 个节点 32 张卡使用 `slurm`。
- 用 `gpus` 看集群中每张卡的显存、利用率和使用者；`nvitop` 看本机进程细节。
- 用 `CUDA_VISIBLE_DEVICES=3 uv run ...` 选择空闲的卡，不要默认占满所有卡。
- **dev 只用于调试和短任务。** 长时间训练、大批量仿真请用 Slurm 提交到计算节点（第 5 节）。

## 5. 计算节点：Slurm

node1–node4 共 32 张卡，在 dev 上用 Slurm 提交任务。任务在计算节点上以你的身份运行，看到的 `/shared`、Python 环境、环境变量都和 dev 上一样，结果直接写到共享盘。

### 规则

- 排队顺序按**公平份额**：最近用得多的人优先级会暂时降低。
- 用量按**申请量 × 时长**计算，不看实际用了多少：申请了不用也算你的。每个任务按它占一台节点的比例计费，取 GPU、CPU、内存里占比最大的那项。可以用 `sshare -u $USER` 看自己的用量和公平分。
- 不要申请远多于需要的资源，别人会因此排队。
- 节点出问题（掉卡、Xid 报错）时会自动停止接收新任务，管理员处理后恢复。

### 每个任务要说明需要多少资源


| 资源       | 怎么申请                            | 说明                                                                  |
| -------- | ------------------------------- | ------------------------------------------------------------------- |
| 整张 GPU   | `--gres=gpu:N`                  | 独占 N 张卡，适合训练                                                        |
| GPU 的一部分 | `--gres=shard:N`                | 每张卡分成 24 份（约 2 GB 显存一份），多个任务共用一张卡，适合仿真、推理等小任务。**显存不做强制隔离**，请按实际用量申请 |
| CPU      | `-c N`                          | 按线程计。任务只能用分到的 CPU                                                   |
| 内存       | `--mem=NG`                      | **超出会被直接杀掉**（OUT\_OF\_MEMORY），宁可多申请一点                               |
| 时长       | `--time=小时:分:秒` 或 `--time=天-小时` | 默认 1 天，最长 7 天，到时间会被结束                                               |


不写时的默认值：1 个 CPU，每个 CPU 配 2 GB 内存；申请 GPU 时每张卡默认配 12 个 CPU。不申请 GPU 的任务看不到任何显卡。

**推荐值**（来自实测，可按自己的任务调整）：


| 任务                         | 申请                              |
| -------------------------- | ------------------------------- |
| Isaac Sim headless 仿真（单场景） | `--gres=shard:2 -c 2 --mem=4G`  |
| Isaac 带渲染 / 相机数据采集         | `--gres=shard:6 -c 4 --mem=16G` |
| 纯 CPU 脚本                   | `-c 2 --mem=4G`                 |
| 单卡训练                       | `--gres=gpu:1 -c 12 --mem=48G`  |
| 8 卡训练（整台机器）                | `--gres=gpu:8 -c 96 --mem=400G` |


### 常用命令

```bash
srun --gres=shard:2 -c 2 --mem=4G uv run sim.py  # 直接运行
srun --gres=gpu:1 -c 12 --mem=48G --pty bash     # 交互式运行
sbatch job.sh                                    # 提交后台任务
squeue --me                                      # 我的任务
```

`job.sh` 示例：

```bash
#!/bin/bash
#SBATCH --job-name=train
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH --mem=48G
#SBATCH --time=2-00:00:00
#SBATCH --output=/shared/public/%u/logs/%x-%j.out   # 日志位置（目录要先建好），%u 用户名 %x 任务名 %j 任务ID
cd ~/Projects/myproj
uv run python train.py
```

### 怎么估资源

不用一开始就很准：先按上面的推荐值跑一次，结束后 `seff <任务ID>` 看实际用量，再调整。

```
CPU efficiency: 36% of 2 CPUs (on average 0.7 CPUs busy)
Memory: peak 2.3 GiB of 8.0 GiB requested (29%)
```

GPU 显存用 `nvitop` 或在程序里打印 `torch.cuda.max_memory_allocated()` 估计，每 2 GB 申请 1 份 shard。

## 6. 查看集群负载

**当前状态**：在 dev 上运行 `gpus`，显示每台机器的 CPU/内存分配，每张卡的显存、30 秒内的平均和最高利用率，以及卡分给了哪个任务、哪个用户（dev 上显示卡上进程的用户）。

**历史曲线**：Grafana 网页，保存最近 1 年的数据。不对公网开放，通过 SSH 隧道访问：

```bash
ssh -p 65301 -L 3000:localhost:3000 <用户名>@112.49.20.163     # 在自己电脑上运行，保持连接
```

然后在浏览器打开 [http://localhost:3000](http://localhost:3000)，不用登录。

- **集群概览**（首页）：GPU 利用率、每人分到的 GPU 和 CPU、排队情况、共享盘容量和读写。
- **用户用量**：选一个时间范围（默认过去 7 天），列出每人申请和实际用掉的 GPU 卡·时、CPU 核·时、内存 GB·时（实际用量包括 dev），以及每人现在的硬盘用量。
- **机器详情**：单台机器的 CPU、内存、网络、磁盘细节。

**任务记录**：`sacct`、`seff` 查单个任务；`sreport` 按人统计机时，例如 `sreport -t hours --tres=gres/gpu user top start=2026-11-01`（按 GPU 小时排序）。任务记录保留 1 年。

## 7. 网络

- **外网**：所有 HTTP/HTTPS 流量默认通过 dev 上的代理，分摊到 5 台机器的外网出口（已写在全局环境变量里，不需要设置）。国内镜像下载约 50 MB/s，官方 PyPI 约 20 MB/s。
- **GitHub**：HTTPS 访问不了，SSH 可以。用 `git clone git@github.com:...`，并把集群上 `~/.ssh` 里的公钥加到你的 GitHub 账号。
- **HuggingFace**：官网不能直接访问，用镜像：`export HF_ENDPOINT=https://hf-mirror.com`。
- **pip 镜像**：带 `uv.lock` 的项目请用默认的官方 PyPI；临时安装可以加 `--index-url https://mirrors.aliyun.com/pypi/simple/`。
- 代理出问题时，可以临时 `unset http_proxy https_proxy` 直连（每台机器单独 100 Mbps）。

## 8. 常用工具

已经装好：`tmux`、`vim`、`nano`、`htop`、`btop`、`nvitop`、`nvtop`、`rg`、`fdfind`、`jq`、`ncdu`、`rsync`、`git`、`git-lfs`、`gcc/g++`、`cmake`、`ffmpeg` 等。需要别的系统软件找管理员。

## 9. 出问题时

- 配额满：`cdu ~` 看看哪里大，把大文件挪到 `/shared/public/<你>/`。
- 环境装不上、包报权限错误：先确认没有改过 uv 相关的环境变量，再找管理员。
- 误删 home 里的文件：去 `~/.snap/` 里找。
- 任务一直排队：`squeue --me` 看 REASON 列（Resources=资源不够在等，Priority=前面有优先级更高的任务）。
- 任务被杀：`sacct -j <任务ID>` 看 State，OUT_OF_MEMORY 是内存申请少了，TIMEOUT 是超时了。
- 其他问题（GPU 掉卡、机器卡死、需要装软件）：联系管理员。