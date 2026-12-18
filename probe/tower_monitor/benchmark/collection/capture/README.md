# 搭塔 π0.5 白盒采集

把本目录复制到新集群的独立目录。运行时复用现有 `.venv-pi05`、`.venv-sim`、RoboDojo 源码和 r1124 farm。启动器读取并校验上游修改点，在内存中加载采集代码。策略缓存、仿真运行状态和新 episode 都写到采集专用目录。

## 作业内启动和采集

以下命令由持有一张已分配 GPU 的作业执行。服务监听本机 `127.0.0.1`，同一服务可以复用给该作业的多个 episode。`serve.sh` 的 PID 是策略进程 PID。可以轮询 `ready` 等待服务加载，成功时最后一行输出策略版本和 checkpoint 信息。

```bash
capture=/path/to/capture
port=16410
bash "$capture/serve.sh" "$port" >"$policy_log" 2>&1 &
policy_pid=$!
bash "$capture/serve.sh" ready "$port"

bash "$capture/rollout.sh" \
  --round r03 --selector 0 --layout 12 --policy-seed 3141592653 \
  --server "$port" --out "$round_output_root"

sim_python=/shared/home/hehexie/Projects/Sim/.venv-sim/bin/python
"$sim_python" -B "$capture/validate.py" \
  "$round_output_root/build_tower/selector0/layout12" --media
```

- `--round` 是 1–64 字符的标识，首字符为字母或数字。`--policy-seed` 是 `0` 到 `4294967295` 的整数。数组清单为每个 `(round, selector, layout)` 指定 seed，复跑同一格时复用该 seed。selector 继续选原布局集，仿真继续执行 `env.reset(seed=[layout])`。
- `--out` 指向新采集根。每轮使用独立根，也可每格指定一个根。现用仿真输出命令固定为 `build_tower`、单 layout、headless、三相机且逐步记录 `objstate`。`--dev-gpu GPU` 使用原 sim launcher 的 dev 实机覆盖参数。
- 成功后发布目录为 `build_tower/selectorN/layoutM/`。同一根内的同一 selector 和 layout 使用互斥锁。原 farm 写完文件并关闭环境后，在 Isaac 关闭应用前核验和发布，避免应用关闭时直接结束进程。已经提交的格只有在身份相同且核验通过时才返回成功。异常或中断的数据留在 `.capture-staging`，可用相同输出根重试。`validate.py --media` 检查媒体和真值文件存在，视频解码与真值长度单独验收。

## 环境变量

| 变量 | 契约 |
|---|---|
| `SIM_PROJECT_ROOT` | 集群项目根，默认 `/shared/home/hehexie/Projects/Sim` |
| `SIM_DATA_ROOT` | 集群数据根，默认 `/shared/public/hehexie/Sim` |
| `PI05_SOURCE`、`PI05_PYTHON` | 策略源码根和 Python，可指定相同版本的镜像。默认 `$SIM_PROJECT_ROOT/projects/RoboDojo` 和 `$SIM_PROJECT_ROOT/.venv-pi05/bin/python` |
| `POLICY_DATA_ROOT` | 策略数据根，默认沿用 `SIM_DATA_ROOT` |
| `PI05_CHECKPOINT`、`PI05_TOKENIZER` | 同一固定 checkpoint 和 tokenizer 的副本位置。默认 `$POLICY_DATA_ROOT/pi05_ckpt/RoboDojo-sim-arx_x5-joint-0/59999` 和 `$POLICY_DATA_ROOT/pi05_cache/big_vision/paligemma_tokenizer.model` |
| `CAPTURE_POLICY_CACHE` | 策略私有缓存。默认 `$SLURM_TMPDIR`、`$TMPDIR` 或 `/tmp` 下按用户和作业区分的目录 |
| `XLA_PYTHON_CLIENT_MEM_FRACTION` | 默认 `0.40`，按原服务契约继承调用方覆盖 |
| `RD_ROOT`、`CAPTURE_STOCK_FARM` | 仿真 RoboDojo 根和原 farm driver，默认 `$SIM_PROJECT_ROOT/projects/RoboDojo` 和 `$SIM_DATA_ROOT/v2/farm_r1124/ops/farm_rollout_r1124.py`。原 driver 所在目录仍负责提供 `objstate`、`obs_shrink` 等动态依赖 |
| `CAPTURE_SIM_STATE_ROOT` | 原仿真 launcher 的缓存和日志根，默认 `$out/.capture-sim-state`，可让多个作业共用同一采集专用根 |
| `RD_OBS_SHRINK` | 原传输下采样，默认 `1` |
| `RD_PI0_SAMPLES` | 默认 `1`。`0` 和 `1` 都只执行主推理，`2` 至 `32` 额外保存 `K-1` 个动作候选 |

## 查询与数据格式

用固定 `RoboDojo-sim-arx_x5-joint-0/59999`、`pi05_base_aloha_full_sim_arx-x5_seed_0` 和 `arx_x5_sim` 归一化。服务发出就绪前校验 checkpoint 元数据、OCDBT manifest、norm stats 和 tokenizer 的 SHA-256，记录这些摘要以及部署配置、上游策略代码和采样器摘要。每个 episode 的 `episode.json` 顶层记录 `round`、`selector`、`layout`、`policy_seed`、`sim_layout_seed` 和 `policy`，并在 `capture` 下记录 episode UUID、query 数和 farm 源码摘要。

`capture_infer` 通过 stock WebSocket CALL 接收一份观测和同一 episode 的 query 标识，回传已解包的 joint 动作、hidden 和配对摘要。`query_step` 是请求前已执行的控制步数，从 0 开始。主推理从 `jax.random.key(policy_seed, impl="threefry2x32")` 复现原 `Policy.infer` 的逐次 `split` 序列，服务重启、RPC 重试及多个 episode 交错均不消耗其他 episode 的 key。额外抽样通过独立域的 `fold_in` 派生。

hidden 取自同一次主推理的最后一次去噪，读取动作专家最后层给 `action_out_proj` 的 horizon token。采集版仅加一个 token 张量到原 `jax.lax.while_loop` 的 carry，循环结束沿 token 轴做 float32 均值池化。动作仍走原 `Policy.infer` 的输入和输出变换及 RoboDojo joint 解包。

| 文件 | 输出 |
|---|---|
| `record/chunks.npz` | stock 字段 `chunks[Q,50,14]` float64、`query_step[Q]` int64、`chunk_age[Q]` int64、`score[Q]` float64。列序为左右臂各 6 维、左右夹爪各 1 维。`executed_count[Q]` 记录各 chunk 真正下发的前缀长度，episode 结束可截断最后一段 |
| `record/whitebox.npz` | 同一批 `query_step[Q]`、`hidden[Q,1024]` float32，K 大于 1 时另有 `action_samples[Q,K,50,14]` float32，第一条为主动作 chunk |
| 两个 NPZ | `query_index`、`rpc_request_id`、`pair_sha256`、`meta_json`，可逐 query 对照。摘要覆盖规范化的 query 标识、完整 joint chunk 和 pooled hidden |
| 其他 stock 输出 | `traj.npz`、`objstate.npz`、`rollout_cam_*_{success,fail}.mp4`、`record/qNNNN_cam_*.jpg` |

`validate.py` 检查身份、所有字段的长度和类型、RPC ID 唯一性、两个 NPZ 的 query 和摘要一致性，并重新计算每对动作和 hidden 的摘要。它使用 `executed_count` 逐元素比较动作段的有效前缀和 `traj.npz` 的 `action_*` 列，核对实际进入 `env.take_action` 的命令。全部通过时输出含身份、shape、query 数和实际步数的 JSON，失败退出 1。

## 数值门与本机测试

可用已分配 GPU 的独立进程运行固定 noise 数值门。默认观测是合成三相机和机器人状态。可用 `--obs OBS.npz` 传入真实输入，字段为 float32 `state[14]`，三张 uint8 RGB `cam_high`、`cam_left_wrist`、`cam_right_wrist`，以及 Unicode 标量 `instruction`。`state` 按原 π0.5 编码顺序，依次左臂、左夹爪、右臂、右夹爪。门限默认为 `1e-5`，可用 `--max-abs 0` 明确要求逐位一致。输出分别报告原生动作和输出变换后动作的 max/mean 绝对差、精确比较结果及 hidden norm。

```bash
bash "$capture/serve.sh" compare
```

本机真实 checkpoint `59999` 的 JAX 0.5.3 CPU 对照已通过。使用相同观测和 noise seed `2718` 时，原生 `[1,50,32]` 和输出变换后 `[50,14]` 动作逐元素一致，两者最大绝对差均为 `0`。池化 hidden 为 1,024 维，L2 norm 为 `5.79556465`。

真实权重也通过了 CPU WebSocket 短测。两次查询落盘得到 `[2,50,14]` 动作和 `[2,1024]` hidden，按合成 54 步 `traj` 校验末段 4 步。两个相邻 seed 的主动作最大差为 `0.943299`。相同 seed、观测和 query 下，K 为 1 和 2 的主动作与 hidden 均逐元素一致。两项 CPU 验证使用合成观测。

本机小模型回归测试使用原 OpenPI 循环和原 WebSocket client/server/codec。测试覆盖 uint32 seed 上界、原 RNG 序列、跨连接交错、重复查询、K 开关、末段命令对齐，以及 hidden 和 traj 篡改拒绝。另用相同的远端 r1124 driver 和 CPU 仿真替身完整走了一次采集，验证 selector 与 layout seed、暂存后发布、同 seed 复用和不同 seed 拒绝覆盖。关闭回归用子进程 `os._exit(0)` 模拟 Isaac 硬退出，覆盖关闭前发布和缺一机位时保留暂存。

```bash
rd=/media/star/Work/Sim/projects/RoboDojo
pi=$rd/XPolicyLab/policy/Pi_05/openpi
export PYTHONPATH="$capture:$rd:$rd/XPolicyLab:$pi/src:$pi/packages/openpi-client/src"
CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu \
  /media/star/Work/Sim/pi05_env/bin/python -B -m unittest -v test_capture test_farm
```
