# 开发作业记录

所有正式开发回放使用相同的 28 条头部录像和控制步映射。输入索引 SHA-256 为 `3d5d9d9d1a56f471f6ab01704ecf0a1c4d0f7033fc9b9df1bb46c01987772157`，匿名 manifest 为 `d68eaf88b3a1dc5404997c0db1939f4928eeee9dd08ad50c87e6a9b5bfc31a3e`，逐视频指纹清单为 `6f046479634cc464ed5e6015798b2ea5c46c5fdca0f8b739354f1a7011acf974`。A100 复核 56 个头部视频和帧步文件 SHA-256 全部一致。 [清单](evidence/development-input-manifest.json) · [逐视频指纹](evidence/development-input-provenance.json)

| 设备 | 作业 | 状态和输入 | 记录 |
| --- | --- | --- | --- |
| 本地 RTX 4090 48 GiB | `bash-d960a371424541ef` | 6 条既有 train canary，原短窗，packet-causal。完成 71 个分数。 | [摘要](evidence/omni-local-4090-train-canary-baseline-wallx/summary.json) |
| 本地 RTX 4090 48 GiB | `bash-7c252aa8aa214f03` | 同一 6 条 train canary，开启上游 FLA hook。完成 71 个分数。 | [摘要](evidence/omni-local-4090-train-canary-fla/summary.json) |
| 本地 RTX 4090 48 GiB | `local-4090-baseline-2836074` / `bash-1d7c68cb3ba04a68` | 28 条开发，原版 OmniJev，5 步时钟。完成 5,178 个分数并通过逐请求核验。 | [运行日志](evidence/local-4090-development-omni-base.log) · [预测](evidence/development-omni-base/predictions.jsonl) · [摘要](evidence/development-omni-base/summary.json) |
| 本地 RTX 4090 48 GiB | `star-MS-omni-3064779` / `bash-db40738d79f34391` | 28 条开发，单前向和逐步检查新帧。完成 7,178 个分数并通过逐请求核验，同作业随后完成 16 点 GPU 同输入对照。 | [运行日志](evidence/local-4090-development-omni-single-fresh.log) · [预测](evidence/development-omni-single-fresh/predictions.jsonl) · [摘要](evidence/development-omni-single-fresh/summary.json) · [同输入对照](evidence/omni-single-equivalence-cuda.json) |
| 旧 A100-SXM4 80 GiB 卡 4 | `flora-race170-2368627` / `bash-a3027649ad244c3e` | 28 条开发输入已部署。初始化时 Unix socket 路径超过 107 字符，结束于首条评分前。 | [初次日志](evidence/a100-flora-terminal.log) |
| 旧 A100-SXM4 80 GiB 卡 4 | `flora-race170-2368837` / `bash-3f9a3ee1646a46c2` | 相同 28 条开发输入。切换至独立短 `TMPDIR`，隔离编译缓存。完成 2,586 个分数并通过逐请求核验。远端输出 `/mnt/public/_flora_scratch/tower-race170.rDBRHG/flora-terminal-r2`。 | [运行日志](evidence/a100-flora-terminal-r2.log) · [Terminal 预测](evidence/development-flora-terminal/predictions.jsonl) · [摘要](evidence/development-flora-terminal/summary.json) · [回退预测](evidence/development-flora-regress.jsonl) |

第一轮本地尝试 `bash-3321d606821a44e1` 用了 Miniconda 根解释器的旧版 `huggingface_hub`，导入失败。随后使用既有 `wallx` 解释器与已隔离的 Transformers/PEFT 覆盖验证成功。可复跑入口记录于 [README.md](README.md)。

A100 运行仍在旧主机时，可独立取回完整结果并复算，不需要重新发送输入。

```bash
track=benchmark/tracks/vlm/race-170
remote=/mnt/public/_flora_scratch/tower-race170.rDBRHG/flora-terminal-r2
ssh_opts='ssh -o BatchMode=yes -o ConnectTimeout=6 -o StrictHostKeyChecking=yes -o UpdateHostKeys=no'
$ssh_opts dev113 "test -s '$remote/summary.json'"
rsync -a -e "$ssh_opts" "dev113:$remote/" "$track/evidence/development-flora-terminal/"
/usr/bin/python3 -B "$track/prefix_regress.py" "$track/evidence/development-flora-terminal/predictions.jsonl" \
  --output "$track/evidence/development-flora-regress.jsonl"
```
