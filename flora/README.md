# NVIDIA FLORA 判 E 点 SOP

1. 按 [部署 Runbook](FLORA_RUNBOOK.md) 准备权重、PyAV、vLLM 和 NVIDIA 运行时。dev113 上游源码为 [NVIDIA/Flora 129a2ada](https://github.com/NVIDIA/Flora/tree/129a2ada74c526ee4692f3d1b111bea6ca19d5b7)。
2. 生成含 `id`、`task`、`videos` 的 JSONL。历史机位顺序为左腕、头、右腕。使用 [六任务原指令](../prompts/FLORA.md) 和 [dev113 批次生成脚本](dev113/)。
3. 用 [validate_videos.py](../sources/dev113-sim/v2/tools/validate_videos.py) 完整解码，再用 [flora_resume.sh](../sources/dev113-sim/v2/tools/flora_resume.sh) 分片和续跑。[run_full.sh](dev113/run_full.sh) 执行 Dense 并保存逐帧分数。
4. 按 [历史 E 点规则](../docs/delivery/E_RULES.md) 使用 [compute_E.py](../docs/delivery/scripts/compute_E.py)、[extract_E.py](extract_E.py) 或 [recompute_E_from_segments.py](recompute_E_from_segments.py)。保存视频帧索引、fps 与规则版本。[搭塔专项脚本](tower-monitor/race-3/flora_e.py) 使用专项阈值。
