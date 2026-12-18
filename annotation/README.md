# GPT-6.2 Sol 六任务 A/B 标注 SOP

使用 `gpt-6.2-sol` 和 [标注提示词](../prompts/GPT-6.2-SOL-AB.md)。A 是同一子目标首次出现可见受阻的帧。B 是恢复持续进展的第一帧，未恢复时只保留 A。使用原视频的 0 基帧号。任务细则见 [原始全量 SOP](gpt-6.2-sol/ROBODOJO_6TASK_AB_SOP.md)。

先用 `overview` 做头部全程分镜，再用 `detail` 加密复核三机位。按任务保存 JSONL 台账，核对帧范围、A/B 顺序、终局、覆盖和待核记录。复算历史合并需指定原交付根和新的输出目录。

```bash
python annotation/gpt-6.2-sol/code/workflow.py --batch round03_round04 --delivery "$DELIVERY" replay --out /tmp/rd-ab-replay-r34
```

[历史代码和台账](gpt-6.2-sol/code/) · [批次指南和最终标签](gpt-6.2-sol/reference/)
