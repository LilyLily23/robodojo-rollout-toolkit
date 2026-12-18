# NVIDIA FLORA 任务指令

以下句子逐字取自 dev113 上的历史 JSONL 作业。作为 `task` 传入 Dense 的 `dense_messages(task, window)`，三机位作为 `videos`。系统及用户模板由 [固定版本 upstream core.py](https://github.com/NVIDIA/Flora/blob/129a2ada74c526ee4692f3d1b111bea6ca19d5b7/rewarder/batch_utils/core.py#L505) 组装。

| 任务 | 历史 task 文本 |
| --- | --- |
| `build_tower` | Build a tower using the wooden blocks and wooden boards. |
| `fold_clothes` | Fold the clothes neatly. |
| `make_kong` | Wait for the opponent to discard a tile, then declare a kong with the matching tiles. |
| `pour_liquid_into_cup` | Pour the liquid from the bottle into the cup. |
| `put_bottles_into_dustbin` | Pick up the bottles and throw them into the dustbin, using handover when needed. |
| `stack_bowls` | Stack the three bowls together. |

搭塔专项脚本使用 `Build a tower from blocks and flat boards, keeping the placed structure supported.`。[专项源码](../flora/tower-monitor/race-3/flora_e.py)
