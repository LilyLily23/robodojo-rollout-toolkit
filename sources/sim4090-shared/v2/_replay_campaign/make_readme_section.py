#!/usr/bin/env python
"""Emit the README §11 section (markdown) from final_summary.json."""
import json
from collections import Counter
from pathlib import Path

camp = Path("/mnt/public/hhx/Sim/v2/_replay_campaign")
s = json.loads((camp / "final_summary.json").read_text())
recs = json.loads((camp / "verify/final.json").read_text())

def g(k, d=0):
    return s.get(k, d)

lines = []
A = lines.append
A("")
A("## 11. arm4 · pour + fold 全量重放重生成（2026-11-23 · `regenerated_replay`）")
A("")
A(f"**一句话**：把 `pour_liquid_into_cup`（145）+ `fold_clothes`（127）= **272 格**"
  f"全部用「恢复接管状态 → 重放录制的专家 suffix → 真判定 → FXAA 全程采集」重跑了一遍，"
  f"**发布 {g('published')} 格**、扣下 {g('withheld')} 格。发布格的原片已 move 到 `_old/`，"
  f"`meta.json` 新增 `rerender` 块，标签 **`regenerated_replay`**。")
A("")
A("### 11.1 这是**新生成的合法 rollout**，不是原 episode 的忠实复现")
A("")
A("切换帧（switch frame）之后**没有 ground truth**：接管时刻的物体状态从未按"
  "`TAKEOVER_CAPTURE_SPEC.md` 采集过。本次重放从 farm 归档 `objstate.npz` 的第 `switch_step` 行恢复"
  "（刚体位置/速度、机器人关节精确），**唯一估计量是液体速度** —— 用归档 40 ms 采样的后向差分"
  "`(P[k]−P[k−1])/0.04` 估计（实测把下一步位置误差 8.124 mm 降到 4.329 mm）。"
  "所以这段视频是**物理自洽、挣到了真判定、画面干净的新数据**，不能当成「把原录像修好了」。")
A("")
A(f"- 真判定来自 `run_reward()` 谓词（`_verdict_eval/fixed/real_verdict.py`），"
  f"不是 `episode.json.success` 那个「没触发失败条件」的假标志。")
A(f"- 与重跑前的台账相比，真判定**翻转**：pass→fail "
  f"{g('verdict_vs_pre_campaign_ledger',{}).get('flips_pass_to_fail')} 格、fail→pass "
  f"{g('verdict_vs_pre_campaign_ledger',{}).get('flips_fail_to_pass')} 格"
  f"（后者里有的因为画面不过而未发布）。翻转集中在 pour 的液体谓词与 fold 的布料几何这两类"
  f"（台账里本来就标 medium/low confidence）。")
A("")
A("### 11.2 配方（`meta.json` → `rerender.recipe`）")
A("")
A("| 项 | 值 |")
A("|---|---|")
A("| recipe | `fxaa_full_clip + estimated_fluid_velocity + surface_refresh` |")
A("| 抗锯齿 | 全程 FXAA（DLAA 有时域历史，会把幽灵带回来） |")
A("| 液体速度 | `--estimate-fluid-velocity`（归档后向差分，**估计值**） |")
A("| 液面网格 | `--refresh-surface`（1 个 4 ms 无动作子步刷新 Isosurface 缓存） |")
A("| 动作 | 重放录制的专家 suffix；**不重放 π0.5 prefix** |")
A("| 起点 | 恢复 cell 记录的 `anchor_step`，按录制动作 rewarm 到 `switch_step`，再重放 suffix |")
A("| 规格 | 640×480 · 25 fps · 3 机位，帧数 == `suffix_steps` |")
A("")
A("### 11.3 结果")
A("")
A(f"| | n |")
A(f"|---|---:|")
A(f"| 重跑 | **{g('verified')}** |")
A(f"| **发布** | **{g('published')}** |")
A(f"| 扣下：重放后真判定 fail | {g('withheld_reasons',{}).get('real_verdict_fail')} |")
A(f"| 扣下：画面不过（dFrac > 0.05 / 帧数或解码问题） | {g('withheld_reasons',{}).get('picture_fail')} |")
A("")
_missing = 272 - g("verified")
if _missing:
    A(f"> 另有 **{_missing} 格**在本次时间窗内没有产出结果（GPU 被同租户挤占导致 "
      f"CUDA OOM/segfault，重试未及完成）—— 这些格**未改动**，仍保留原片与原台账状态。")
    A("")
A("按任务 × pass：")
A("")
A("| task | pass | 重跑 | 发布 | 扣下 |")
A("|---|---|---:|---:|---:|")
for k, v in sorted(g("by_task_pass", {}).items()):
    t, p = k.split("|")
    A(f"| {t} | {p} | {v.get('n')} | {v.get('pub')} | {v.get('wh')} |")
A("")
gh = g("ghost", {})
A("**画面**（发布格，头相机 box x240-420 / y264-300，frac(grey>150)）：")
A("")
A("```")
A(f"新片 f0        mean {gh.get('f0_new_mean')}   max {gh.get('f0_new_max')}")
A(f"参考 rollout 帧 mean {gh.get('f0_ref_mean')}   max {gh.get('f0_ref_max')}")
A(f"原片 @switch帧  mean {gh.get('f0_before_mean')}")
A(f"delta(新-参考)  mean {gh.get('delta_mean')}  min {gh.get('delta_min')}  max {gh.get('delta_max')}")
A(f"frames_to_clean mean {gh.get('frames_to_clean_mean')} median {gh.get('frames_to_clean_median')} "
  f"max {gh.get('frames_to_clean_max')}  (f0 即清零 {gh.get('clean_at_f0')}/{gh.get('clean_n')})")
A(f"f0..f40 仍高于参考的帧数 mean {gh.get('ghosted_frames_f0_40_mean')}/41")
A(f"f0 全画面 NCC mean {gh.get('ncc_f0_mean')} min {gh.get('ncc_f0_min')} · MAD mean {gh.get('mad_f0_mean')}")
A("```")
A("")
A(f"> 注意：多数 fold 格 box 里本来就没有亮像素（f0 = 0），所以 **delta 才是判据**；"
  f"`ncc_f0`/`mad_f0` 是本次新增的描述性指标（f0 是唯一有等价参考的帧）。")
A("")
je = g("joint_error_rad", {})
A(f"**关节跟踪**：median {je.get('median')} rad · p90 {je.get('p90')} · max {je.get('max')}（n={je.get('n')}）。")
A(f"**驱动耗时**：median {g('driver_wall_s',{}).get('median')} s · mean {g('driver_wall_s',{}).get('mean')} s"
  f"（n={g('driver_wall_s',{}).get('n')}，不含每格 45–56 s 的 Kit/env 构建）。")
A("")
cap = g("capture_state", {})
A(f"**接管状态采集**：`capture_state` = present {cap.get('present',0)} · absent {cap.get('absent',0)}。")
if not cap.get("present"):
    A("")
    A("本次**没有**任何一格的 `capture_state: present`：`objstate.py` 已在 2026-11-22 23:48 加入 "
      "`RD_TKO_CAPTURE` / `snapshot_takeover()`，但**离线重放驱动 "
      "`_verdict_eval/fixed/rerender_arm4.py` 没有调用点**，所以重放路径采不到。"
      "接管状态采集仍是未完成项（需要在驱动里加一个 env-gated 调用点）。")
A("")
A("### 11.4 每个 cell 的改动范围")
A("")
A("```")
A("<cell>/attempt<N>_cam_{head,left_wrist,right_wrist}_success.mp4   <- 新片（同名）")
A("<cell>/_old/attempt<N>_cam_*_success.mp4                          <- 原片（move，从未删除）")
A("<cell>/meta.json                                                  <- 新增/更新 rerender 块")
A("best_of_3.json / *_suffix.npz / *_episode.json / *_drift.json     <- **未改动**")
A("```")
A("")
A("`rerender` 块新增字段：`capture_state`（`present|absent`）· `attempt` · "
  "`ghost_metric.ncc_f0` / `mad_f0` · `provenance`（明写「不是忠实复现」）。")
A("")
A("### 11.5 复算口径")
A("")
A("```")
A("ghost: 串行/随机访问逐帧 seek+read（4 路并行解码曾误解码 13 格）")
A("  new f0 = 新片第 0 帧；ref = 原 rollout 的对齐帧 round(switch * nf/sr)")
A("  gate: delta <= 0.05（<=0.02 = pass，否则 pass_relaxed）且真判定 pass 且无帧数/解码问题")
A("真判定: _verdict_eval/fixed/real_verdict.py（run_reward 谓词，reward > 1-1e-3）")
A("台账: RERENDER.tsv（gate, ghost before/after, note=regenerated_replay）")
A("      REAL_VERDICT.tsv（old_gate, real_reward, real_verdict, note）")
A("      CHECKSUMS.sha256（620 个 meta.json）")
A("```")
Path(camp / "README_section_11.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines)[:4000])
