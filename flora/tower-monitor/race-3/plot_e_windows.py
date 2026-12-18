#!/usr/bin/env python3
"""Plot causal alert clocks and executed branch steps on two reviewed camera sequences."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


INK = "#142536"
MUTED = "#465667"
BLUE = "#2266a1"
GREEN = "#147d6c"
AMBER = "#a96322"


def panel(ax, case, x_limits, title, matching_cpu=None):
    start, end = case["human_threat_window"]
    lower, upper = case["human_loss_bounds"]
    ax.axvspan(start, end, color="#deedf7", zorder=0)
    ax.axvspan(lower, upper, color="#f4e2d0", zorder=0)
    ax.set_xlim(x_limits)
    ax.set_ylim(-.50, 2.85)
    ax.set_title(title, loc="left", fontsize=13, color=INK, pad=12)
    ax.set_xlabel("控制步", color=MUTED, labelpad=7)
    ax.set_yticks([0, 1, 2], ["短窗保持实跑", "视觉因果回放", "CPU 专家实跑"])
    ax.tick_params(colors=MUTED, length=0, pad=8, labelsize=10)
    for line in ax.spines.values():
        line.set_visible(False)
    for y in range(3):
        ax.axhline(y, color="#d9e0e6", lw=.7, zorder=1)
    tested = case["tested_retaining_short_hold_steps"], case["tested_losing_short_hold_steps"]
    for marker, color, values in zip(("o", "x"), (GREEN, AMBER), tested, strict=True):
        ax.scatter(values, [0] * len(values), marker=marker, color=color, s=52, zorder=4)
        for step in values:
            ax.text(step, -.24, str(step), ha="center", va="top", color=color, fontsize=8)
    candidates = {row["name"]: row for row in case["suggestions"]}
    raw = candidates["DINO-dense-dual"]
    if raw["point"] is not None:
        observed, ready, _ = raw["point"]
        command = raw["proposed_command_step"]
        ax.plot([observed, ready, command], [1, 1, 1], color=BLUE, lw=1.65, zorder=3)
        ax.scatter([observed, ready, command], [1, 1, 1], marker="o", color=BLUE, s=[25, 28, 60], zorder=5)
        ax.text(observed - .3, 1.25, f"{observed} 观测", ha="right", color=BLUE, fontsize=9)
        ax.text(command + .6, 1.22, f"E{command}", color=BLUE, fontsize=9, weight=600)
        ax.text(command + .6, .95, f"分数在 {ready:.2f} 步可用", color=MUTED, fontsize=8)
    else:
        ax.text(x_limits[0] + .3, 1.18, "窗口内没有可用的风险确认后新帧", color=MUTED, fontsize=9)
    if matching_cpu:
        e = matching_cpu["vision_source"]["shared_nominal_command"]
        ax.scatter([e], [2], marker="D", color=INK, s=34, zorder=3)
        ax.text(e + .6, 2.13, "先撤板再重放，936 步完成", color=GREEN, fontsize=9, weight=600)
        ax.text(e + .6, 1.86, "直接尝试，保住支撑但终局失败", color=MUTED, fontsize=8)
    else:
        ax.text(x_limits[0] + .3, 2.14, "暂无同 E 的专家完成证据", color=MUTED, fontsize=9)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pair_alignment", type=Path)
    parser.add_argument("cpu_experts", type=Path)
    parser.add_argument("plot", type=Path)
    args = parser.parse_args()
    cases = {row["id"]: row for row in json.loads(args.pair_alignment.read_text())["cases"]}
    cpu = json.loads(args.cpu_experts.read_text())
    with plt.rc_context({"font.family": "Noto Sans CJK JP", "axes.unicode_minus": False}):
        fig, (left, right) = plt.subplots(2, 1, figsize=(10, 6.75), layout="constrained")
        fig.suptitle("视觉分数何时还能改变下一步", x=.015, ha="left", fontsize=18, color=INK, weight=600)
        panel(left, cases["T-537EBB74"], (486.5, 505), "T-537EBB74  手持平板扫过已搭结构", matching_cpu=cpu)
        panel(right, cases["T-63AB3B38"], (574.5, 584.5), "T-63AB3B38  夹爪接触后的短窗口")
        left.legend([Patch(color="#deedf7"), Patch(color="#f4e2d0"),
                     Line2D([], [], marker="o", linestyle="None", color=GREEN), Line2D([], [], marker="x", linestyle="None", color=AMBER)],
                    ["人审威胁窗", "失撑时点区间", "实跑保住", "实跑失撑"], loc="upper right", ncol=4,
                    fontsize=8, frameon=False, bbox_to_anchor=(1.0, 1.21))
        fig.savefig(args.plot, dpi=172, facecolor="white")


if __name__ == "__main__":
    main()
