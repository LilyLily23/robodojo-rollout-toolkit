"""Generate development-only onset/recovery profiles against phase-matched normal queries."""
from collections import defaultdict

import numpy as np

from benchmark import ROOT, load_development, write_json

EDGES = np.arange(-175, 226, 50)
CHANNELS = ("V4 onset", "V3 active", "V5 onset", "V5 active")


def ids_task(ids):
    return [case.split("_", 1)[1].rsplit("_", 2)[0] for case in ids]


def outside_guard(events, steps):
    guard = np.zeros(len(steps), dtype=bool)
    for row in events:
        start, stop = row["a"] - 100, row.get("b")
        ok = True if stop is None else steps < stop + 100
        guard |= (steps >= start) & ok
    return ~guard


def normal_bank(fit):
    bank = defaultdict(list)
    task = ids_task(fit.ids)
    for i, case in enumerate(fit.ids):
        if not fit.events[i] and fit.status[i] != "labeled":
            continue
        if fit.status[i] == "pending":
            continue
        valid = fit.valid[i] & outside_guard(fit.events[i], fit.steps[i])
        for j in np.flatnonzero(valid):
            bank[task[i], int(fit.steps[i, j])].append((i, j, case.split("_", 1)[1]))
    return bank


def paired_points(fit, stage):
    bank = normal_bank(fit)
    rng = np.random.default_rng(5532)
    labs = ids_task(fit.ids)
    stats = [[] for _ in range(len(EDGES) - 1)]
    for i, events in enumerate(fit.events):
        if not events or fit.status[i] == "pending":
            continue
        group = fit.ids[i].split("_", 1)[1]
        event = next((e for e in events if stage == "onset" or e.get("b") is not None), None)
        if event is None:
            continue
        anchor = event["a"] if stage == "onset" else event["b"]
        valid = fit.valid[i].copy()
        for other in events:
            if other is not event:
                valid &= outside_guard([other], fit.steps[i])
        for j in np.flatnonzero(valid):
            step = int(fit.steps[i, j])
            bin_id = int(np.searchsorted(EDGES, step - anchor, side="right")) - 1
            if bin_id < 0 or bin_id >= len(stats):
                continue
            proposals = [row for row in bank[labs[i], step] if row[2] != group]
            if len(proposals) < 3:
                continue
            # Exact task and query-step match, using a different layout for normal evidence.
            selection = rng.choice(len(proposals), size=min(7, len(proposals)), replace=False)
            reference = np.array([fit.base[proposals[p][0], proposals[p][1]] for p in selection])
            against_normal = fit.base[i, j] - reference.mean(axis=0)
            stats[bin_id].append((group, against_normal))
    return stats


def summarize(records):
    rng = np.random.default_rng(20208)
    output = []
    for values in records:
        groups = defaultdict(list)
        for group, row in values:
            groups[group].append(row)
        if not groups:
            output.append({"records": 0, "groups": 0, "median_of_bootstrap": [None] * len(CHANNELS),
                           "lo": [None] * len(CHANNELS), "hi": [None] * len(CHANNELS)})
            continue
        points = np.array([np.mean(items, axis=0) for items in groups.values()])
        resampled = rng.integers(len(points), size=(2500, len(points)))
        lo, mid, hi = np.quantile(points[resampled].mean(axis=1), [.025, .50, .975], axis=0)
        output.append({"records": len(values), "groups": len(groups),
                       "median_of_bootstrap": mid.tolist(), "lo": lo.tolist(), "hi": hi.tolist()})
    return output


def plot(result):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ("#1f77b4", "#d05a26", "#087e63", "#7a55c9")
    x = ((EDGES[:-1] + EDGES[1:]) / 2).astype(int)
    figure, axes = plt.subplots(1, 2, figsize=(11.4, 4.3), sharey=True)
    for ax, phase, label in zip(axes, ("onset", "recovery"), ("Error onset A", "Recovery B"), strict=True):
        interval = result[phase]
        ax.grid(axis="y", alpha=.30)
        ax.axvline(0, ls="--", lw=1, color="#777777")
        ax.axhline(0, ls=":", lw=1, color="#777777")
        for color, channel in zip(colors, CHANNELS, strict=True):
            idx = CHANNELS.index(channel)
            midpoint, lo, hi = (np.array([point[name][idx] for point in interval], dtype=float)
                                for name in ("median_of_bootstrap", "lo", "hi"))
            ax.plot(x, midpoint, "-o", lw=1.7, ms=4, color=color, label=channel)
            ax.fill_between(x, lo, hi, alpha=.10, color=color)
        ax.set_title(label, fontweight="semibold")
        ax.set_xlabel("Control steps relative to the annotation")
        ax.set_xticks(x[::2])
    axes[0].set_ylabel("Score minus task/step-matched normal")
    figure.legend(*axes[0].get_legend_handles_labels(), ncol=4, loc="upper center", frameon=False,
                 bbox_to_anchor=(.5, .99))
    figure.subplots_adjust(top=.84, bottom=.18, left=.08, right=.98, wspace=.15)
    figure.text(.08, .042, "Development OOF scores; equal layout weights. Shading: paired layout bootstrap intervals.",
                fontsize=9, color="#4e5660")
    figure.savefig(ROOT / "phase_profile_development.png", dpi=180, facecolor="white")


def main():
    fit = load_development("fit")
    result = {name: summarize(paired_points(fit, name)) for name in ("onset", "recovery")}
    write_json(ROOT / "phase_profile_development.json", {
        "scope": "First observable event, development OOF only; task/absolute query step matched to another known-layout normal observation.",
        "channels": list(CHANNELS), "bins_left_closed": EDGES.tolist(), **result,
    })
    plot(result)
    print("Development event-profile illustration and coverage exported")


if __name__ == "__main__":
    main()
