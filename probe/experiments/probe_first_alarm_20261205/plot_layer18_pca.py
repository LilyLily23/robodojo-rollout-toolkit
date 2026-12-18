"""PCA of frozen VLM and AE features from matched error and normal queries."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import gaussian_kde
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from benchmark import OLD_INPUTS, ROOT, read_json, write_json
from layer_distribution_audit import collect


def match(pool):
    rng = np.random.default_rng(22187)
    pairs = []
    for outcome in ("success", "failed"):
        errors, normals = (defaultdict(list) for _ in range(2))
        for i, key, layout, episode in pool[outcome + "_active"]:
            errors[key].append((i, layout, episode))
        for i, key, layout, episode in pool[outcome + "_normal"]:
            normals[key].append((i, layout, episode))
        for key, active in sorted(errors.items()):
            control = normals.get(key, ())
            if not control:
                continue
            same = np.array([[a[1] == b[1] for b in control] for a in active])
            a_indices, b_indices = linear_sum_assignment(same + rng.random(same.shape) * 1e-3)
            pairs.extend((active[i][0], control[j][0], key, outcome, active[i][2], control[j][2])
                         for i, j in zip(a_indices, b_indices, strict=True) if not same[i, j])
    if not pairs:
        raise ValueError("No matching observations in split")
    return pairs


def matrix(filename, block, indices):
    array = np.load(filename, mmap_mode="r", allow_pickle=False)
    features = array[np.asarray(indices), block]
    return features.reshape(len(features), -1)


def panel_data(cache, filename, slot, fit, held, normal):
    fit_index = np.array([p[:2] for p in fit])
    held_index = np.array([p[:2] for p in held])
    normals = [r[0] for r in normal]
    train, test, reference = (matrix(cache / filename, slot, v)
                              for v in (fit_index.ravel(), held_index.ravel(), normals))
    groups = defaultdict(list)
    for i, (_, location, outcome) in enumerate(normal):
        groups[(*location, outcome)].append(i)
    center = {k: reference[ids].mean(axis=0) for k, ids in groups.items()}
    train_center = np.stack([center[(*p[2], p[3])] for p in fit])
    held_center = np.stack([center[(*p[2], p[3])] for p in held])
    views = {
        "raw": (train, test),
        "matched_centered": (train - np.repeat(train_center, 2, axis=0),
                            test - np.repeat(held_center, 2, axis=0)),
    }
    outputs = {}
    for kind, (x, y) in views.items():
        if kind == "matched_centered":
            # Fit scales on the development split, with the same transform for both classes.
            scales = x.std(axis=0).clip(1e-6)
            x, y = x / scales, y / scales
        pca = PCA(n_components=2, svd_solver="randomized", random_state=94, power_iteration_normalizer="QR")
        pca.fit(x)
        xy = pca.transform(y).reshape(len(held), 2, 2)
        outputs[kind] = (xy, pca.explained_variance_ratio_)
    return outputs


def draw_contours(ax, coords, colors):
    points = coords.reshape(-1, 2)
    estimates = [gaussian_kde(coords[:, i].T) for i in range(2)]
    pad = 3.5 * np.sqrt(np.max([np.diag(kde.covariance) for kde in estimates], axis=0))
    a, b = (np.linspace(lo, hi, 165) for lo, hi in zip(points.min(0) - pad, points.max(0) + pad, strict=True))
    grid_x, grid_y = np.meshgrid(a, b)
    grid = np.vstack((grid_x.ravel(), grid_y.ravel()))
    bounds = [points]
    for kde, color in zip(estimates, colors, strict=True):
        z = kde(grid)
        ordered = np.sort(z)[::-1]
        threshold = ordered[np.searchsorted(np.cumsum(ordered), .8 * ordered.sum())]
        lines = ax.contour(grid_x, grid_y, z.reshape(grid_x.shape), levels=[threshold], colors=[color], linewidths=1.65)
        bounds.extend(line for line in lines.allsegs[0] if len(line))
    extent = np.concatenate(bounds)
    lo, hi = extent.min(0), extent.max(0)
    margin = (hi - lo) * .045
    ax.set(xlim=(lo[0] - margin[0], hi[0] + margin[0]), ylim=(lo[1] - margin[1], hi[1] + margin[1]))


def draw(panels, plot_path, centered, n):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator, ScalarFormatter

    font = FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    title = "第 18 层特征的 PCA 分布"
    subtitle = ("减去开发集的同任务、同控制步、同终局正常均值并标准化，再做 PCA" if centered
                else "直接投影第 18 个 Transformer 块的池化特征")
    colors = ("#D94B38", "#227DAD")
    labels = ("A/B 错误段", "正常段")
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.1), dpi=155)
    for ax, (modality, (coords, variance)) in zip(axes, panels.items(), strict=True):
        flat = coords.reshape(-1, 2)
        rng = np.random.default_rng(122)
        order = rng.permutation(len(flat))
        ax.scatter(*flat[order].T, color=np.asarray(colors)[order % 2], alpha=.43, s=17, linewidths=0)
        draw_contours(ax, coords, colors)
        ax.set_title(modality, fontsize=14, fontweight="semibold", loc="left", pad=8)
        ax.set_xlabel(f"PC1  ({variance[0]:.1%})")
        ax.set_ylabel(f"PC2  ({variance[1]:.1%})")
        for axis in (ax.xaxis, ax.yaxis):
            formatter = ScalarFormatter(useMathText=True)
            formatter.set_powerlimits((-3, 3))
            axis.set_major_formatter(formatter)
            axis.set_major_locator(MaxNLocator(5))
        ax.grid(alpha=.15, linewidth=.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#a0a8af")
    fig.text(.08, .958, title, va="top", fontproperties=font, fontsize=20)
    fig.text(.08, .863, subtitle, va="top", fontproperties=font, fontsize=11, color="#4b5563")
    legend = [Line2D([], [], linestyle="", marker="o", markersize=7, color=c, label=t)
              for c, t in zip(colors, labels, strict=True)]
    fig.legend(handles=legend, loc="upper right", bbox_to_anchor=(.953, .955), frameon=False, ncol=2,
               prop=FontProperties(fname=font.get_file(), size=11))
    fig.text(.08, .039, f"留出布局  ·  {n} 对同任务、同控制步、同终局的查询  ·  实线为 80% 核密度区域",
             fontproperties=font, fontsize=10, color="#4b5563")
    fig.subplots_adjust(left=.08, right=.97, bottom=.178, top=.747, wspace=.27)
    fig.savefig(plot_path, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("/tmp/sim-r3r4-v3-layers-f32"))
    parser.add_argument("--out", type=Path, default=ROOT / "layer_distribution_20261207")
    args = parser.parse_args()
    rows = read_json(ROOT / "development_source_manifest.json")["episodes"]
    with np.load(OLD_INPUTS / "evaluation.npz", allow_pickle=False) as f:
        held_ids = set(f["ids"].tolist())
    pools, clocks = collect(rows, held_ids)
    fit, held = (match(pools[split]) for split in ("fit", "held"))
    normal = [(i, where, outcome) for outcome in ("success", "failed")
              for i, where, _, _ in pools["fit"][outcome + "_normal"]]
    supported = {(*k, s) for _, k, s in normal}
    held = [p for p in held if (*p[2], p[3]) in supported]
    for obs in (fit, held):
        if len({i for p in obs for i in p[:2]}) != 2 * len(obs):
            raise ValueError("Matching reused an observation")
    layout = read_json(args.cache / "layout.json")
    if layout["queries"] != clocks:
        raise ValueError("Feature cache and label clock inventories differ")
    args.out.mkdir(parents=True, exist_ok=True)
    results = {}
    for kind, tag in (("vlm", "VLM"), ("ae", "AE")):
        results[tag] = panel_data(args.cache, f"{kind}_full.npy", layout[f"{kind}_full_indices"].index(17),
                                  fit, held, normal)
    info = {
        "capture_index": 17,
        "axes": "Unsupervised PCA fitted on matched development queries, respectively per modality and representation.",
        "matched_centered": "Subtract same-task, same-step, same-outcome normal centers and scale residual dimensions, both estimated on development only.",
        "normal": "At least 50 control steps away from any annotated event. Matching on task, exact control step and terminal outcome, different layout, one point used once.",
        "train_pairs": len(fit), "held_pairs": len(held),
        "by_task": dict(Counter(p[2][0] for p in held)),
        "by_episode_outcome": dict(Counter(p[3] for p in held)),
        "modalities": {},
    }
    points = {"task": np.array([p[2][0] for p in held]), "step": np.array([p[2][1] for p in held]),
              "outcome": np.array([p[3] for p in held]), "episode": np.array([p[4:] for p in held])}
    for kind, slug in (("raw", "layer18_pca"), ("matched_centered", "layer18_pca_centered")):
        panels = {tag: row[kind] for tag, row in results.items()}
        draw(panels, args.out / (slug + ".png"), kind != "raw", len(held))
        for tag, (xy, variance) in panels.items():
            delta = (xy[:, 0] - xy[:, 1]).mean(axis=0) / xy[:, 1].std(axis=0)
            info["modalities"].setdefault(tag, {})[kind] = {
                "variance": variance.tolist(), "center_gap_in_normal_sd": delta.tolist()}
            points[f"{tag.lower()}_{kind}"] = xy
    np.savez_compressed(args.out / "layer18_pca_points.npz", **points)
    write_json(args.out / "layer18_pca_summary.json", info)
    print(info)


if __name__ == "__main__":
    with threadpool_limits(5):
        main()
