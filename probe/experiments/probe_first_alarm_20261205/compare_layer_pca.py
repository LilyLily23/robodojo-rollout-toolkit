"""Compare layerwise PCA views on identical archived A/B and normal query pairs."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from benchmark import OLD_INPUTS, PROBES, ROOT, read_json, write_json
from layer_distribution_audit import collect
from plot_layer18_pca import draw_contours, match, matrix

BLOCKS = (12, 13, 18)
MODALITIES = ("VLM", "AE")


def matched_queries(rows, previous):
    with np.load(OLD_INPUTS / "evaluation.npz", allow_pickle=False) as data:
        held_ids = set(data["ids"].tolist())
    if held_ids != {r["id"] for r in rows if r["split"] == "validation"}:
        raise ValueError("Unexpected evaluation layout roster")
    pools, _ = collect(rows, held_ids)
    fit, held = (match(pools[name]) for name in ("fit", "held"))
    allowed = {(*where, verdict) for verdict in ("success", "failed")
               for _, where, _, _ in pools["fit"][verdict + "_normal"]}
    held = [p for p in held if (*p[2], p[3]) in allowed]
    with np.load(previous, allow_pickle=False) as old:
        expected = {"step": [p[2][1] for p in held], "task": [p[2][0] for p in held],
                    "episode": [p[4:] for p in held]}
        if any(not np.array_equal(old[k], v) for k, v in expected.items()):
            raise ValueError("Match differs from the previous block-18 chart")
    return fit, held


def raw_midblock(rows, indices, raw_root, validation_blocks):
    sys.path.insert(0, str(PROBES))
    from data import bf16_float

    ends = np.cumsum([len(r["clocks"]) for r in rows])
    starts = np.r_[0, ends[:-1]]
    episodes = np.searchsorted(ends, indices, side="right")

    def fetch(args):
        index, episode, validate = args
        r = rows[episode]
        query = index - starts[episode]
        base = raw_root / f"round-{r['round']:02d}" / r["task"] / f"selector{r['selector']}" / f"layout{r['layout']}"
        path = base / "probe" / "hidden" / f"query-{query:06d}" / "arrays.npz"
        with np.load(path, allow_pickle=False) as packet:
            slots = (11, 12, 17) if validate else (12,)
            visual = bf16_float(packet["vlm_pooled"][list(slots)]).reshape(len(slots), -1)
            expert = bf16_float(packet["ae_pooled"][list(slots), 7:]).mean(axis=1)
        return visual, expert

    check = set(np.linspace(0, len(indices) - 1, 8, dtype=int))
    with ThreadPoolExecutor(max_workers=8) as pool:
        records = pool.map(fetch, ((i, e, j in check) for j, (i, e) in enumerate(zip(indices, episodes, strict=True))))
        vectors = ([], [])
        for j, features in enumerate(records):
            for m, v in enumerate(features):
                if j in check:
                    np.testing.assert_array_equal(v[0], validation_blocks[12][m][j])
                    np.testing.assert_array_equal(v[-1], validation_blocks[18][m][j])
                    vectors[m].append(v[1])
                else:
                    vectors[m].append(v[0])
    return tuple(np.stack(v) for v in vectors)


def rank(train, held):
    # Paired differences cancel the intercept. Features and regularization are fixed
    # across layers, with all fitted transforms estimated on development only.
    scale = train.reshape(-1, train.shape[-1]).std(0).clip(1e-6)
    x = (train[:, 0] - train[:, 1]) / scale
    y = (held[:, 0] - held[:, 1]) / scale
    classifier = LogisticRegression(C=.04, solver="liblinear", fit_intercept=False, max_iter=220, random_state=94)
    classifier.fit(np.concatenate((x, -x)), np.repeat([1, 0], len(x)))
    return float(np.mean(.5 + .5 * np.sign(classifier.decision_function(y))))


def measure(features, fit_count, standardized=False):
    first, last = features[:2 * fit_count], features[2 * fit_count:]
    if standardized:
        scale = first.std(0).clip(1e-6)
        first, last = first / scale, last / scale
    pca = PCA(n_components=2, svd_solver="randomized", random_state=94, power_iteration_normalizer="QR")
    pca.fit(first)
    tr, te = (pca.transform(v).reshape(-1, 2, 2) for v in (first, last))
    return te, {"pc_variance": pca.explained_variance_ratio_.tolist(), "pc2_rank": rank(tr, te)}


def plot(raw, n, path, standardized=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator, ScalarFormatter

    cjk = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    font = FontProperties(fname=cjk)
    colors = ("#d44e3a", "#2278a8")
    fig, axes = plt.subplots(2, 3, figsize=(13.6, 8.1), dpi=150)
    for col, number in enumerate(BLOCKS):
        for row, modality in enumerate(MODALITIES):
            ax = axes[row, col]
            coords, stats = raw[number][modality]
            points = coords.reshape(-1, 2)
            order = np.random.default_rng(122).permutation(len(points))
            ax.scatter(*points[order].T, c=np.asarray(colors)[order % 2], alpha=.44, s=16, linewidths=0)
            draw_contours(ax, coords, colors)
            ax.set_title(f"{modality}  ·  第 {number} 层", fontsize=12, fontproperties=font, loc="left", y=1.065)
            ax.set_xlabel(f"PC1 ({stats['pc_variance'][0]:.1%})", fontsize=9)
            ax.set_ylabel(f"PC2 ({stats['pc_variance'][1]:.1%})", fontsize=9)
            for axis in (ax.xaxis, ax.yaxis):
                fmt = ScalarFormatter(useMathText=True)
                fmt.set_powerlimits((-3, 3))
                axis.set_major_formatter(fmt)
                axis.set_major_locator(MaxNLocator(5))
            ax.tick_params(labelsize=8.5)
            ax.grid(alpha=.14)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["bottom", "left"]].set_color("#a0a8af")
    fig.text(.066, .955, "不同层的错误段与正常段 PCA", fontproperties=font, va="top", fontsize=23)
    subtitle = ("各维使用开发集尺度标准化" if standardized else "直接投影 Transformer 块的池化特征")
    fig.text(.066, .886, subtitle, fontproperties=font, va="top", fontsize=11, color="#4b5563")
    legend = [Line2D([], [], marker="o", color=c, linestyle="", markersize=7, label=label)
              for c, label in zip(colors, ("A/B 错误段", "正常段"), strict=True)]
    fig.legend(handles=legend, loc="upper right", bbox_to_anchor=(.968, .952), ncol=2, frameon=False,
               prop=FontProperties(fname=cjk, size=11))
    fig.text(.066, .037, f"各层使用同样的 {n} 对留出查询。实线为 80% 核密度轮廓。各面板独立拟合 PCA。",
             fontsize=10, fontproperties=font, color="#4b5563")
    fig.subplots_adjust(left=.069, right=.971, top=.791, bottom=.117, hspace=.58, wspace=.29)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("/tmp/sim-r3r4-v3-layers-f32"))
    p.add_argument("--raw", type=Path, default=PROBES.parents[1] / "delivery_20261201/raw")
    p.add_argument("--out", type=Path, default=ROOT / "layer_distribution_20261207")
    args = p.parse_args()
    rows = read_json(ROOT / "development_source_manifest.json")["episodes"]
    fit, held = matched_queries(rows, args.out / "layer18_pca_points.npz")
    indices = np.array([q[:2] for q in (fit + held)]).ravel()
    layout = read_json(args.cache / "layout.json")
    exact = {n: tuple(matrix(args.cache / f"{modality.lower()}_full.npy",
                             layout[f"{modality.lower()}_full_indices"].index(n - 1), indices)
                      for modality in MODALITIES) for n in (12, 18)}
    exact[13] = raw_midblock(rows, indices, args.raw, exact)
    result = {"scope": "Identical paired A/B versus away-from-event queries on original held layouts. PCA and readouts fitted on development pairs.",
              "development_pairs": len(fit), "evaluation_pairs": len(held),
              "exact_blocks": {}, "sketch_scan": {}}
    raw, standardized = {}, {}
    for n in BLOCKS:
        raw[n], standardized[n], result["exact_blocks"][n] = {}, {}, {}
        for m, values in zip(MODALITIES, exact[n], strict=True):
            paired = values.reshape(-1, 2, values.shape[-1])
            full_rank = rank(paired[:len(fit)], paired[len(fit):])
            raw[n][m] = measure(values, len(fit))
            standardized[n][m] = measure(values, len(fit), standardized=True)
            result["exact_blocks"][n][m] = {"raw": raw[n][m][1], "standardized": standardized[n][m][1],
                                            "full_rank": full_rank}
    with np.load(args.out / "layer18_pca_points.npz", allow_pickle=False) as previous:
        for m in MODALITIES:
            expected = previous[f"{m.lower()}_raw"]
            np.testing.assert_allclose(raw[18][m][0], expected, rtol=3e-4, atol=.15)
    for m in MODALITIES:
        data = np.load(args.cache / f"{m.lower()}_sketch.npy", mmap_mode="r", allow_pickle=False)
        result["sketch_scan"][m] = {}
        for n in range(1, 19):
            sl = data[indices, n - 1]
            if m == "AE":
                sl = sl[:, 2]
            arr = sl.reshape(len(sl), -1)
            paired = arr.reshape(-1, 2, arr.shape[-1])
            _, stats = measure(arr, len(fit))
            result["sketch_scan"][m][n] = {**stats, "full_rank": rank(paired[:len(fit)], paired[len(fit):])}
    write_json(args.out / "pca_layer_comparison.json", result)
    plot(raw, len(held), args.out / "pca_layers_12_13_18.png")
    plot(standardized, len(held), args.out / "pca_layers_12_13_18_standardized.png", standardized=True)
    print(result["exact_blocks"])


if __name__ == "__main__":
    with threadpool_limits(5):
        main()
