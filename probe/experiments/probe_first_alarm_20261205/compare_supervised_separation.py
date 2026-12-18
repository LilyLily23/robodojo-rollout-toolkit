"""Test supervised separation of A/B and normal queries on unseen layouts."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import euclidean_distances, roc_auc_score, roc_curve
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from benchmark import ROOT, read_json, write_json
from compare_layer_pca import matched_queries
from layer_distribution_audit import collect
from plot_layer18_pca import match, matrix


def development_folds(rows):
    development = [r for r in rows if r["split"] != "validation"]
    fold_of = {r["id"]: r["fold"] for r in development}
    layout_fold = {}
    for r in development:
        layout = (r["task"], r["selector"], r["layout"])
        if layout_fold.setdefault(layout, r["fold"]) != r["fold"]:
            raise ValueError(f"Development folds share layout {layout}")
    pools, _ = collect(rows, {r["id"] for r in rows if r["split"] == "validation"})
    for fold in sorted(set(fold_of.values())):
        # Match independently inside each split, so neither member of a
        # validation pair can contribute to its model fit.
        yield tuple(match({kind: [obs for obs in samples if (fold_of[obs[3]] == fold) == is_val]
                           for kind, samples in pools["fit"].items()})
                    for is_val in (False, True))


def features(cache, rows, indices):
    layout = read_json(cache / "layout.json")
    previous = []
    for r in rows:
        clocks = np.asarray(r["clocks"])
        first = len(previous)
        # The previous archived query is exactly 50 control steps earlier.
        adjacent = np.r_[False, np.diff(clocks) == 50][:len(clocks)]
        previous.extend(first + np.arange(len(clocks)) - adjacent)
    past = np.asarray(previous)[indices]
    blocks = (0, 2, 5, 8, 11, 14, 17, 18)
    result = {}
    for view in ("vlm", "ae"):
        full = cache / f"{view}_full.npy"
        for layer in (12, 18):
            result[f"{view}{layer}"] = matrix(full, layout[f"{view}_full_indices"].index(layer - 1), indices)
        sketch = np.load(cache / f"{view}_sketch.npy", mmap_mode="r", allow_pickle=False)
        now = sketch[indices[:, None], blocks].reshape(len(indices), -1)
        last = sketch[past[:, None], blocks].reshape(len(indices), -1)
        result[f"{view}_layers"] = now
        result[f"{view}_change"] = now - last
    return result


def query_context(rows, indices):
    tasks = np.repeat([row["task"] for row in rows], [len(row["clocks"]) for row in rows])[indices]
    steps = np.concatenate([row["clocks"] for row in rows])[indices]
    return tasks, steps


REPS = {
    "VLM L12": ("vlm12",),
    "VLM L18": ("vlm18",),
    "VLM across layers": ("vlm_layers",),
    "AE L12": ("ae12",),
    "AE L18": ("ae18",),
    "AE across layers": ("ae_layers",),
    "VLM+AE L12": ("vlm12", "ae12"),
    "VLM+AE L18": ("vlm18", "ae18"),
    "VLM+AE across layers": ("vlm_layers", "ae_layers"),
    "VLM+AE with 50-step change": ("vlm_layers", "ae_layers", "vlm_change", "ae_change"),
}


def prepare(views, training):
    raw, compressed = {}, {}
    for name, values in views.items():
        source = values[training]
        spread = source.std(axis=0)
        floor = max(float(np.quantile(spread, .1)), 1e-6)
        z = np.clip((values - source.mean(axis=0)) / spread.clip(floor), -7, 7)
        raw[name] = z / np.sqrt(values.shape[1] / 64)
        model = PCA(n_components=64, random_state=99, svd_solver="randomized", power_iteration_normalizer="QR")
        x = model.fit(z[training]).transform(z)
        compressed[name] = x / np.sqrt(model.explained_variance_.clip(model.explained_variance_[-1]))
    return raw, compressed


def readouts(z, raw, training, phase):
    y = np.tile([1, 0], len(training) // 2)
    models = {
        "Shrinkage LDA": LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
        "RBF SVM C=2": SVC(C=2, gamma="scale", cache_size=256),
        "RBF SVM C=16": SVC(C=16, gamma="scale", cache_size=256),
        "RBF SVM C=64": SVC(C=64, gamma="scale", cache_size=256),
    }
    for name, model in models.items():
        yield name, model.fit(z[training], y).decision_function(z)
    train_raw = raw[training]
    distance = euclidean_distances(raw, train_raw, squared=True)
    gamma = 1 / (train_raw.shape[1] * train_raw.var())
    for fraction in (.5, 2):
        kernel = np.exp(-distance * gamma * fraction)
        for same_phase in (False, True):
            similarity = kernel * phase if same_phase else kernel
            model = SVC(C=16, kernel="precomputed")
            model.fit(similarity[training], y)
            qualifier = "phase" if same_phase else "raw"
            yield f"RBF SVM {qualifier} gamma={fraction}", model.decision_function(similarity)
    for c in (.04, .4):
        model = LogisticRegression(C=c, solver="liblinear", max_iter=300, random_state=99)
        yield f"Linear C={c}", model.fit(raw[training], y).decision_function(raw)
    diff = raw[training[::2]] - raw[training[1::2]]
    model = LogisticRegression(C=.04, fit_intercept=False, solver="liblinear", max_iter=300, random_state=99)
    model.fit(np.concatenate((diff, -diff)), np.repeat([1, 0], len(diff)))
    yield "Paired linear", model.decision_function(raw)


def calibrate(scores):
    tpr_order = np.tile([1, 0], len(scores) // 2)
    fpr, tpr, levels = roc_curve(tpr_order, scores, drop_intermediate=False)
    best = np.argmax(tpr - fpr)
    level = levels[best]
    if not np.isfinite(level):
        level = np.nextafter(scores.max(), np.inf)
    scale = np.diff(np.quantile(scores, [.25, .75]))[0]
    return float(level), max(float(scale), 1e-8)


def metrics(scores):
    bad, good = scores[::2], scores[1::2]
    y = np.tile([1, 0], len(bad))
    rising = np.r_[np.nextafter(scores.min(), -np.inf), np.unique(scores),
                   np.nextafter(scores.max(), np.inf)]
    return {
        "auc": float(roc_auc_score(y, scores)),
        "pair_rank": float(np.mean(.5 + .5 * np.sign(bad - good))),
        "failure_below_threshold": int(np.sum(bad < 0)),
        "normal_at_or_above_threshold": int(np.sum(good >= 0)),
        "failure_range": [float(bad.min()), float(bad.max())],
        "normal_range": [float(good.min()), float(good.max())],
        "overlap_minimum_threshold_errors": int(np.min(np.sum(bad[:, None] < rising, axis=0)
                                                       + np.sum(good[:, None] >= rising, axis=0))),
    }


def draw(scores, selected, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    from matplotlib.lines import Line2D

    font = FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    pal = np.array(["#ce472e", "#1d78a7"])
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.5), dpi=155, gridspec_kw={"width_ratios": [1, 1.09]})
    rng = np.random.default_rng(822)
    best = scores[selected["overall"]]
    order = rng.permutation(len(best))
    left, right = axes
    vlm, ae = (scores[selected[v]] for v in ("vlm", "ae"))
    left.scatter(vlm[order], ae[order], color=pal[order % 2], s=21, alpha=.5, linewidths=0)
    for draw_line in (left.axhline, left.axvline):
        draw_line(0, color="#677182", linewidth=1, linestyle="--", zorder=1)
    left.set_title("VLM 与 AE 的监督读出", fontproperties=font, loc="left", fontsize=13, pad=9)
    left.set_xlabel("VLM 读出分数", fontproperties=font)
    left.set_ylabel("AE 读出分数", fontproperties=font)

    jitter = rng.uniform(-.19, .19, len(best))
    y = 1 - order % 2 + jitter[order]
    right.scatter(best[order], y, color=pal[order % 2], s=23, alpha=.54, linewidths=0)
    wrong = ((best < 0) == (np.arange(len(best)) % 2 == 0))[order]
    right.scatter(best[order][wrong], y[wrong], facecolors="none", edgecolors="#263444",
                  s=31, linewidths=.65, alpha=.78)
    right.axvline(0, color="#677182", linewidth=1.25, linestyle="--")
    right.set(yticks=[0, 1], ylim=(-.46, 1.46))
    right.set_yticklabels(["正常段", "A/B 错误段"], fontproperties=font)
    right.set_title("开发集选出的最优读出", fontproperties=font, loc="left", fontsize=13, pad=9)
    right.set_xlabel("读出分数（虚线为开发集阈值，描边为误判）", fontproperties=font)
    for ax in axes:
        ax.grid(axis="x", alpha=.16)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.text(.071, .935, "错误段与正常段在留出布局上的可分性", fontproperties=font, fontsize=17)
    count = len(best) // 2
    fig.text(.072, .868, f"与 PCA 图相同的 {count} 对查询。只用开发布局拟合读出与阈值。",
             fontproperties=font, fontsize=10, color="#4b5563")
    fig.legend(handles=[Line2D([], [], marker="o", linestyle="None", color=c, label=label)
                        for c, label in zip(pal, ("A/B 错误段", "正常段"), strict=True)],
               loc="upper right", bbox_to_anchor=(.977, .894), ncol=2,
               frameon=False, prop=font, columnspacing=1.2)
    fig.subplots_adjust(left=.073, right=.978, bottom=.14, top=.779, wspace=.34)
    fig.savefig(output, facecolor="white")
    plt.close(fig)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("/tmp/sim-r3r4-v3-layers-f32"))
    p.add_argument("--out", type=Path, default=ROOT / "layer_distribution_20261207")
    args = p.parse_args()
    rows = read_json(ROOT / "development_source_manifest.json")["episodes"]
    _, held = matched_queries(rows, args.out / "layer18_pca_points.npz")
    splits = list(development_folds(rows))
    indices = np.unique([i for pairs in (held, *(x for f in splits for x in f)) for pair in pairs for i in pair[:2]])

    def locate(pairs):
        return np.searchsorted(indices, [i for pair in pairs for i in pair[:2]])

    held_index = locate(held)
    views = features(args.cache, rows, indices)
    tasks, steps = query_context(rows, indices)
    results = {}
    for fold, (training, validation) in enumerate(splits):
        train, val = locate(training), locate(validation)
        # Similar query clocks within the same task get a higher kernel weight.
        same_task = tasks[:, None] == tasks[train]
        clock_distance = (steps[:, None] - steps[train]) / 150
        phase = .25 + .75 * same_task * np.exp(-.5 * clock_distance**2)
        raw, compressed = prepare(views, train)
        for rep, parts in REPS.items():
            z = np.concatenate([compressed[key] for key in parts], axis=1)
            r = np.concatenate([raw[key] for key in parts], axis=1)
            for method, score in readouts(z, r, train, phase):
                name = f"{rep} | {method}"
                level, scale = calibrate(score[val])
                margin = (score - level) / scale
                record = results.setdefault(name, {"development": [], "unseen_margins": []})
                record["development"].append(metrics(margin[val]))
                record["unseen_margins"].append(margin[held_index])
        print(f"Development fold {fold} finished, {len(training)} fit pairs and {len(validation)} validation pairs",
              flush=True)

    order = sorted(results, key=lambda key: np.mean([m["auc"] for m in results[key]["development"]]), reverse=True)
    selected = {name: next(k for k in order if k.startswith(prefix))
                for name, prefix in (("vlm", "VLM "), ("ae", "AE "), ("joint", "VLM+AE "))}
    selected["overall"] = order[0]
    scores = {name: np.mean(results[name]["unseen_margins"], axis=0) for name in order}
    report = {
        "selection": "Highest mean ROC AUC on three disjoint development layout folds, per representation family",
        "threshold": "Per-fold development validation Youden threshold, normalize by validation score IQR and average margins across folds",
        "held_pairs": len(held),
        "held_tasks": dict(Counter(pair[2][0] for pair in held)),
        "fold_pairs": [[len(t), len(v)] for t, v in splits],
        "selected": selected,
        "candidates": {name: {"development_folds": results[name]["development"],
                              "development_auc": float(np.mean([m["auc"] for m in results[name]["development"]])),
                              "held": metrics(scores[name])} for name in order},
    }
    write_json(args.out / "supervised_separation.json", report)
    np.savez_compressed(args.out / "supervised_separation_points.npz", names=order,
                        scores=np.stack([scores[name] for name in order]),
                        query=[p[:2] for p in held], episode=[p[4:] for p in held], step=[p[2][1] for p in held])
    draw(scores, selected, args.out / "supervised_separation.png")
    for variant, name in selected.items():
        print(variant, name, report["candidates"][name]["held"])


if __name__ == "__main__":
    with threadpool_limits(4):
        main()
