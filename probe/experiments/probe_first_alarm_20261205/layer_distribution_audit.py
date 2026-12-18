"""Match archived q50 queries by task and clock, then compare per-layer activations."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from benchmark import OLD_INPUTS, ROOT, read_json, write_json


CONTRASTS = {
    "failure_vs_success": ("failed_active", "success_normal"),
    "failed_only": ("failed_active", "failed_normal"),
    "success_only": ("success_active", "success_normal"),
    "strict_lead": ("failed_lead", "success_normal"),
}


def collect(rows, held_ids, include_pending=False):
    parts = {"fit": defaultdict(list), "held": defaultdict(list)}
    groups = {}
    offset = 0
    for row in rows:
        task, layout = row["task"], (row["task"], row["selector"], row["layout"])
        end = offset + len(row["clocks"])
        if row["status"] == "pending" and not (include_pending and row["events"]):
            offset = end
            continue
        split = "held" if row["id"] in held_ids else "fit"
        groups.setdefault(layout, split)
        if groups[layout] != split:
            raise ValueError(f"Cross-split layout: {layout}")
        outcome = "success" if row["success"] else "failed"
        for index, step in enumerate(row["clocks"], offset):
            events = row["events"]
            active = any(e["a"] <= step and (e.get("b") is None or step < e["b"]) for e in events)
            lead = any(10 < e["a"] - step <= 50 for e in events)
            clean = all(step < e["a"] - 50 or (e.get("b") is not None and step >= e["b"] + 50)
                        for e in events)
            if active:
                stage = "active"
            elif lead:
                stage = "lead"
            elif clean and (events or row["success"]):
                stage = "normal"
            else:
                continue
            parts[split][outcome + "_" + stage].append((index, (task, step), layout, row["id"]))
        offset = end
    return parts, offset


def pairs(pool, contrast):
    focal, control = contrast
    candidates = defaultdict(lambda: defaultdict(list))
    for i, where, layout, case in pool[control]:
        candidates[where][layout].append(i)
    rng = np.random.default_rng(637)
    records = []
    for i, where, layout, case in pool[focal]:
        matched = {g: v for g, v in candidates[where].items() if g != layout}
        if len(matched) < 3:
            continue
        picked = rng.choice(len(matched), min(7, len(matched)), replace=False)
        donors = [int(rng.choice(tuple(matched.values())[j])) for j in picked]
        for donor in donors[1:]:
            records.append((i, donor, donors[0], layout, case, where[0]))
    if not records:
        raise ValueError(f"No eligible pairs for {contrast}")
    i, j, placebo, layout, case, task = zip(*records, strict=True)
    _, group = np.unique(["/".join(map(str, g)) for g in layout], return_inverse=True)
    return {"a": np.asarray(i), "b": np.asarray(j), "p": np.asarray(placebo),
            "group": group, "episode": np.asarray(case), "task": np.asarray(task)}


def support(p):
    return {"layouts": int(len(np.unique(p["group"]))), "episodes": int(len(np.unique(p["episode"]))),
            "queries": int(len(np.unique(p["a"]))), "pairs": int(len(p["a"]))}


def ranks(score, matched, placebo=False):
    a = matched["p" if placebo else "a"]
    b = matched["b"]
    return .5 + .5 * np.sign(score[a] - score[b])


def grouped(data, p):
    group = p["group"]
    # Equal weight for each layout, then each episode, then its query/donor pairs.
    _, episode, sizes = np.unique(p["episode"], return_inverse=True, return_counts=True)
    weight = 1. / sizes[episode]
    return np.bincount(group, weights=data * weight) / np.bincount(group, weights=weight)


def estimate(data, p):
    values = grouped(data, p)
    groups = np.random.default_rng(841).integers(len(values), size=(2500, len(values)))
    interval = np.quantile(values[groups].mean(axis=1), (.025, .975))
    by_task = {}
    for task in sorted(set(p["task"])):
        select = p["task"] == task
        sub = {k: v[select] for k, v in p.items()}
        _, sub["group"] = np.unique(sub["group"], return_inverse=True)
        by_task[task] = {"matched_rank": float(grouped(data[select], sub).mean()), **support(sub)}
    return {"matched_rank": float(values.mean()), "focal_layout_ci95": interval.tolist(), "by_task": by_task}


def fit_axis(x, p):
    delta = x[p["a"]] - x[p["b"]]
    counts = np.bincount(p["group"])
    weight = (np.median(counts) / counts[p["group"]]) ** .5
    model = LogisticRegression(C=.04, solver="liblinear", fit_intercept=False, max_iter=200)
    model.fit(np.concatenate((delta, -delta)), np.repeat([1, 0], len(delta)), sample_weight=np.tile(weight, 2))
    return model.coef_[0].astype(np.float32)


def novelty(x, pools):
    ref = defaultdict(list)
    for i, where, _, _ in pools["fit"]["success_normal"]:
        ref[where].append(i)
    total = np.zeros(len(x), dtype=np.float32)
    target = defaultdict(list)
    for role in pools["held"].values():
        for i, where, _, _ in role:
            target[where].append(i)
    for where, queries in target.items():
        if where not in ref:
            total[queries] = np.nan
            continue
        center = x[ref[where]].mean(axis=0)
        total[queries] = np.mean((x[queries] - center) ** 2, axis=1)
    return total


def measure(raw, fit, held, pools, exact=False):
    norm = np.asarray([q[0] for q in pools["fit"]["success_normal"]])
    scale = raw[norm].std(axis=0).clip(1e-5)
    x = np.clip((raw - raw[norm].mean(axis=0)) / scale, -8., 8.)
    axes = {name: fit_axis(x, p) for name, p in fit.items()}
    base = x @ axes["failure_vs_success"]
    output = {}
    for name, p in held.items():
        score = x @ axes[name]
        output[name] = {**estimate(ranks(score, p), p),
                        "normal_placebo": float(grouped(ranks(score, p, placebo=True), p).mean()),
                        "primary_axis_transfer": float(grouped(ranks(base, p), p).mean())}
    curves = {}
    if exact:
        distance = novelty(x, pools)
        for name, p in held.items():
            valid = np.isfinite(distance[p["a"]]) & np.isfinite(distance[p["b"]])
            subset = {k: v[valid] for k, v in p.items()}
            _, subset["group"] = np.unique(subset["group"], return_inverse=True)
            output[name]["normal_centroid_distance_rank"] = float(grouped(ranks(distance, subset), subset).mean())
            # One mean paired gap per episode. Standardize scores by fit-side healthy spread.
            projected = x @ axes[name]
            sd = projected[norm].std().clip(1e-5)
            _, i = np.unique(p["episode"], return_inverse=True)
            gap = (projected[p["a"]] - projected[p["b"]]) / sd
            curves[name] = (np.bincount(i, weights=gap) / np.bincount(i)).tolist()
        u, v = axes["failure_vs_success"], axes["strict_lead"]
        output["lead_vs_state_cosine"] = float((u @ v) / (np.linalg.norm(u) * np.linalg.norm(v)))
    return output, curves


def to_matrix(array, pos):
    values = array[:, pos]
    return values.reshape(len(values), -1)


def task_transfer(pools, cache, output):
    findings = {}
    for modality in ("VLM", "AE"):
        sketched = np.load(cache / f"{modality.lower()}_sketch.npy", mmap_mode="r", allow_pickle=False)
        raw = to_matrix(sketched, -1)
        findings[modality] = {}
        for task in sorted({point[1][0] for point in pools["held"]["failed_active"]}):
            fit_pool = {name: [q for q in rows if q[1][0] != task] for name, rows in pools["fit"].items()}
            held_pool = {name: [q for q in rows if q[1][0] == task] for name, rows in pools["held"].items()}
            idx = [q[0] for q in fit_pool["success_normal"]]
            x = np.clip((raw - raw[idx].mean(0)) / raw[idx].std(0).clip(1e-5), -8., 8.)
            findings[modality][task] = {}
            for name, contrast in CONTRASTS.items():
                fit_pairs = pairs(fit_pool, contrast)
                try:
                    held_pairs = pairs(held_pool, contrast)
                except ValueError:
                    continue
                score = x @ fit_axis(x, fit_pairs)
                findings[modality][task][name] = {**support(held_pairs),
                    **estimate(ranks(score, held_pairs), held_pairs)}
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "leave_task_out.json", {"scope": "Final sketches; fit excludes the test task; scoring uses matching within the test task on the frozen original layout holdout.", "results": findings})


def plot(result, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    palette = {"VLM": "#21618c", "AE": "#bb4e31"}
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for ax, (name, label) in zip(axes[0], (("failure_vs_success", "Failure [A, B) vs healthy success"),
                                         ("failed_only", "Failure [A, B) vs out-of-event periods in failed rollouts")), strict=True):
        for modality, color in palette.items():
            epochs = result["depth"][modality]
            ax.plot(range(len(epochs)), [x[name]["matched_rank"] for x in epochs], "-o", ms=3, color=color,
                    label=modality)
        ax.axhline(.5, color="grey", linestyle=":")
        ax.set(title=label, xlabel="Transformer block / final normalization", ylabel="Matched ordering fraction",
               ylim=(.45, 1.))
        ax.set_xticks([0, 3, 6, 9, 12, 15, 17, 18], ["1", "4", "7", "10", "13", "16", "18", "Norm"])
        ax.legend(frameon=False)
    for ax, modality in zip(axes[1], palette, strict=True):
        for name, color, label in (("failure_vs_success", "#21618c", "Failed [A, B) / healthy success"),
                                   ("failed_only", "#bb4e31", "Failed [A, B) / failed healthy"),
                                   ("success_only", "#568243", "Successful rollout [A, B) / healthy success")):
            points = np.sort(result["final_paired_gaps"][modality][name])
            ax.step(points, np.arange(1, len(points)+1) / len(points), where="post", color=color, label=label)
        ax.axvline(0, color="grey", linestyle=":")
        ax.set(title=f"{modality} final normalized output", xlabel="Within-pair score gap (healthy SD)",
               ylabel="Episode ECDF")
        ax.legend(frameon=False, fontsize=8)
    fig.savefig(output, dpi=145, facecolor="white")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("/tmp/sim-r3r4-v3-layers-f32"))
    parser.add_argument("--output", type=Path, default=ROOT / "layer_distribution_20261207")
    parser.add_argument("--include-pending", action="store_true")
    parser.add_argument("--leave-task-out", action="store_true")
    parser.add_argument("--final-sketch-only", action="store_true")
    args = parser.parse_args()
    rows = read_json(ROOT / "development_source_manifest.json")["episodes"]
    with np.load(OLD_INPUTS / "evaluation.npz", allow_pickle=False) as eval_data:
        held_ids = set(eval_data["ids"].tolist())
    if held_ids != {r["id"] for r in rows if r["split"] == "validation"}:
        raise ValueError("Archived holdout split mismatch")
    pools, queries = collect(rows, held_ids, args.include_pending)
    if args.leave_task_out:
        task_transfer(pools, args.cache, args.output)
        return
    fit, held = ({name: pairs(pools[s], contrast) for name, contrast in CONTRASTS.items()} for s in ("fit", "held"))
    for name in held:
        print(name, support(fit[name]), support(held[name]), flush=True)
    result = {
        "scope": "Historical original r3/r4 rollouts. Whole fixed archived layout holdout. Matched by exact task and control-clock step.",
        "include_pending_with_A": args.include_pending, "queries_in_source": queries,
        "raw_episodes_fit_and_held": [len(rows) - len(held_ids), len(held_ids)],
        "support": {s: {name: support(p) for name, p in pairs_by_case.items()}
                    for s, pairs_by_case in (("fit", fit), ("held", held))},
        "depth": {}, "full": {}, "final_paired_gaps": {},
    }
    meta = read_json(args.cache / "layout.json")
    for modality in ("VLM", "AE"):
        sketch = np.load(args.cache / f"{modality.lower()}_sketch.npy", mmap_mode="r", allow_pickle=False)
        full = np.load(args.cache / f"{modality.lower()}_full.npy", mmap_mode="r", allow_pickle=False)
        if not len(sketch) == len(full) == queries:
            raise ValueError("Feature cache and manifest size differ")
        if args.final_sketch_only:
            stats, _ = measure(to_matrix(sketch, -1), fit, held, pools)
            result["depth"][modality] = [stats]
            continue
        depths = meta[f"{modality.lower()}_full_indices"]
        result["depth"][modality] = []
        for j in range(sketch.shape[1]):
            stats, _ = measure(to_matrix(sketch, j), fit, held, pools)
            result["depth"][modality].append(stats)
        result["full"][modality] = {}
        for j in (17, 18):
            stats, gaps = measure(to_matrix(full, depths.index(j)), fit, held, pools, exact=True)
            result["full"][modality][str(j)] = stats
            if j == 18:
                result["final_paired_gaps"][modality] = gaps
            print(modality, j, {k: round(v["matched_rank"], 3) for k, v in stats.items() if isinstance(v, dict)},
                  flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "layer_results.json", result)
    if not args.final_sketch_only:
        plot(result, args.output / "layer_distributions.png")


if __name__ == "__main__":
    with threadpool_limits(4):
        main()
