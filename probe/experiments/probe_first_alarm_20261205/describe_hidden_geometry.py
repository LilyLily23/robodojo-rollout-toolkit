"""Describe pooled hidden-state geometry and motion across annotated onsets."""
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from benchmark import ROOT, read_json, write_json
from compare_layer_pca import matched_queries
from layer_distribution_audit import collect
from plot_layer18_pca import matrix


CACHE = Path("/tmp/sim-r3r4-v3-layers-f32")
OUT = ROOT / "layer_distribution_20261207"
MODALITIES = ("base_camera", "left_wrist", "right_wrist", "prompt")


def onset_matches(rows):
    held_ids = {r["id"] for r in rows if r["split"] == "validation"}
    pools, _ = collect(rows, held_ids)
    anchors = defaultdict(list)
    normal = defaultdict(list)
    onset_offsets = {}
    for outcome in ("success", "failed"):
        clean = {i: (where, episode) for i, where, _, episode in pools["held"][outcome + "_normal"]}
        for i, where, layout, episode in pools["held"][outcome + "_normal"]:
            task, tick = where
            if all(clean.get(i - lag) == ((task, tick - lag * 50), episode) for lag in (1, 2)):
                normal[(where, outcome)].append((i, layout, episode))

    i = 0
    for r in rows:
        ticks = np.asarray(r["clocks"])
        events = sorted(r["events"], key=lambda e: e["a"])
        if r["id"] in held_ids and r["status"] != "pending" and events:
            event = events[0]
            j = int(np.searchsorted(ticks, event["a"]))
            b = event.get("b")
            if 2 <= j < len(ticks) and (b is None or ticks[j] < b) and np.all(np.diff(ticks[j-2:j+1]) == 50):
                key = ((r["task"], ticks[j]), "success" if r["success"] else "failed")
                layout = (r["task"], r["selector"], r["layout"])
                anchors[key].append((i + j, layout, r["id"]))
                onset_offsets[i + j] = int(ticks[j] - event["a"])
        i += len(ticks)

    rng = np.random.default_rng(914)
    pairs = []
    for key, events in sorted(anchors.items()):
        controls = normal[key]
        if not controls:
            continue
        same = np.array([[a[1] == n[1] for n in controls] for a in events])
        ai, ni = linear_sum_assignment(same + rng.uniform(0, 1e-3, same.shape))
        pairs.extend((events[a][0], controls[n][0], key[0][0], events[a][2], controls[n][2])
                     for a, n in zip(ai, ni, strict=True) if not same[a, n])
    return pairs, [onset_offsets[p[0]] for p in pairs]


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def distribution(x):
    return [float(y) for y in np.quantile(x, [.25, .5, .75])]


def cosine(a, b):
    return float(np.sum(unit(a) * unit(b)))


def fit_axis(x):
    return PCA(n_components=1, random_state=14, svd_solver="randomized",
               power_iteration_normalizer="QR").fit(x)


def geometry(train, held, names):
    model = fit_axis(train)
    first = model.components_[0]
    norm = np.linalg.norm(held, axis=1)
    score = model.transform(held)[:, 0]
    high = float(np.quantile(np.linalg.norm(train, axis=1), .99))
    unit_model = fit_axis(unit(train))
    normal_center = train.mean(axis=0)
    grouped = held.reshape(len(held), len(names), -1)
    return {
        "pc1_variance": float(model.explained_variance_ratio_[0]),
        "pc1_variance_unit_norm": float(unit_model.explained_variance_ratio_[0]),
        "pc1_variance_without_largest_norms_1pct": float(
            fit_axis(train[np.linalg.norm(train, axis=1) <= high]).explained_variance_ratio_[0]),
        "pc1_spearman_with_norm": abs(float(spearmanr(norm, score).statistic)),
        "pc1_abs_cosine_with_mean": abs(cosine(normal_center, first)),
        "pc1_loading_energy_by_group": dict(zip(names, np.sum(first.reshape(len(names), -1)**2, axis=1).tolist(), strict=True)),
        "pc1_top_four_channels_loading_energy": float(np.sum(np.sort(first**2)[-4:])),
        "held_norm": distribution(norm),
        "held_norm_by_group": {name: distribution(np.linalg.norm(grouped[:, i], axis=1))
                               for i, name in enumerate(names)},
    }, first


def motion(samples, tasks, axis):
    # In order: two queries before first A, then the first query within [a,b).
    direction = unit(samples)
    step_angle = np.degrees(2 * np.arcsin(np.minimum(np.linalg.norm(np.diff(direction, axis=2), axis=-1) / 2, 1)))
    raw_shift = np.diff(samples, axis=2)
    angle_axis = np.square(unit(raw_shift) @ axis)
    relative_gain = np.abs(np.diff(np.log(np.linalg.norm(samples, axis=-1)), axis=2))
    cross_residual = unit(raw_shift[:, 0, 1] - raw_shift[:, 1, 1]).astype(np.float64)
    residual_agreement = (np.linalg.norm(cross_residual.sum(0))**2 - len(samples)) / (len(samples) * (len(samples) - 1))
    return {
        "absolute_step_angle_deg": [[distribution(step_angle[:, group, instant]) for instant in range(2)]
                                    for group in range(2)],
        "absolute_log_norm_ratio": [[distribution(relative_gain[:, group, instant]) for instant in range(2)]
                                    for group in range(2)],
        "fraction_step_energy_along_pc1": [[distribution(angle_axis[:, group, instant]) for instant in range(2)]
                                            for group in range(2)],
        "paired_cross_onset_angle_difference_deg": distribution(step_angle[:, 0, 1] - step_angle[:, 1, 1]),
        "paired_angle_difference_in_differences_deg": distribution((step_angle[:, 0, 1] - step_angle[:, 0, 0])
                                                                  - (step_angle[:, 1, 1] - step_angle[:, 1, 0])),
        "cross_onset_angle_by_task": {str(task): {
            "n": int(np.sum(tasks == task)),
            "error": distribution(step_angle[tasks == task, 0, 1]),
            "matched_normal": distribution(step_angle[tasks == task, 1, 1]),
        } for task in np.unique(tasks)},
        "cross_onset_residual_mean_pairwise_cosine": float(residual_agreement),
    }


def main():
    rows = read_json(ROOT / "development_source_manifest.json")["episodes"]
    fit, held = matched_queries(rows, OUT / "layer18_pca_points.npz")
    onsets, offsets = onset_matches(rows)
    tasks = np.array([p[2] for p in onsets])
    layout = read_json(CACHE / "layout.json")
    fit_idx, held_idx = (np.array([p[:2] for p in pair_set]).ravel() for pair_set in (fit, held))
    time_idx = np.array([p[:2] for p in onsets])[:, :, None] + np.arange(-2, 1)
    report = {
        "static_pairs": {"development": len(fit), "held": len(held)},
        "onsets": {"pairs": len(onsets), "tasks": dict(Counter(tasks)), "q_offset_after_a": distribution(offsets),
                   "unique_normal_episodes": len({p[4] for p in onsets})},
        "motion_axes": ["event trajectory or matched normal trajectory", "prior-to-prior or prior-to-anchor", "quartiles 25/50/75"],
        "layer": {},
    }
    for layer, block in (("12", 11), ("18", 17), ("final_norm", 18)):
        report["layer"][layer] = {}
        for view in ("vlm", "ae"):
            file = CACHE / f"{view}_full.npy"
            slot = layout[f"{view}_full_indices"].index(block)
            train, test, steps = (matrix(file, slot, idx) for idx in (fit_idx, held_idx, time_idx.ravel()))
            names = MODALITIES if view == "vlm" else ("action_tokens",)
            g, axis = geometry(train, test, names)
            samples = steps.reshape(*time_idx.shape, -1)
            dynamics = motion(samples, tasks, axis)
            if view == "vlm":
                groups = unit(samples.reshape(*time_idx.shape, len(MODALITIES), -1))
                change = np.diff(groups, axis=2)
                angles = np.degrees(2 * np.arcsin(np.minimum(np.linalg.norm(change, axis=-1) / 2, 1)))
                dynamics["modality_median_step_angle_deg"] = dict(zip(MODALITIES, np.median(angles, axis=0).transpose(2, 0, 1).tolist(), strict=True))
            report["layer"][layer][view] = {"geometry": g, "motion": dynamics}
    write_json(OUT / "hidden_geometry.json", report)


if __name__ == "__main__":
    with threadpool_limits(4):
        main()
