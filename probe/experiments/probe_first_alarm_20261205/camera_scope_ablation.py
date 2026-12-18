"""Match normal/failed queries and compare readouts from pooled camera-token slots."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from benchmark import ROOT, V2_CACHE, load_development, read_json, write_json
from fit_matching_probe import pool
from phase_subspace import direction, held_order, pairs

SLOTS = ("head", "left_wrist", "right_wrist", "text")
BANDS = {"early": (3, 5, 6), "middle": (8, 10, 12), "late": (14, 16, 18)}


def rows_for(cohort):
    starts = {}
    offset = 0
    for row in read_json(V2_CACHE)["episodes"]:
        starts[row["id"]] = offset
        offset += len(row["clocks"])
    start_by_case = np.array([starts[k] for k in cohort.ids])
    return start_by_case, offset


def flat(data, position, sketch, depths, slot):
    e, query = data["locations"]
    picked = position[e] + query
    block = sketch[picked[:, None], np.asarray(depths)[None, :], slot, :]
    return block.reshape(len(e), -1)


def compare(train, valid, position, sketch, tp, vp, depths, slot):
    learned = flat(train, position, sketch, depths, slot)
    held = flat(valid, position, sketch, depths, slot)
    scale = StandardScaler().fit(learned[train["weights"] > 0])
    x, y = (np.clip(scale.transform(values), -6, 6) for values in (learned, held))
    # Unit-normalize current pooled features so a camera's norm alone cannot drive a result.
    x, y = (values / np.linalg.norm(values, axis=1, keepdims=True).clip(.001) for values in (x, y))
    w, s = (direction(x, tp[phase]) for phase in ("strict_lead", "sustained"))
    return {"direction_cosine": float(w @ s), **{phase: held_order(y, pr, w, s) for phase, pr in vp.items()}}


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--sketch", type=Path, default=Path("/tmp/sim-r3r4-v3-layers-f32/vlm_sketch.npy"))
    args = cli.parse_args()
    fit = load_development("fit", features=True)
    position, length = rows_for(fit)
    sketch = np.load(args.sketch, mmap_mode="r", allow_pickle=False)
    if sketch.shape != (length, 19, 4, 96):
        raise ValueError(f"Unexpected camera sketch inventory: {sketch.shape}")
    results = {}
    for fold in sorted(set(fit.fold)):
        train, valid = (pool(fit, "fit", choose) for choose in (fit.fold != fold, fit.fold == fold))
        tp, vp = pairs(train, fit), pairs(valid, fit)
        results[int(fold)] = {}
        for band, depths in BANDS.items():
            results[int(fold)][band] = {name: compare(train, valid, position, sketch, tp, vp, depths, slot)
                                       for slot, name in enumerate(SLOTS)}
        print(f"Fold {fold} matched camera/phase readouts complete", flush=True)
    write_json(ROOT / "camera_scope_ablation_development.json", {
        "scope": "Fixed historical rollout capture; held-layout query ranking for individual contextualized pooled token slots.",
        "bands": BANDS, "slots": list(SLOTS),
        "caution": "A pooled token is embedded with other cameras and text in the same joint prefix. This is a readout ablation.",
        "columns": ["strict_lead", "sustained", "strict_lead_minus_sustained", "sustained_minus_strict_lead"],
        "folds": results,
    })


if __name__ == "__main__":
    with threadpool_limits(6):
        main()
