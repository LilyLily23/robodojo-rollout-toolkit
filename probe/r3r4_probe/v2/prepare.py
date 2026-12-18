"""Freeze grouped 80/20 splits and cache causal query features for the second race."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))
from data import ANNOTATION, DELIVERY, PLAN_LENGTH, bf16_float, extract, layout_key, write_json

SEED = "RoboDojo-q50-probe-v2-80-20-20261202"
LEGACY_ANNOTATION = DELIVERY / "annotation_ab_r1_r2/event_points_ab_r1_r2.json"
PRIOR_LAYOUTS = Path(__file__).resolve().parents[1] / "run-20261202/layouts.json"
ACTION_KEYS = ("action_left_arm_joint_state", "action_left_ee_joint_state",
               "action_right_arm_joint_state", "action_right_ee_joint_state")
FEATURES = {"action": (50, 14), "ae": (1024,), "ae_mean": (1024,),
            "ae_slots": (3, 1024), "vlm_last": (4, 2048), "vlm_mid": (4, 2048)}


def order(items, tag):
    return sorted(items, key=lambda item: sha256(f"{SEED}/{tag}/{item}".encode()).digest())


def assign(rows, prior):
    reviewed = {layout_key(row) for row in rows if row["status"] == "labeled"}
    untouched = {tuple(key) for key in prior.get("closed_loop", [])}
    prior_test = {tuple(key) for key in prior.get("test", [])}
    strata = defaultdict(set)
    for row in rows:
        key = layout_key(row)
        strata[key[:2]].add(key)
    output = {}
    for key, values in strata.items():
        locked = reviewed & values
        other = values - locked
        eligible = order(other & untouched, "unused") + order((other & prior_test) - untouched, "old-test")
        eligible += order(other - untouched - prior_test, "rest")
        count = len(values) // 5
        if len(locked) > count:
            raise ValueError(f"The video-confirmed layouts exceed the held-out budget in {key}")
        holdout = locked | set(eligible[:count - len(locked)])
        iteration = order(values - holdout, "iteration")
        # Three internal folds from the iteration pool. The 20% validation is outside all runs.
        output.update({cell: index % 3 for index, cell in enumerate(iteration)})
        output.update({cell: -1 for cell in holdout})
    return output


def get_modality_features(packet, names=FEATURES.keys()):
    names = set(names)
    data = {}
    if "action" in names:
        data["action"] = packet["predicted_actions"].astype(np.float32)
    if names & {"ae", "ae_mean"}:
        ae = bf16_float(packet["ae_pooled"][-1])
        if ae.shape != (10, 1024):
            raise ValueError("Unexpected AE pooled payload")
        data["ae"] = ae[-1]
        if "ae_mean" in names:
            data["ae_mean"] = ae.mean(axis=0)
    if "ae_slots" in names:
        slots = bf16_float(packet["ae_final_tokens"][-1])
        if slots.shape != (50, 1024):
            raise ValueError("Unexpected AE token payload")
        data["ae_slots"] = np.stack([slots[:10].mean(axis=0), slots[10:25].mean(axis=0), slots[25:].mean(axis=0)])
    if names & {"vlm_last", "vlm_mid"}:
        vlm = packet["vlm_pooled"]
        if vlm.shape != (19, 4, 2048):
            raise ValueError("Unexpected VLM pooled payload")
        for key, layer in (("vlm_last", -1), ("vlm_mid", 12)):
            if key in names:
                data[key] = bf16_float(vlm[layer])
    return data


def extract_dense(raw, row, fold):
    meta, _, _, _ = extract(raw, row, "closed_loop")
    meta.update(split="validation" if fold == -1 else "iteration", fold=fold)
    task, selector, layout = layout_key(row)
    folder = raw / f"round-{row['round']:02d}" / task / f"selector{selector}" / f"layout{layout}"
    rows = [json.loads(line) for line in (folder / "probe/alignment.jsonl").read_text().splitlines()]
    values = {name: [] for name in FEATURES}
    for query in rows:
        path = folder / "probe" / query["probe_chunk"] / "arrays.npz"
        with np.load(path, allow_pickle=False) as packet:
            features = get_modality_features(packet)
        for name, value in features.items():
            if value.shape != FEATURES[name] or not np.isfinite(value).all():
                raise ValueError(f"Invalid {name} at {path}")
            values[name].append(value.astype(np.float16 if name != "action" else np.float32))
    return meta, {name: np.stack(queries) for name, queries in values.items()}


def extract_legacy(delivery, row, fold):
    task, selector, layout = layout_key(row)
    round_id = int(row["round"])
    folder = delivery / "data" / f"farm_clean_r{round_id}" / task / f"selector{selector}" / f"layout{layout}"
    episode = json.loads((folder / "episode.json").read_text())
    with np.load(folder / "traj.npz", allow_pickle=False) as packet:
        issued = np.column_stack([packet[key] for key in ACTION_KEYS]).astype(np.float32)
    steps = episode["steps"]
    if issued.shape != (steps, 14) or not np.isfinite(issued).all() or episode["success"] != row["success"]:
        raise ValueError(f"Invalid legacy rollout {folder}")
    # Accept clock mappings only after checking against the measured video frame count.
    clocks = list(range(0, steps, PLAN_LENGTH))
    frames = row["frames"]
    if frames != steps + len(clocks):
        return None, (row["id"], frames - steps - len(clocks))
    from data import frame_to_step
    query_frames = [q + idx for idx, q in enumerate(clocks)]
    events = [{"a": frame_to_step(e["a"], query_frames),
               "b": None if e.get("b") is None else frame_to_step(e["b"], query_frames)}
              for e in row["events"]]
    if any(not 0 <= e["a"] <= steps or (e["b"] is not None and not e["a"] <= e["b"] <= steps) for e in events):
        raise ValueError(f"Invalid annotation coordinates {folder}")
    # q=0 has no action history. No action at or after the current query is used.
    past = np.stack([np.zeros((50, 14), dtype=np.float32) if q == 0 else issued[q - 50:q] for q in clocks])
    return {k: row[k] for k in ("id", "task", "selector", "layout", "success", "status", "method")} | {
        "round": round_id, "fold": fold, "split": "iteration", "source": "legacy",
        "steps": steps, "clocks": clocks, "events": events}, past


def prepare(args):
    blob = args.annotation.read_bytes()
    source = json.loads(blob)
    if (source["fps"], source["frame_index_base"]) != (25, 0):
        raise ValueError("Unexpected r3/r4 annotation time base")
    rows = sorted(source["episodes"], key=lambda row: (layout_key(row), row["round"]))
    prior = json.loads(args.prior_layouts.read_text())
    folds = assign(rows, prior)
    counts = Counter(folds[layout_key(r)] == -1 for r in rows)
    if len(folds) != 1020 or counts != {False: 1632, True: 408} or len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"Expected exact grouped 80/20 assignment, got {counts}")
    args.out.mkdir(parents=True, exist_ok=False)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        paired = pool.map(lambda r: extract_dense(args.raw, r, folds[layout_key(r)]), rows)
        collected = []
        for index, item in enumerate(paired, 1):
            collected.append(item)
            if index % 300 == 0:
                print(f"Extracted r3/r4 {index}/{len(rows)}", flush=True)
        meta = [m for m, _ in collected]
        blind = {tuple(key) for key in prior["closed_loop"]}
        for row in meta:
            row["prior_blind"] = layout_key(row) in blind
        offsets = np.r_[0, np.cumsum([len(r["clocks"]) for r in meta])]
        for name, shape in FEATURES.items():
            target = np.lib.format.open_memmap(args.out / f"{name}.npy", mode="w+",
                                              dtype=np.float32 if name == "action" else np.float16,
                                              shape=(int(offsets[-1]), *shape))
            for i, (_, record) in enumerate(collected):
                target[offsets[i]:offsets[i + 1]] = record.pop(name)
            target.flush()
            del target
        del collected
        old_blob = args.legacy_annotation.read_bytes()
        old = json.loads(old_blob)
        if (old["fps"], old["frame_index_base"]) != (25, 0):
            raise ValueError("Unexpected r1/r2 annotation time base")
        permitted = sorted([r for r in old["episodes"] if folds.get(layout_key(r), -1) >= 0],
                           key=lambda row: (layout_key(row), row["round"]))
        history = list(pool.map(lambda r: extract_legacy(args.delivery, r, folds[layout_key(r)]), permitted))
    accepted = [(r, a) for r, a in history if r is not None]
    np.save(args.out / "legacy_action_history.npy", np.concatenate([a for _, a in accepted]))
    write_json(args.out / "manifest.json", {
        "split_seed": SEED, "annotation_sha256": sha256(blob).hexdigest(),
        "legacy_annotation_sha256": sha256(old_blob).hexdigest(), "episodes": meta,
        "legacy_episodes": [r for r, _ in accepted], "legacy_rejected_clock": [a for r, a in history if r is None],
        "prior_closed_loop_layouts_in_validation": len({tuple(k) for k in prior["closed_loop"]} & {k for k, f in folds.items() if f < 0}),
    })
    print(f"Ready {len(meta)} r3/r4 episodes and {len(accepted)}/{len(permitted)} legacy episodes", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--delivery", type=Path, default=DELIVERY)
    parser.add_argument("--raw", type=Path, default=DELIVERY / "raw")
    parser.add_argument("--annotation", type=Path, default=ANNOTATION)
    parser.add_argument("--legacy-annotation", type=Path, default=LEGACY_ANNOTATION)
    parser.add_argument("--prior-layouts", type=Path, default=PRIOR_LAYOUTS)
    parser.add_argument("--workers", type=int, default=10)
    prepare(parser.parse_args())
