"""Split-checked inputs, train-only mining, and data receipts for the probe race."""

from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from capture_data import (BENCHMARK, HORIZON, SPLITS, checked_file, load_captures,
                          load_targets, read_jsonl, require, sha256_file, write_jsonl)

RACE = BENCHMARK / "development" / "race-170"
TRAIN = RACE / "inputs" / "train.jsonl"
REFERENCES = RACE / "development" / "references.jsonl"
ARCHIVE = BENCHMARK / "data" / "tower-monitor-bt.1a6g20NJ" / "episodes"
VISUAL = "race-170-reviewed-development"
PROXY = "r05-first-sustained-loss-proxy"


@dataclass(frozen=True)
class Signals:
    chunks: np.ndarray
    rpc_ids: list[str]


def load_signals(captures):
    signals = {}
    for cap in captures:
        # load_captures has already validated both payloads, pair digests and issued commands.
        with np.load(checked_file(cap.folder, cap.receipt, "record/chunks.npz"), allow_pickle=False) as chunk:
            signals[cap.id] = Signals(chunk["chunks"], chunk["rpc_request_id"].tolist())
    return signals


def train_layouts():
    return {int(key): sorted(group["train"]) for key, group in
            json.loads(SPLITS.read_text())["selectors"].items()}


def archive_manifest(archive, visual, output):
    seen = {(cap.round, cap.selector, cap.layout): cap.folder for cap in visual}
    rows = []
    # The frozen train keys are enumerated before any archive episode path is inspected.
    for selector, layouts in train_layouts().items():
        for layout in layouts:
            for round_id in range(3, 9):
                folder = archive / f"r{round_id:02d}" / "build_tower" / f"selector{selector}" / f"layout{layout}"
                cell = (round_id, selector, layout)
                if cell in seen:
                    require(seen[cell] == folder.resolve(), f"Archive and reviewed input disagree for {cell}")
                    continue
                if (folder / "acceptance.json").is_file():
                    rows.append({"id": f"archive-r{round_id:02d}-s{selector}-l{layout}", "round": round_id,
                                 "selector": selector, "layout": layout, "split": "train",
                                 "episode_dir": str(folder.resolve())})
    require(rows, "No supplemental accepted train captures found")
    write_jsonl(output, rows)


def mine_archive(captures):
    # Keep simulator imports out of the frozen prediction path.
    sys.path.insert(0, str(BENCHMARK.parent))
    from monitor import BLOCK_NAMES, FAR, LOSS_STEPS, NEAR, first_loss, tower_state
    allowed = train_layouts()
    references, phases = {}, {}
    for cap in captures:
        require(cap.split == "train" and cap.layout in allowed[cap.selector], f"{cap.id}: truth is train-only")
        path = checked_file(cap.folder, cap.receipt, "objstate.npz")
        with np.load(path, allow_pickle=False) as obj:
            require(np.array_equal(obj["step_idx"], np.arange(1, cap.steps + 1)) and
                    json.loads(str(obj["rigid_names"])) == BLOCK_NAMES, f"{cap.id}: unaligned object state")
            state = tower_state(*(obj[field] for field in ("rigid_pos", "rigid_quat", "rigid_linvel", "rigid_angvel")))
        loss = first_loss(state)
        step = None if loss is None else loss["step"]
        active, shift, drop, upright, _, _ = state
        above_loss = (active & ((drop >= .020) | ((shift >= .042) & (upright < .906)))).any(axis=1)
        bounds = np.flatnonzero(np.diff(np.r_[False, above_loss, False])).reshape(-1, 2)
        success = cap.receipt["verdict"] == "pass"
        # Require at least three excursions and a full clean follow-up period. This labels
        # observed autonomous settling under the geometry proxy, not counterfactual recovery.
        transient_steps = [int(start + 1) for start, end in bounds
                           if 3 <= end - start < LOSS_STEPS and end + LOSS_STEPS <= cap.steps
                           and not above_loss[end:end + LOSS_STEPS].any()] if step is None and success else []
        phase = np.full(len(cap.query_step), "before_long_board", dtype="<U24")
        phase[1:] = np.where(active[cap.query_step[1:] - 1, 7], "short_board_committed",
                             np.where(active[cap.query_step[1:] - 1, 0], "long_board_committed", "before_long_board"))
        phases[cap.id] = phase
        references[cap.id] = {
            "id": cap.id, "split": cap.split, "round": cap.round, "selector": cap.selector, "layout": cap.layout,
            "steps": cap.steps, "policy_query_steps": cap.query_step.tolist(), "success": success,
            "target": "positive" if loss else "negative", "loss_step": step, "label_source": PROXY,
            "window": [max(0, step - FAR), step - NEAR] if step is not None and step >= NEAR else None,
            "transient_proxy_excursion_steps": transient_steps,
            "committed_support": bool(active[-1].any()), "objstate_sha256": sha256_file(path),
        }
    return references, phases


def inventory(visual_manifest, refs_path, archive_root, output):
    visual = load_captures(visual_manifest, train_only=True)
    refs = {key: {**row, "label_source": VISUAL} for key, row in load_targets(refs_path, visual).items()}
    archive_index = output / "supplemental-train-inputs.jsonl"
    archive_manifest(archive_root.resolve(strict=True), visual, archive_index)
    supplemental = load_captures(archive_index, train_only=True)
    captures = visual + supplemental
    require(len({cap.audit["episode_id"] for cap in captures}) == len(captures), "Duplicate UUID across sources")
    require(len({cap.policy_signature for cap in captures}) == 1, "Policy mismatch across sources")
    signals = load_signals(captures)
    proxy, phases = mine_archive(supplemental)
    proxy_path = output / "supplemental-train-proxy.jsonl"
    write_jsonl(proxy_path, proxy.values())
    checked = output / "verified-feature-inventory.jsonl"
    write_jsonl(checked, ({"id": cap.id, "round": cap.round, "selector": cap.selector, "layout": cap.layout,
                           "split": cap.split, "episode_dir": str(cap.folder), "capture_uuid": cap.audit["episode_id"],
                           "policy_seed": cap.audit["policy_seed"], "queries": len(cap.query_step),
                           "steps": cap.steps, "sample_k": cap.audit["sample_k"],
                           "chunk_sha256": cap.receipt["files"]["record/chunks.npz"]["sha256"],
                           "hidden_sha256": cap.receipt["files"]["record/whitebox.npz"]["sha256"]}
                          for cap in captures))
    provenance = {name: {"path": str(path.resolve()), "sha256": sha256_file(path)} for name, path in
                  (("visual_inputs", visual_manifest), ("visual_references", refs_path), ("layout_splits", SPLITS),
                   ("supplemental_inputs", archive_index), ("supplemental_proxy", proxy_path),
                   ("verified_inventory", checked))}
    return captures, visual, refs | proxy, phases, signals, provenance


def hard_kind(ref):
    tags = set(ref.get("risk_dispositions", []))
    if "recovered_disturbance" in tags:
        return "recovered_disturbance"
    if "near_miss" in tags:
        return "near_miss"
    if ref.get("transient_proxy_excursion_steps"):
        return "transient_geometry_proxy"
    return "other"


def counts(captures, refs):
    return {
        "episodes": len(captures), "layouts": len({cap.layout_key for cap in captures}),
        "queries": sum(len(cap.query_step) for cap in captures),
        "target_episodes": dict(Counter(refs[cap.id]["target"] for cap in captures)),
        "target_layouts": {label: len({cap.layout_key for cap in captures if refs[cap.id]["target"] == label})
                           for label in ("positive", "negative", "unknown")},
        "negative_kinds": dict(Counter(hard_kind(refs[cap.id]) for cap in captures
                                       if refs[cap.id]["target"] == "negative")),
        "sources": dict(Counter(refs[cap.id]["label_source"] for cap in captures)),
    }
