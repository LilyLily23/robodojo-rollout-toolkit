"""Read accepted tower captures through an explicit, split-checked manifest."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

BENCHMARK = Path(__file__).resolve().parents[2]
SPLITS = BENCHMARK / "layout_splits.json"
sys.path.insert(0, str(BENCHMARK / "collection" / "capture"))
from contract import HIDDEN_DIM, HORIZON, TASK, Episode, sha256_file
from validate import validate_episode


@dataclass(frozen=True)
class Capture:
    id: str
    split: str
    round: int
    selector: int
    layout: int
    folder: Path
    steps: int
    query_step: np.ndarray
    executed_count: np.ndarray
    hidden: np.ndarray
    receipt: dict
    audit: dict
    policy_signature: str

    @property
    def layout_key(self):
        return self.selector, self.layout


def read_jsonl(path):
    rows = {}
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            key = row.get("id")
            if not isinstance(key, str) or not key or key in rows:
                raise ValueError(f"Expected a unique nonempty id at {path}:{number}")
            rows[key] = row
    if not rows:
        raise ValueError(f"No rows in {path}")
    return rows


def write_jsonl(path, rows):
    with path.open("x", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, allow_nan=False, ensure_ascii=False) + "\n")


def write_json(path, value):
    with path.open("x", encoding="utf-8") as output:
        json.dump(value, output, allow_nan=False, ensure_ascii=False, indent=2)
        output.write("\n")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_manifest(path, train_only):
    rows = read_jsonl(path)
    splits = json.loads(SPLITS.read_text())["selectors"]
    cells = set()
    for key, row in rows.items():
        round_id, selector, layout = (row[name] for name in ("round", "selector", "layout"))
        split = row["split"]
        require(all(type(value) is int for value in (round_id, selector, layout)) and round_id >= 3,
                f"{key}: expected integer identity for a new capture")
        require(layout in splits.get(str(selector), {}).get(split, []), f"{key}: violates frozen layout split")
        require(not train_only or split == "train", f"{key}: this command accepts only train captures")
        cell = (round_id, selector, layout)
        require(cell not in cells, f"{key}: duplicate capture cell {cell}")
        cells.add(cell)
    return rows


def checked_file(folder, receipt, name):
    path = folder / name
    expected = receipt["files"][name]
    require(path.stat().st_size == expected["bytes"] and sha256_file(path) == expected["sha256"],
            f"{path}: differs from acceptance receipt")
    return path


def load_capture(row, base):
    key = row["id"]
    folder_name = row.get("folder", row.get("episode_dir"))
    require(isinstance(folder_name, str) and folder_name, f"{key}: missing capture folder")
    folder = (base / folder_name).resolve(strict=True)
    if "folder" in row and "episode_dir" in row:
        require((base / row["episode_dir"]).resolve() == folder, f"{key}: capture folder fields disagree")
    receipt_path = folder / "acceptance.json"
    receipt = json.loads(receipt_path.read_text())
    identity = {"task": TASK, "round": str(row["round"]), "selector": row["selector"], "layout": row["layout"]}
    require(receipt["schema"] == "tower_rollout_acceptance/v1" and receipt["split"] == row["split"]
            and all(receipt[field] == value for field, value in identity.items()),
            f"{key}: acceptance identity differs from manifest")
    seed = receipt["policy_seed"]
    require(row.get("policy_seed", seed) == seed, f"{key}: manifest policy seed differs from receipt")
    episode = Episode(identity["round"], row["selector"], row["layout"], seed)
    meta_path = checked_file(folder, receipt, "episode.json")
    chunks_path = checked_file(folder, receipt, "record/chunks.npz")
    hidden_path = checked_file(folder, receipt, "record/whitebox.npz")
    checked_file(folder, receipt, "traj.npz")
    audit = validate_episode(folder, expected=episode)
    steps = audit["executed_steps"]
    require(audit["queries"] == receipt["queries"] and steps == receipt["steps"],
            f"{key}: acceptance timing differs from validated capture")
    with np.load(chunks_path, allow_pickle=False) as chunks, np.load(hidden_path, allow_pickle=False) as whitebox:
        query_step, executed_count = chunks["query_step"], chunks["executed_count"]
        hidden = whitebox["hidden"]
    policy = json.loads(meta_path.read_text())["policy"]
    fingerprint_fields = ("protocol", "checkpoint_sha256", "policy_sha256", "tokenizer_sha256", "rng",
                          "threefry_partitionable", "backend", "jax_version", "jaxlib_version")
    signature = hashlib.sha256(json.dumps({name: policy[name] for name in fingerprint_fields},
                                         sort_keys=True).encode()).hexdigest()
    return Capture(key, row["split"], row["round"], row["selector"], row["layout"], folder, steps,
                   query_step, executed_count, hidden, receipt, audit, signature)


def load_captures(path, *, train_only=False):
    rows = check_manifest(path, train_only)
    captures = [load_capture(row, path.parent) for row in rows.values()]
    require(len({item.audit["episode_id"] for item in captures}) == len(captures), "Duplicate capture UUIDs")
    require(len({item.policy_signature for item in captures}) == 1, "Captures have different policy signatures")
    return captures


def load_targets(path, captures):
    rows = read_jsonl(path)
    require(set(rows) == {capture.id for capture in captures}, "Training target and capture IDs differ")
    for capture in captures:
        row = rows[capture.id]
        require(capture.split == row["split"] == "train", "Training targets must be from train layouts")
        for key in ("round", "selector", "layout", "steps"):
            require(row[key] == getattr(capture, key), f"{capture.id}: target {key} differs from capture")
        if "policy_query_steps" in row:
            require(row["policy_query_steps"] == capture.query_step.tolist(),
                    f"{capture.id}: target query timing differs from capture")
        kind = row["target"]
        window = row.get("window")
        require(kind in ("positive", "negative", "unknown"), f"{capture.id}: invalid target")
        if kind == "positive":
            lo, hi = loss_interval(row)
            require(type(lo) is int and type(hi) is int and lo == row["loss_step"] and 1 <= lo <= hi <= capture.steps,
                    f"{capture.id}: invalid loss interval")
        if window is not None:
            first, last = window
            require(kind == "positive" and type(first) is int and type(last) is int
                    and 0 <= first <= last < row["loss_step"], f"{capture.id}: invalid window")
    return rows


def loss_interval(row):
    return row.get("loss_step_bounds") or (row["loss_step"], row["loss_step"])


def load_phases(path, captures):
    rows = read_jsonl(path)
    require(set(rows) == {capture.id for capture in captures}, "Training phase and capture IDs differ")
    sources = {row["source"] for row in rows.values()}
    require(len(sources) == 1 and all(isinstance(source, str) and source for source in sources),
            "Expected one versioned stage source for the training batch")
    phases = {}
    for capture in captures:
        steps, stages = zip(*rows[capture.id]["points"], strict=True)
        require(list(steps) == capture.query_step.tolist() and all(type(step) is int for step in steps)
                and all(isinstance(stage, str) and stage for stage in stages),
                f"{capture.id}: need one valid phase at each recorded query")
        phases[capture.id] = np.array(stages)
    return phases, sources.pop()
