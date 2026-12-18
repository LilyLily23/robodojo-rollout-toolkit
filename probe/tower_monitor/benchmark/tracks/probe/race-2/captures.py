"""Load new-round manifests and verify the existing synchronous capture contract."""

from dataclasses import dataclass
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from capture_data import (BENCHMARK, HORIZON, SPLITS, checked_file, load_capture, read_jsonl, require,
                          sha256_file, write_json, write_jsonl)

RACE = BENCHMARK / "development" / "race-2"
TRAIN = RACE / "inputs" / "train.jsonl"
REFERENCES = RACE / "development" / "references.jsonl"
WHITE_LIST = RACE / "layout_splits.json"
ARCHIVE = RACE / "development" / "archive-train-inputs.jsonl"


@dataclass(frozen=True)
class Episode:
    id: str
    round: int
    selector: int
    layout: int
    split: str
    steps: int
    query: np.ndarray
    executed: np.ndarray
    hidden: np.ndarray | None = None
    chunks: np.ndarray | None = None
    rpc_ids: tuple = ()
    capture: object | None = None

    @property
    def layout_key(self):
        return self.selector, self.layout


@dataclass(frozen=True)
class Event:
    kind: str
    window: tuple[int, int] | None = None  # Inclusive for internal supervision.
    anchor: tuple[int, int] | None = None


@dataclass(frozen=True)
class Target:
    id: str
    kind: str
    source: str
    success: bool
    warn: Event
    confirm: Event
    terminal: Event
    loss: tuple[int, int] | None
    narrow: tuple[int, int] | None = None
    mechanism: str | None = None
    dispositions: tuple = ()
    hard_windows: tuple = ()

    def event(self, channel):
        return getattr(self, channel)


def origin_layouts():
    return {(int(selector), layout): split for selector, groups in json.loads(SPLITS.read_text())["selectors"].items()
            for split, layouts in groups.items() for layout in layouts}


def allowlist(path):
    raw = json.loads(path.read_text())
    if "selectors" in raw:
        keys = {(int(selector), layout) for selector, groups in raw["selectors"].items() for layout in groups["train"]}
    else:
        keys = {tuple(item) for item in raw["train_layouts"]}
    require(keys and all(len(key) == 2 and key in origin_layouts() for key in keys), "Invalid iteration layout allowlist")
    return keys


def layout_key(row):
    key = row["selector"], row["layout"]
    require(all(type(i) is int for i in key), f"{row['id']}: layout identity must be integer")
    return key


def cell_key(row):
    return row["round"], *layout_key(row)


def registered_inputs(path, allowed=None):
    rows = read_jsonl(path)
    origins = origin_layouts()
    cells = set()
    for key, row in rows.items():
        layout = layout_key(row)
        if allowed is not None:
            require(row["split"] == "train" and layout in allowed, f"{key}: excluded from new training layouts")
        require(row["capture_split"] == origins[layout], f"{key}: capture split identity disagrees")
        require(type(row["round"]) is int and 1 <= row["round"] <= 8, f"{key}: invalid capture round")
        cell = cell_key(row)
        require(cell not in cells, f"{key}: repeated round/layout capture")
        cells.add(cell)
    return rows


def open_inputs(rows, base):
    episodes = []
    for key, row in rows.items():
        signals = row["signals"]
        hidden_available = signals["policy_hidden"]
        chunk_available = signals["policy_chunk"]
        require(type(hidden_available) is bool and type(chunk_available) is bool and hidden_available == chunk_available,
                f"{key}: expected paired synchronous signal flags")
        identity = (key, row["round"], row["selector"], row["layout"], row["split"])
        if not hidden_available:
            steps = row["steps"]
            require(type(steps) is int and steps > 0, f"{key}: invalid timeline length")
            blank = np.empty(0, dtype=np.int64)
            episodes.append(Episode(*identity, steps, blank, blank))
            continue
        cap = load_capture(row | {"split": row["capture_split"]}, base)
        require(row.get("steps", cap.steps) == cap.steps, f"{key}: declared end differs from capture")
        path = checked_file(cap.folder, cap.receipt, "record/chunks.npz")
        with np.load(path, allow_pickle=False) as chunk:
            actions, rpc_ids = chunk["chunks"], tuple(chunk["rpc_request_id"].tolist())
        episodes.append(Episode(*identity, cap.steps, cap.query_step, cap.executed_count,
                                cap.hidden, actions, rpc_ids, cap))
    supported = [ep for ep in episodes if ep.capture is not None]
    require(len({ep.capture.audit["episode_id"] for ep in supported}) == len(supported), "Duplicate capture UUID")
    require(len({ep.capture.policy_signature for ep in supported}) <= 1, "Mixed whitebox policy signature")
    return episodes


def interval(value, steps, label, start=0):
    if value is None:
        return None
    require(isinstance(value, list) and len(value) == 2 and all(type(x) is int for x in value)
            and start <= value[0] <= value[1] <= steps, f"Invalid {label}: {value!r}")
    return tuple(value)


def review_targets(path, episodes, allowed):
    reviewed = read_jsonl(path)
    require(reviewed.keys() == {ep.id for ep in episodes}, "Train input and reference IDs differ")
    targets = {}
    for ep in episodes:
        row = reviewed[ep.id]
        require(all(row[k] == getattr(ep, k) for k in ("steps", "round", "selector", "layout", "split"))
                and ep.split == "train" and ep.layout_key in allowed, f"{ep.id}: unauthorized reference identity")
        if ep.hidden is not None and row.get("policy_query_steps") is not None:
            require(row["policy_query_steps"] == ep.query.tolist(), f"{ep.id}: reference query grid differs")
        kind = row["target"] if row["coverage_verified"] else "unknown"
        require(kind in {"positive", "negative", "unknown"}, f"{ep.id}: invalid reviewed target")
        dis = tuple(row.get("risk_dispositions", []))
        loss = interval(row.get("loss_step_bounds"), ep.steps, "loss bounds", start=1)
        threat = interval(row.get("threat_window"), ep.steps, "threat window")
        confirmed = interval(row.get("loss_window"), ep.steps, "loss window")
        if confirmed:
            require(row["target"] == "positive" and loss is not None and confirmed == (loss[1], ep.steps),
                    f"{ep.id}: loss observation window disagrees with bounds")
        if threat:
            require(row["target"] == "positive" and loss is not None and
                    threat == (row["risk_confirmed_by_step"], loss[0]) and threat[0] < threat[1],
                    f"{ep.id}: threat window must end at exclusive loss lower bound")
        warn = Event("positive", (threat[0], threat[1] - 1)) if threat and kind == "positive" else Event(
            "negative" if kind == "negative" else "unknown")
        confirm = Event("positive", confirmed, loss) if confirmed and kind == "positive" else Event(
            "negative" if kind == "negative" else "unknown")
        final = row.get("terminal_failure")
        accepted = row["terminal_source"] == "accepted_sim_verdict" and row["coverage_verified"]
        terminal = Event("positive" if final else "negative") if accepted and type(final) is bool else Event("unknown")
        hard_windows = tuple((start[0], end[1]) for item in row.get("label_risks", [])
                             if item["disposition"] in ("near_miss", "recovered_disturbance")
                             and (start := interval(item["start"], ep.steps, "risk start")) is not None
                             and (end := interval(item["end"], ep.steps, "risk end")) is not None)
        targets[ep.id] = Target(ep.id, kind, "visual", row.get("success") is True, warn, confirm, terminal, loss,
                                interval(row.get("window"), ep.steps, "original narrow window"), row.get("mechanism"),
                                dis, hard_windows)
    return targets


def archive_rows(path, allowed, known_rows):
    # The full new train scope is checked before opening any episode locator.
    registered = registered_inputs(path, allowed)
    known = {cell_key(row) for row in known_rows.values()}
    return {key: row | {"signals": {"policy_hidden": True, "policy_chunk": True}}
            for key, row in registered.items() if cell_key(row) not in known}


def archive_targets(episodes, allowed):
    sys.path.insert(0, str(BENCHMARK.parent))
    from monitor import BLOCK_NAMES, first_loss, tower_state
    targets = {}
    truth = {}
    for ep in episodes:
        require(ep.split == "train" and ep.layout_key in allowed, f"{ep.id}: geometry proxy outside new train scope")
        cap = ep.capture
        path = checked_file(cap.folder, cap.receipt, "objstate.npz")
        with np.load(path, allow_pickle=False) as state:
            require(np.array_equal(state["step_idx"], np.arange(1, ep.steps + 1)) and
                    json.loads(str(state["rigid_names"])) == BLOCK_NAMES, f"{ep.id}: invalid teacher clock")
            loss = first_loss(tower_state(*(state[n] for n in ("rigid_pos", "rigid_quat", "rigid_linvel", "rigid_angvel"))))
        success = cap.receipt["verdict"] == "pass"
        kind = "positive" if loss else "negative"
        res = (loss["step"], loss["confirmed"]) if loss else None
        warn = Event(kind, (max(res[0] - 25, 0), res[0] - 1)) if loss else Event(kind)
        confirm = Event(kind, (res[1], ep.steps), res) if loss else Event(kind)
        final = Event("negative" if success else "positive")
        targets[ep.id] = Target(ep.id, kind, "proxy", success, warn, confirm, final, res)
        truth[ep.id] = {"objstate_sha256": cap.receipt["files"]["objstate.npz"]["sha256"], "proxy_first_loss": loss}
    return targets, truth


def capture_inventory(episodes):
    for ep in episodes:
        cap = ep.capture
        identity = {"id": ep.id, "selector": ep.selector, "layout": ep.layout, "round": ep.round,
                    "split": ep.split, "steps": ep.steps, "queries": ep.query.tolist()}
        if cap is None:
            yield identity | {"policy_hidden": False}
            continue
        files = cap.receipt["files"]
        yield identity | {"policy_hidden": True, "capture_split": cap.split, "capture_uuid": cap.audit["episode_id"],
                          "policy_seed": cap.audit["policy_seed"], "sample_k": cap.audit["sample_k"],
                          "whitebox_sha256": files["record/whitebox.npz"]["sha256"],
                          "chunks_sha256": files["record/chunks.npz"]["sha256"]}
