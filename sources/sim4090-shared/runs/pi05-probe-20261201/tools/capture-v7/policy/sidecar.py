"""Write one complete Pi0.5 action query as an episode-local sidecar directory."""

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import time

from ml_dtypes import bfloat16
import numpy as np


SCHEMA = "pi05-hidden-v1"
CELL_KEYS = ("round", "task", "selector", "layout")
BF16_SHAPES = {
    "vlm_pooled": (19, 4, 2048),
    "ae_pooled": (19, 10, 1024),
    "ae_final_tokens": (10, 50, 1024),
    "ae_selected_tokens": (3, 2, 50, 1024),
}
ARRAY_SPECS = {
    "token_ids": ((200,), "<i4"),
    "token_mask": ((200,), "?"),
    "modality_valid_counts": ((4,), "<i4"),
    "instruction_token_mask": ((200,), "?"),
    "state_token_mask": ((200,), "?"),
    "text_span_known": ((), "?"),
    "denoise_t": ((10,), "<f4"),
    "selected_layers": ((3,), "<i4"),
    "selected_steps": ((2,), "<i4"),
    "selected_t": ((2,), "<f4"),
    "predicted_actions": ((50, 14), "<f8"),
}


def clock(mark):
    return {f"{mark}_monotonic_ns": time.monotonic_ns(), f"{mark}_unix_ns": time.time_ns()}


@dataclass(frozen=True)
class Episode:
    identity: dict
    policy_seed: int
    dataset: str
    probe_path: Path

    @classmethod
    def load(cls, work, task):
        spec = json.loads((work / "episode-probe.json").read_text(encoding="utf-8"))
        identity = {key: spec[key] for key in CELL_KEYS}
        if not isinstance(identity["round"], str) or not re.fullmatch(r"round-\d{2}", identity["round"]):
            raise ValueError("episode-probe.json has an invalid round")
        if identity["task"] != task:
            raise ValueError(f"episode task {identity['task']!r} does not match server task {task!r}")
        selector, layout = identity["selector"], identity["layout"]
        if any(type(value) is not int or value < 0 for value in (selector, layout)):
            raise ValueError("selector and layout must be nonnegative integers")
        seed = spec["policy_seed"]
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("policy_seed must be a uint32 integer")
        if seed != int((work / "episode-seed").read_text(encoding="utf-8")):
            raise ValueError("episode seed and probe context disagree")
        dataset = spec["dataset"]
        if not isinstance(dataset, str) or not dataset:
            raise ValueError("episode-probe.json must name a dataset")

        probe_path = Path(spec["probe_path"])
        if not probe_path.is_absolute():
            raise ValueError("probe_path must be absolute")
        probe_path = probe_path.resolve()
        relative = probe_path.relative_to(work.resolve()).parts
        expected_suffix = (task, f"selector{selector}", f"layout{layout}", "probe")
        if len(relative) != 5 or relative[1:] != expected_suffix:
            raise ValueError("probe_path must name this cell's probe directory in its private attempt")
        return cls(identity, seed, dataset, probe_path)

    def query_identity(self, index):
        return self.identity | {"query_idx": index}


def _storage_arrays(hidden, actions):
    expected_hidden = BF16_SHAPES.keys() | (ARRAY_SPECS.keys() - {"predicted_actions"})
    if hidden.keys() != expected_hidden:
        raise ValueError(f"capture array names differ from schema: {hidden.keys() ^ expected_hidden}")

    arrays = {}
    for name, shape in BF16_SHAPES.items():
        value = np.asarray(hidden[name])
        if value.shape != shape or value.dtype != np.dtype(bfloat16):
            raise ValueError(f"{name}: expected bfloat16 {shape}, got {value.dtype} {value.shape}")
        # NPY cannot describe ml_dtypes' BF16 natively. Keep its exact bits in
        # a portable little-endian uint16 array, with the logical dtype in JSON.
        arrays[name] = value.view(np.uint16).astype("<u2", copy=False)

    for name, (shape, dtype) in ARRAY_SPECS.items():
        value = np.asarray(actions if name == "predicted_actions" else hidden[name])
        if value.shape != shape or not np.can_cast(value.dtype, dtype, casting="safe"):
            raise ValueError(f"{name}: expected {dtype} {shape}, got {value.dtype} {value.shape}")
        arrays[name] = value.astype(dtype, copy=False)
    return arrays


def write_query(episode, query_idx, *, rpc, timing, hidden, actions):
    """Publish the array archive and metadata together, before replying to the RPC."""
    arrays = _storage_arrays(hidden, actions)
    manifest = {
        name: {
            "shape": list(value.shape),
            "dtype": "bfloat16" if name in BF16_SHAPES else value.dtype.name,
            "storage_dtype": value.dtype.str,
        }
        for name, value in arrays.items()
    }
    root = episode.probe_path / "hidden"
    # The legacy farm owns creation of the cell directory and the simulator
    # may already have made probe/ for its index. Never create ancestors.
    episode.probe_path.mkdir(exist_ok=True)
    root.mkdir(exist_ok=True)
    chunk = root / f"query-{query_idx:06d}"
    if chunk.exists():
        raise FileExistsError(chunk)
    with TemporaryDirectory(dir=root, prefix=f".{chunk.name}-") as staging:
        pending = Path(staging)
        with (pending / "arrays.npz").open("xb") as handle:
            np.savez(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        # Both the sidecar and reply report when the array data finished
        # writing. The directory is published before the server can reply.
        timing = timing | clock("capture_written")
        record = {
            "schema": SCHEMA,
            **episode.query_identity(query_idx),
            "policy_seed": episode.policy_seed,
            "dataset": episode.dataset,
            "rpc": rpc,
            "timing": timing,
            "arrays": manifest,
        }
        with (pending / "query.json").open("x", encoding="utf-8") as handle:
            json.dump(record, handle, separators=(",", ":"), allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        pending.rename(chunk)
    return chunk.relative_to(episode.probe_path).as_posix(), timing


def decode_bf16_bits(storage):
    """Recover a native NumPy/ml_dtypes BF16 array without changing the bits."""
    words = np.asarray(storage)
    if words.dtype.str != "<u2":
        raise ValueError(f"Expected little-endian uint16 BF16 storage, got {words.dtype.str}")
    return words.astype(np.uint16, copy=False).view(bfloat16)
