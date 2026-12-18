"""Shared WebSocket and on-disk contract for the tower π0.5 capture."""

from dataclasses import asdict, dataclass
import hashlib
import json
import re

PROTOCOL = "tower-pi05-capture/v1"
REQUEST_FIELD = "_tower_capture"
INFER_METHOD = "capture_infer"
INFO_METHOD = "capture_info"
TASK = "build_tower"
CHECKPOINT_NAME = "RoboDojo-sim-arx_x5-joint-0"
CHECKPOINT_STEP = 59999
TRAIN_CONFIG = "pi05_base_aloha_full_sim_arx-x5_seed_0"
NORM_REPO = "arx_x5_sim"
FLOW_STEPS = 10
HORIZON = 50
NATIVE_DIM = 32
HIDDEN_DIM = 1024
ACTION_KEYS = (
    "left_arm_joint_state", "right_arm_joint_state",
    "left_ee_joint_state", "right_ee_joint_state",
)
ACTION_WIDTHS = (6, 6, 1, 1)
ACTION_DIM = sum(ACTION_WIDTHS)
CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
RNG_SCHEME = "jax-threefry2x32-sequential-split-v1"


def integer(value, label, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{label} must be an integer in [{low}, {high}]")
    return value


@dataclass(frozen=True)
class Episode:
    round: str
    selector: int
    layout: int
    policy_seed: int

    def __post_init__(self):
        if not isinstance(self.round, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", self.round):
            raise ValueError("round must be a 1–64 character label starting with a letter or digit")
        integer(self.selector, "selector", 0, 2)
        integer(self.layout, "layout", 0, 2**31 - 1)
        integer(self.policy_seed, "policy_seed", 0, 2**32 - 1)

    @classmethod
    def from_dict(cls, data):
        return cls(data["round"], data["selector"], data["layout"], data["policy_seed"])

    def path(self, root):
        return root / TASK / f"selector{self.selector}" / f"layout{self.layout}"

    def query(self, episode_id, query_index, query_step):
        return {**asdict(self), "episode_id": episode_id,
                "query_index": query_index, "query_step": query_step}


def parse_query(data):
    if not isinstance(data, dict):
        raise ValueError(f"missing {REQUEST_FIELD} query header")
    episode = Episode.from_dict(data)
    episode_id = data["episode_id"]
    if not isinstance(episode_id, str) or not re.fullmatch(r"[0-9a-f]{32}", episode_id):
        raise ValueError("episode_id must be a 32-character UUID hex string")
    index = integer(data["query_index"], "query_index", 0, 1199)
    step = integer(data["query_step"], "query_step", 0, 1199)
    if index * HORIZON != step:
        raise ValueError("query_step must be query_index * action horizon")
    return episode.query(episode_id, index, step)


def canonical_chunk(actions):
    """In stock chunks.npz order, after unpacking the post-transform policy output."""
    import numpy as np

    if not isinstance(actions, (list, tuple)) or len(actions) != HORIZON:
        raise ValueError(f"expected {HORIZON} joint commands")
    chunk = np.empty((HORIZON, ACTION_DIM), dtype=np.float64)
    for row, action in zip(chunk, actions):
        if not isinstance(action, dict) or set(action) != set(ACTION_KEYS):
            raise ValueError(f"unexpected joint command keys: {action!r}")
        offset = 0
        for key, width in zip(ACTION_KEYS, ACTION_WIDTHS):
            values = np.asarray(action[key], dtype=np.float64)
            if values.shape != (width,):
                raise ValueError(f"{key} has shape {values.shape}, expected {(width,)}")
            row[offset:offset + width] = values
            offset += width
    if not np.isfinite(chunk).all():
        raise ValueError("policy chunk has non-finite commands")
    return chunk


def check_hidden(hidden):
    import numpy as np

    hidden = np.asarray(hidden)
    if hidden.shape != (HIDDEN_DIM,) or hidden.dtype != np.float32 or not np.isfinite(hidden).all():
        raise ValueError(f"expected finite float32 hidden[{HIDDEN_DIM}], got {hidden.shape} {hidden.dtype}")
    return hidden


def pair_digest(query, chunk, hidden):
    """Hash exactly the echoed query header, post-transform commands and pooled hidden."""
    import numpy as np

    digest = hashlib.sha256()
    digest.update(json.dumps(query, separators=(",", ":"), sort_keys=True).encode())
    digest.update(b"\0")
    digest.update(np.asarray(chunk, dtype="<f8").tobytes(order="C"))
    digest.update(np.asarray(hidden, dtype="<f4").tobytes(order="C"))
    return digest.hexdigest()


def sha256_file(path):
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def check_policy_info(info):
    expected = {
        "protocol": PROTOCOL, "task": TASK, "checkpoint_name": CHECKPOINT_NAME,
        "checkpoint_step": CHECKPOINT_STEP, "train_config_name": TRAIN_CONFIG,
        "norm_repo": NORM_REPO, "rng": RNG_SCHEME, "denoise_steps": FLOW_STEPS,
        "action_horizon": HORIZON, "action_dim": ACTION_DIM, "native_action_dim": NATIVE_DIM,
        "hidden_dim": HIDDEN_DIM, "action_type": "joint", "prng_impl": "threefry2x32",
    }
    if not isinstance(info, dict) or any(info.get(k) != v for k, v in expected.items()):
        raise ValueError("server does not advertise the tower π0.5 capture contract")
    integer(info.get("sample_k"), "sample_k", 1, 32)
    if not isinstance(info.get("checkpoint_path"), str) or not info["checkpoint_path"]:
        raise ValueError("policy checkpoint path is absent")
    for name in ("policy", "checkpoint"):
        hashes = info.get(f"{name}_sha256")
        if not isinstance(hashes, dict) or not hashes or not all(
            isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) for value in hashes.values()
        ):
            raise ValueError(f"invalid {name} provenance hashes")
    return info
