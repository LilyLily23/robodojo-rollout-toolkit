"""Score a frozen v2 ensemble from same-query sidecars with causal recurrent state."""

from hashlib import sha256
import json
from time import monotonic_ns

import numpy as np
import torch

from features import BLOCKS, HEADS, TASKS, RiskNetwork, Setting, flatten_blocks, history_signal, phase_signal, plan_signal
from prepare import PLAN_LENGTH, get_modality_features
from rules import Rule, prefixes


class Ensemble:
    def __init__(self, file, task):
        saved = torch.load(file, map_location="cpu", weights_only=True)
        if saved["schema"] != "rd-ab-probe-v2" or tuple(saved["heads"]) != HEADS or tuple(saved["tasks"]) != TASKS:
            raise ValueError(f"Incompatible checkpoint {file}")
        self.config = Setting(**saved["config"])
        self.project = {name: [{k: v.numpy() for k, v in p.items()} for p in specs]
                        for name, specs in saved["transforms"].items()}
        self.models = []
        self.carry = [None] * len(saved["models"])
        self.task = torch.tensor([TASKS.index(task)])
        for member in saved["models"]:
            model = RiskNetwork(self.config, member["encode.0.weight"].shape[-1])
            model.load_state_dict(member)
            self.models.append(model.eval())

    @torch.inference_mode()
    def score(self, packet, step):
        x = torch.from_numpy(flatten_blocks(packet, self.config, self.project))[None, None]
        phase = torch.from_numpy(phase_signal(step))[None, None]
        stacked = []
        for i, model in enumerate(self.models):
            logits, self.carry[i] = model(x, phase, self.task, self.carry[i])
            stacked.append(logits.sigmoid()[0, 0].numpy())
        return np.mean(stacked, axis=0)


class OnlineV2:
    def __init__(self, root, task):
        self.release = json.loads((root / "release.json").read_text())
        if self.release["schema"] != "rd-steering-release-v2":
            raise ValueError("Unexpected release schema")
        self.ensembles = []
        self.weights = []
        self.step = None
        self.plan = None
        self.history = np.zeros((50, 14), dtype=np.float32)
        for row in self.release["models"]:
            file = root / row["file"]
            if sha256(file.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError(f"Checkpoint content differs from calibrated model {file}")
            self.ensembles.append(Ensemble(file, task))
            self.weights.append(row["weight"])
        self.blocks = {key for ensemble in self.ensembles for key, _ in BLOCKS[ensemble.config.bank]}
        self.capture_blocks = {"vlm_last" if name == "vlm_combined" else name for name in self.blocks - {"plan", "history"}}

    def score(self, path, step):
        first = self.step is None
        elapsed = 0 if first else step - self.step
        if (first and step != 0) or (not first and not 0 < elapsed <= PLAN_LENGTH):
            raise ValueError(f"Invalid observation step {step} after {self.step}")
        entered = monotonic_ns()
        with np.load(path, allow_pickle=False) as packet:
            features = {key: value.astype(np.float16) for key, value in get_modality_features(packet, self.capture_blocks).items()}
            plan = packet["predicted_actions"].astype(np.float32)
        if plan.shape != (50, 14) or not np.isfinite(plan).all() or any(not np.isfinite(v).all() for v in features.values()):
            raise ValueError(f"Invalid feature packet {path}")
        if elapsed:
            self.history = np.concatenate((self.history[elapsed:], self.plan[:elapsed]), axis=0)
        features["plan"] = plan_signal(plan, step)
        features["history"] = history_signal(self.history, step)
        scores = np.average([model.score(features, step) for model in self.ensembles], axis=0, weights=self.weights)
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite ensemble score")
        overlap = 0 if first else PLAN_LENGTH - elapsed
        tce = float(np.mean((plan[:overlap] - self.plan[-overlap:]) ** 2)) if overlap else None
        self.step, self.plan = step, plan
        return {"risk": dict(zip(HEADS, map(float, scores), strict=True)),
                "tce_overlap_steps": overlap, "tce_raw_mse": tce,
                "score_start_monotonic_ns": entered, "score_ready_monotonic_ns": monotonic_ns()}


class CadenceV2:
    def __init__(self, policy, fixed=None):
        self.rule = Rule(**policy["params"])
        self.cutoff = policy["cutoff"]
        self.fixed = fixed
        if fixed is not None and not 1 <= fixed <= 50:
            raise ValueError("Fixed control prefix must be in [1, 50]")

    def choose(self, risk):
        if self.fixed is not None:
            return self.fixed, "fixed"
        prefix = int(prefixes(self.rule, self.cutoff, risk))
        return prefix, {
            50: "under_threshold", self.rule.short: "early_risk_short", self.rule.medium: "early_risk_medium",
        }[prefix]
