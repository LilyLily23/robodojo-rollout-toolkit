"""Stock aligned RoboDojo execution with the frozen v2 controller or a fixed prefix."""

from hashlib import sha256
import json
import os
from pathlib import Path
from time import monotonic_ns

from online import CadenceV2, OnlineV2
from adaptive_farm import AdaptiveAlignment, RolloutAlignment, adaptive_source, launch

FLAG = "RD_ADAPTIVE_V2_INSIDE_LEGACY"


class V2Alignment(AdaptiveAlignment):
    def __init__(self, metadata, root, profile, fixed=None):
        RolloutAlignment.__init__(self, metadata)
        self.probe = OnlineV2(root, self.metadata["task"])
        self.cadence = CadenceV2(self.probe.release["policies"][profile], fixed)
        self.budget = round(100 * self.cadence.rule.budget)
        self.weights_sha = sha256((root / "release.json").read_bytes()).hexdigest()
        self.profile = profile

    def query(self, client, query_idx, **kwargs):
        selected = super().query(client, query_idx, **kwargs)
        self.pending.update(profile=self.profile, planned_query_after=len(selected),
                            prefix_ready_monotonic_ns=monotonic_ns())
        return selected


def run():
    driver = Path(os.environ["RD_PROBE_LEGACY_DRIVER"]).resolve(strict=True)
    meta = Path(os.environ["RD_PROBE_EPISODE"]).resolve(strict=True)
    root = Path(os.environ["RD_ADAPTIVE_RUN"]).resolve(strict=True)
    release = json.loads((root / "release.json").read_text())
    case = json.loads(meta.read_text())
    split = os.environ.get("RD_ADAPTIVE_SPLIT", "fit")
    identity = tuple(case[key] for key in ("task", "selector", "layout"))
    if split not in {"fit", "validation"} or identity not in map(tuple, release["assignment"][split]):
        raise ValueError(f"Layout {identity} is not eligible for the {split} run")
    profile = os.environ.get("RD_ADAPTIVE_PROFILE", "flexible")
    fixed = os.environ.get("RD_ADAPTIVE_FIXED_PREFIX")
    hook = V2Alignment(meta, root, profile, None if fixed is None else int(fixed))
    code = compile(adaptive_source(driver), str(driver), "exec")
    exec(code, {"__name__": "__main__", "__file__": str(driver), "__package__": None, "_probe": hook})
    if not hook.committed:
        raise RuntimeError("Simulator closed before publishing the aligned execution")


if __name__ == "__main__":
    if os.environ.get(FLAG) == "1":
        run()
    else:
        launch(Path(__file__).resolve(), run, FLAG)
