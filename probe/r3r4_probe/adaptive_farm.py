"""Execute the stock RoboDojo farm driver with a per-query prefix selector."""

from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
from time import monotonic_ns

from adaptive import Cadence, OnlineProbe
from data import PLAN_LENGTH

HERE = Path(__file__).resolve().parent
STAGE = Path(os.environ.get("RD_PROBE_STAGE", HERE.parents[1] / ".delivery-20261201-stage/probe-2round"))
sys.path[:0] = [str(STAGE / "alignment"), str(STAGE / "launcher")]
from rollout_alignment import RolloutAlignment
from run_aligned_farm import instrument


class AdaptiveAlignment(RolloutAlignment):
    def __init__(self, metadata, results, weights, fixed_prefix=None, budget=10):
        super().__init__(metadata)
        thresholds = results["models"]["SAFE-LSTM"]["event_operating_points"]
        self.cadence = Cadence(thresholds[f"a25@{budget}"]["calibration"]["value"],
                               thresholds[f"a50@{budget}"]["calibration"]["value"],
                               fixed_prefix=fixed_prefix)
        self.probe = OnlineProbe(weights, self.metadata["task"])
        if self.probe.config["route"] != "SAFE-LSTM" or self.probe.config != results["models"]["SAFE-LSTM"]["config"]:
            raise ValueError("Adaptive runner requires the selected SAFE-LSTM event checkpoint")
        self.weights_sha = sha256(weights.read_bytes()).hexdigest()
        if self.weights_sha != results["models"]["SAFE-LSTM"]["checkpoint_sha256"]:
            raise ValueError("Probe weights differ from the calibrated checkpoint")
        self.budget = budget

    def observe(self, step):
        if self.rows:
            previous = self.rows[-1]
            if previous["executed_end_step"] - previous["executed_start_step"] != previous["selected_prefix"]:
                raise ValueError("Started another query after a terminal truncation")
        return super().observe(step)

    def query(self, client, query_idx, **kwargs):
        actions = super().query(client, query_idx, **kwargs)
        row = self.pending
        if len(actions) != PLAN_LENGTH:
            raise ValueError("Expected a full 50-step plan from the historical policy")
        reading = self.probe.score(self.probe_path / row["probe_chunk"] / "arrays.npz", row["control_step"])
        length, reason = self.cadence.choose(reading["risk"])
        if not row["response_monotonic_ns"] <= reading["score_start_monotonic_ns"] <= reading["score_ready_monotonic_ns"]:
            raise RuntimeError("Probe score was evaluated outside the action response clock")
        row.update(reading, selected_prefix=length, prefix_reason=reason, probe_sha256=self.weights_sha,
                   calibration_budget_percent=self.budget)
        return actions[:length]

    def issue(self, step):
        row = self.pending
        if step != row["control_step"]:
            return
        row["first_command_monotonic_ns"] = monotonic_ns()
        if row["first_command_monotonic_ns"] < row["score_ready_monotonic_ns"]:
            raise RuntimeError("First command issued before scoring finished")

    def finish_query(self, step):
        row = self.pending
        if row is None or int(self.env.take_action_cnt[0]) != step:
            raise RuntimeError("Action interval is missing or the simulator clock diverged")
        start = row["control_step"]
        previous = self.rows[-1]["executed_end_step"] if self.rows else 0
        if start != previous or not 0 < step - start <= row["selected_prefix"] or "first_command_monotonic_ns" not in row:
            raise RuntimeError("Invalid executed subchunk")
        row.update(executed_start_step=start, executed_end_step=step)
        self.rows.append(row)
        self.pending = None


def adaptive_source(driver):
    source = instrument(driver)
    anchor = "                env.take_action(action)\n"
    if source.count(anchor) != 1:
        raise ValueError(f"Unexpected action issuance in {driver}")
    return source.replace(anchor, "                _probe.issue(step)\n" + anchor, 1)


def validate_layout(path, metadata, split):
    assignment = json.loads(path.read_text())
    key = tuple(metadata[k] for k in ("task", "selector", "layout"))
    if split not in {"development", "closed_loop"} or key not in map(tuple, assignment[split]):
        raise ValueError(f"Layout {key} is outside the declared {split} split")


def run():
    driver = Path(os.environ["RD_PROBE_LEGACY_DRIVER"]).resolve(strict=True)
    spec = Path(os.environ["RD_PROBE_EPISODE"]).resolve(strict=True)
    experiment = Path(os.environ["RD_ADAPTIVE_RUN"]).resolve(strict=True)
    weights = experiment / "SAFE-LSTM.pt"
    results = json.loads((experiment / "results.json").read_text())
    site = json.loads(spec.read_text())
    validate_layout(experiment / "layouts.json", site, os.environ.get("RD_ADAPTIVE_SPLIT", "development"))
    fixed = os.environ.get("RD_ADAPTIVE_FIXED_PREFIX")
    budget = int(os.environ.get("RD_ADAPTIVE_BUDGET", "10"))
    alignment = AdaptiveAlignment(spec, results, weights, None if fixed is None else int(fixed), budget)
    code = compile(adaptive_source(driver), str(driver), "exec")
    exec(code, {"__name__": "__main__", "__file__": str(driver), "__package__": None, "_probe": alignment})
    if not alignment.committed:
        raise RuntimeError("Simulator exited without a committed alignment index")


def launch(entry=__file__, run_entry=run, legacy_flag="RD_ADAPTIVE_INSIDE_LEGACY"):
    from farm_sim62 import configure_farm_renderer
    import run_legacy

    if version("isaacsim").startswith("5.1."):
        from isaaclab.app import AppLauncher

        configure_farm_renderer(AppLauncher)
        run_entry()
        return
    suite = Path(os.environ["RAW_SIM_ROOT"]).resolve(strict=True)
    repo = Path(os.environ["RD_ROOT"]).resolve(strict=True)
    pinned = suite / "projects/robodojo-x1pro/third_party"
    third_party = pinned if pinned.is_dir() else repo / "third_party"
    sys.argv[1:] = ["--lab", str(third_party / "IsaacLab"), "--curobo", str(third_party / "curobo"),
                    "--repo", str(repo), "--entry", str(entry), "--", *sys.argv[1:]]
    legacy = run_legacy.patch_legacy_launcher
    run_legacy.patch_legacy_launcher = lambda experience: configure_farm_renderer(legacy(experience))
    os.environ[legacy_flag] = "1"
    run_legacy.main()


if __name__ == "__main__":
    if os.environ.get("RD_ADAPTIVE_INSIDE_LEGACY") == "1":
        run()
    else:
        launch()
