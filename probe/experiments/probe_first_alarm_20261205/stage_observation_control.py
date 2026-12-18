"""From an isolated uniform runner, enforce q50 plans with q25 capture only."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path


ANCHOR = "        row.update(reading, selected_prefix=length, prefix_reason=reason, after_shortening=prior_soft,"
CONTROL = """        if self.observe_each_block and self.observe_only and not self.should_end:
            # Experimental full-midpoint capture: no probe decision can change the q50 plan.
            if t % 50 == 0:
                self.cached_plan = t, np.column_stack([[action[k] for action in proposal] for k in ARMS])
                executed_plan, reason = proposal, 'fixed_midpoint_observation'
                row.pop('retained_from_control_step', None)
            else:
                source_step, source_plan = self.cached_plan
                if t - source_step != 25:
                    raise RuntimeError('Observation control lost the q50 block boundary')
                executed_plan, reason = actions(source_plan[25:]), 'observe_keep_original'
                row['retained_from_control_step'] = source_step
            length, far_replan_rule = 25, None
"""


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("runner", type=Path)
    cli.add_argument("matched_plan", type=Path)
    cli.add_argument("observation_plan", type=Path)
    args = cli.parse_args()
    target = args.runner / "r3r4_probe/adaptive_v4/live.py"
    source = target.read_text()
    if source.count(ANCHOR) != 1 or CONTROL in source:
        raise ValueError("Unexpected original uniform runner")
    result = source.replace(ANCHOR, CONTROL + ANCHOR, 1)
    compile(result, str(target), "exec")
    patched = target.with_suffix(".new")
    patched.write_text(result)
    patched.replace(target)
    data = json.loads(args.matched_plan.read_text())
    data["scope"] = "q25 snapshots, retaining q50 boundary plan; same seeds as the new-seed fixed q25/q50 arms."
    for entry in data["full_development"]:
        entry.update(observe_each_block=True, observe_only=True, shadow_q50=False)
    data["runner_live_sha256"] = sha256(target.read_bytes()).hexdigest()
    data["original_live_sha256"] = sha256(source.encode()).hexdigest()
    args.observation_plan.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
