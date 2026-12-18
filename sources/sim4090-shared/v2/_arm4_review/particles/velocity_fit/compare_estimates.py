"""Compare position derivatives with the live velocity sampled at the same time."""
import argparse
import json
from pathlib import Path

import numpy as np

# (first offset, last offset, polynomial degree), in recorded control steps.
FITS = {
    "backward_2": (-1, 0, 1),
    "backward_quadratic_3": (-2, 0, 2),
    "past_linear_4": (-3, 0, 1),
    "central_3": (-1, 1, 1),
    "centered_quadratic_5": (-2, 2, 2),
}


def derivative(x, dt, first, last, degree, rows):
    offsets = np.arange(first, last + 1)
    a = np.vander(offsets, N=degree + 1, increasing=True)
    weights = np.linalg.pinv(a)[1] / dt
    return sum(weight * x[rows + i] for i, weight in zip(offsets, weights))


def velocity_error(estimate, reference, fast):
    delta = np.linalg.norm(estimate - reference, axis=2)
    return {
        "rms_m_per_s": float(np.sqrt(np.square(delta).mean())),
        "rms_at_least_0_10_m_per_s": (
            float(np.sqrt(np.square(delta[fast]).mean())) if fast.any() else None
        ),
        "p95_m_per_s": float(np.percentile(delta, 95)),
    }


def test(path):
    report = json.loads(path.with_suffix(".json").read_text())
    dt = report["dt_physics_s"] * report["physics_steps_per_action"]
    with np.load(path, allow_pickle=False) as f:
        x = f["positions"]
        v = f["velocities"]
        steps = f["sample_step"]
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError(f"{path}: invalid sampling interval {dt}")
    if (x.ndim != 3 or x.shape != v.shape or x.shape[2] != 3 or not x.shape[1]
            or len(steps) != len(x) or len(x) < 6 or not np.all(np.diff(steps) == 1)):
        raise ValueError(f"{path}: expected matching particle arrays on consecutive steps")
    rows = np.arange(3, len(x) - 2)
    reference = v[rows]
    speed = np.linalg.norm(reference, axis=2)
    fast = speed >= 0.10
    result = {
        "archive_initial_positions_exact": report["first_matches_archive"],
        "sampled_range": [report["first_step"], report["last_step"]],
        "duration_between_samples_seconds": dt,
        "compared_control_frames": len(rows),
        "compared_particle_samples": int(speed.size),
        "samples_at_least_0_10_m_per_s": int(fast.sum()),
        "fits": {"zero": velocity_error(0.0, reference, fast)},
    }
    for method, params in FITS.items():
        estimate = derivative(x, dt, *params, rows)
        result["fits"][method] = velocity_error(estimate, reference, fast)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("traces", nargs="+", type=Path)
    args = p.parse_args()
    print(json.dumps({str(path): test(path) for path in args.traces}, indent=2))
