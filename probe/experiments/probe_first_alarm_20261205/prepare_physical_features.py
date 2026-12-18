"""Extract frozen q50 feature views from reset q25/q50 development captures."""
import argparse
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from prepare_layer_views import EARLY, EXPERT, LATE, compact


def records(run, trace_file, probes, challengers):
    sys.path[:0] = [str(probes / "v3"), str(probes / "v2"), str(probes), str(challengers)]
    from cache_layers import read_packet
    from prepare import get_modality_features
    from prepare_challengers import proprio, views

    names = ("vlm_mid", "ae", "ae_mean", "ae_slots")
    with gzip.open(trace_file, "rt") as scored:
        for line in scored:
            row = json.loads(line)
            case = row["case"]
            arm = run / "full_development" / case / row.get("capture_arm", row["truth"]["arm"])
            observations = [json.loads(line) for line in (arm / "probe/alignment.jsonl").read_text().splitlines()]
            ticks = [q["control_step"] for q in observations]
            if ticks != [q["t"] for q in row["capture"]]:
                raise ValueError(f"Score and feature clocks disagree for {case}")
            vt, at, middle = [], [], []
            for q in observations:
                with np.load(arm / "probe" / q["probe_chunk"] / "arrays.npz", allow_pickle=False) as packet:
                    visual, expert, *_ = read_packet(packet)
                    data = get_modality_features(packet, names)
                middle.append([data[name].astype(np.float16) for name in names])
                vt.append(visual)
                at.append(expert)
            vision, ae = views(*(np.stack(values) for values in zip(*middle, strict=True)))
            visual = np.stack(vt)
            early, late, expert = compact(visual[:, EARLY], visual[:, LATE], np.stack(at)[:, EXPERT])
            features = dict(vision=vision, ae=ae, early=early, late=late, expert=expert,
                            proprio=proprio(arm, ticks))
            yield case, ticks, features


def save(out, captured):
    if not captured:
        raise ValueError("No physical rows to pack")
    length = max(len(steps) for _, steps, _ in captured)
    shape = (len(captured), length)
    keys = captured[0][2].keys()
    packed = {name: np.zeros((*shape, captured[0][2][name].shape[-1]), dtype=np.float32) for name in keys}
    ticks = np.full(shape, -1, dtype=np.int32)
    for i, (_, steps, views) in enumerate(captured):
        ticks[i, :len(steps)] = steps
        for name, f in views.items():
            if not np.isfinite(f).all():
                raise ValueError(f"Unexpected nonfinite {name}")
            packed[name][i, :len(steps)] = f
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, ids=np.array([r[0] for r in captured]), steps=ticks, **packed)
    temporary.replace(out)
    print(f"{out}: {len(captured)} physical trajectories", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--trace-file", type=Path, required=True)
    cli.add_argument("--probes", type=Path, required=True)
    cli.add_argument("--challengers", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    params = cli.parse_args()
    save(params.out, list(records(params.run, params.trace_file, params.probes, params.challengers)))
