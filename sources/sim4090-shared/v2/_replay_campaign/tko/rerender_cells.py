"""Re-render delivered ARM4 cells on one GPU using a fresh simulation for each cell."""

import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import subprocess
import tempfile


def build_entry(root, row, suffix_override=None):
    cell = root / row["rel_dir"]
    attempt = int(row["success_attempt"])
    episode = json.loads((cell / f"attempt{attempt}_episode.json").read_text())
    if not episode["success"] or int(episode["switch_step"]) != int(row["switch_step"]):
        raise ValueError(f"Episode and manifest disagree for {cell}")
    objstate = Path(episode["restore_objstate"])
    traj = objstate.with_name("traj.npz")
    suffix = cell / f"attempt{attempt}_suffix.npz"
    if suffix_override is not None:
        alt = Path(suffix_override) / row["rel_dir"] / suffix.name
        if alt.is_file():
            suffix = alt
    for path in (objstate, traj, suffix):
        if not path.is_file():
            raise FileNotFoundError(path)
    base = {
        "policy": row["policy"], "pass": row["pass"], "task": row["task"],
        "selector": int(row["selector"]), "layout": int(row["layout"]), "t": float(row["t"]),
        "attempt": attempt, "npz": str(suffix), "objstate": str(objstate),
        "switch_step": int(episode["switch_step"]), "L": int(row["task_L"]),
        "anchor_step": int(episode["restore_report"]["anchor_plan"]["anchor_step"]),
        "suffix_steps": int(episode["suffix_steps"]), "rel": row["rel_dir"],
    }
    return base, traj


def render_one(worker, gpu, out, entry, traj, *, estimate_fluid_velocity=False,
               refresh_surface=False, verdict_only=False, no_obs=False):
    result = out / entry["rel"] / "rerender.json"
    stem = entry["rel"].replace("/", "_")
    with (out / f".{stem}.lock").open("a") as lock, tempfile.TemporaryDirectory(prefix="arm4-cell-") as tmp:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        temp = Path(tmp)
        manifest = temp / "manifest.json"
        manifest.write_text(json.dumps([entry]))
        queue = temp / "cells.tsv"
        queue.write_text("\t".join(map(str, (
            entry["selector"], entry["layout"], entry["t"], traj, entry["objstate"],
            entry["switch_step"], f"{entry['policy']}/{entry['pass']}",
        ))) + "\n")
        log = out / f"{stem}.log"
        if result.is_file():
            completed = json.loads(result.read_text())
            if completed.get("estimate_fluid_velocity", False) != estimate_fluid_velocity:
                raise ValueError(f"{result}: use a separate output directory for a different velocity option")
            if bool(completed.get("refresh_surface")) != refresh_surface:
                raise ValueError(f"{result}: use a separate output directory for a different refresh option")
            print(f"Existing result {result}", flush=True)
            return
        print(f"Rendering {entry['rel']} to {out}", flush=True)
        with log.open("w") as fd:
            proc = subprocess.run(
                ["timeout", "-k", "20", "1800", "bash", str(worker), str(gpu), str(queue),
                 str(manifest), str(out), entry["task"], str(entry["L"]),
                 "--selector", str(entry["selector"]),
                 *(["--estimate-fluid-velocity"] if estimate_fluid_velocity else []),
                 *(["--refresh-surface"] if refresh_surface else []),
                 *(["--verdict-only"] if verdict_only else []),
                 *(["--no-obs"] if no_obs else [])],
                stdout=fd, stderr=subprocess.STDOUT, check=False,
                env={**os.environ, "ARM4_DRIVER": str(worker.parent / "fixed/rerender_arm4.py")},
            )
        if proc.returncode or not result.is_file():
            raise RuntimeError(f"{entry['rel']}: worker return {proc.returncode}; see {log}")


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arm4", type=Path,
                        default=Path("/mnt/public/hhx/Sim/delivery_20261118/data/arm4"))
    parser.add_argument("--queue", type=Path, help="Newline-delimited ARM4 relative paths")
    parser.add_argument("--estimate-fluid-velocity", action="store_true",
                        help="Estimate fluid velocity at the anchor from the preceding sample, when available")
    parser.add_argument("--suffix-override", type=Path, default=None,
                        help="Directory holding replacement attempt<N>_suffix.npz files "
                             "(diagnostic controls only; never used for delivered data)")
    parser.add_argument("--no-obs", action="store_true",
                        help="Verdict-only replay without camera observations (implies "
                             "--verdict-only); the verdict reads simulation state")
    parser.add_argument("--verdict-only", action="store_true",
                        help="Replay for the real verdict only (skip the final mp4 encode)")
    parser.add_argument("--refresh-surface", action="store_true",
                        help="One action-free 4 ms substep after the anchor replay to rebuild the "
                             "fluid Isosurface mesh the renderer caches")
    parser.add_argument("cells", nargs="*")
    args = parser.parse_args()
    selected = list(args.cells)
    if args.queue:
        selected += [line.strip() for line in args.queue.read_text().splitlines()
                     if line.strip() and not line.lstrip().startswith("#")]
    if not selected:
        parser.error("Provide at least one cell or --queue")
    root = args.arm4.resolve()
    out = args.out.resolve()
    if out.is_relative_to(root) or root.is_relative_to(out):
        parser.error("--out must be separate from the delivered ARM4 directory")
    out.mkdir(parents=True, exist_ok=True)
    with (root / "MANIFEST.tsv").open(newline="") as manifest:
        rows = {row["rel_dir"]: row for row in csv.DictReader(manifest, delimiter="\t")}
    missing = set(selected) - rows.keys()
    if missing:
        parser.error(f"Unknown ARM4 cells: {', '.join(sorted(missing))}")
    failures = []
    for rel in dict.fromkeys(selected):
        try:
            entry, traj = build_entry(root, rows[rel], args.suffix_override)
            render_one(here / "worker.sh", args.gpu, out, entry, traj,
                       estimate_fluid_velocity=args.estimate_fluid_velocity,
                       refresh_surface=args.refresh_surface,
                       verdict_only=args.verdict_only, no_obs=args.no_obs)
        except (ValueError, OSError, RuntimeError) as exc:
            failures.append(rel)
            print(exc, flush=True)
    if failures:
        raise SystemExit(f"{len(failures)} cells require review: {', '.join(failures)}")


if __name__ == "__main__":
    main()
