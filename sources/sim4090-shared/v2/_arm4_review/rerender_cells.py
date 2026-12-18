"""Re-render delivered ARM4 cells on one GPU using a fresh simulation for each cell."""

import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import subprocess
import tempfile


def build_entry(root, row):
    cell = root / row["rel_dir"]
    attempt = int(row["success_attempt"])
    episode = json.loads((cell / f"attempt{attempt}_episode.json").read_text())
    if not episode["success"] or int(episode["switch_step"]) != int(row["switch_step"]):
        raise ValueError(f"Episode and manifest disagree for {cell}")
    objstate = Path(episode["restore_objstate"])
    traj = objstate.with_name("traj.npz")
    suffix = cell / f"attempt{attempt}_suffix.npz"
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


def render_one(worker, gpu, out, entry, traj, *, estimate_fluid_velocity=False):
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
            print(f"Existing result {result}", flush=True)
            return
        print(f"Rendering {entry['rel']} to {out}", flush=True)
        with log.open("w") as fd:
            proc = subprocess.run(
                ["timeout", "-k", "10", "480", "bash", str(worker), str(gpu), str(queue),
                 str(manifest), str(out), entry["task"], str(entry["L"]),
                 "--selector", str(entry["selector"]),
                 *(["--estimate-fluid-velocity"] if estimate_fluid_velocity else [])],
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
            entry, traj = build_entry(root, rows[rel])
            render_one(here / "worker.sh", args.gpu, out, entry, traj,
                       estimate_fluid_velocity=args.estimate_fluid_velocity)
        except (ValueError, OSError, RuntimeError) as exc:
            failures.append(rel)
            print(exc, flush=True)
    if failures:
        raise SystemExit(f"{len(failures)} cells require review: {', '.join(failures)}")


if __name__ == "__main__":
    main()
