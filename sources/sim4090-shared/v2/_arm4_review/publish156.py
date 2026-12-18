#!/usr/bin/env python
"""Publish verified re-rendered arm4 cells into the delivery tree. Idempotent.

Per cell (only when the verify gate passed):
  1. the three delivered mp4s move to  <cell>/_old/          (move only, never delete)
  2. the re-rendered mp4s are copied in under the SAME file names
  3. meta.json gains a `rerender` block (label `regenerated_replay`)
  4. best_of_3.json / *_suffix.npz / *_episode.json / *_drift.json are NOT touched
Then:
  5. RERENDER.tsv rows updated (gate, ghost before/after, note=regenerated_replay)
  6. REAL_VERDICT.tsv rows updated (old_gate, fresh real_reward/real_verdict, note)
  7. CHECKSUMS.sha256 regenerated (sha256 over every meta.json, as before)
"""
import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

CAMS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
RECIPE = "fxaa_full_clip + estimated_fluid_velocity + surface_refresh"
LABEL = "regenerated_replay"
CHECKSUMS_NAME = "CHECKSUMS.sha256"


def md5(p, blocks=1 << 20):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(blocks), b""):
            h.update(b)
    return h.hexdigest()


def sha256(p, blocks=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(blocks), b""):
            h.update(b)
    return h.hexdigest()


def write_atomic(path, text):
    p = Path(path)
    tmp = p.with_name(p.name + ".tmp_pub")
    tmp.write_text(text)
    os.replace(tmp, p)


def rerender_block(rec):
    return {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "recipe": RECIPE,
        "label": LABEL,
        "clip_frames": int(rec["suffix_steps"]),
        "clip_start_frame": int(rec["ref_idx_aligned"]),
        "real_reward": rec.get("real_reward"),
        "real_verdict": rec.get("real_verdict"),
        "ghost_metric_f0_before": rec.get("delivered_at_switch"),
        "ghost_metric_f0_before_literal_f0": rec.get("delivered_f0"),
        "delivered_clip_switch_frame": rec.get("delivered_switch_frame"),
        "ghost_metric_f0_after": rec.get("new_f0"),
        "ghost_metric": {
            "detector": "channel-mean, bbox x240-420 y264-300, frac(grey>150)",
            "reference": "rollout_cam_head_fail.mp4 at aligned switch frame + i",
            "ref_f0": rec.get("ref_f0"),
            "delta_vs_ref": rec.get("delta_vs_ref"),
            "frames_to_clean": rec.get("frames_to_clean"),
            "ghosted_frames_f0_40": rec.get("ghosted_frames_f0_40"),
            "f0_40_new": rec.get("new_fracs"),
            "f0_40_ref": rec.get("ref_fracs"),
        },
        "frame_map": {
            "switch_step": rec.get("switch_step"),
            "clip_f0_equals_rollout_frame": rec.get("ref_idx_aligned"),
        },
        "gate": rec.get("gate"),
        "gate_pass": rec.get("gate") in ("pass", "pass_relaxed"),
        "velocity_mode": (rec.get("velocity") or {}).get("objects", {}),
        "surface_refresh": rec.get("refresh_surface"),
        "cams": {c: (rec.get("cams") or {}).get(c) for c in CAMS},
        "wall_s": rec.get("wall_s"),
        "old_dir": "_old",
    }


def publish_cell(rec, root, apply_):
    cell = root / rec["cell"]
    attempt = int(rec["attempt"])
    newd = Path(rec["out_root"]) / rec["cell"]
    out = {"cell": rec["cell"], "actions": [], "status": ""}

    meta_p = cell / "meta.json"
    if not meta_p.is_file():
        out["status"] = "skip:no_meta"
        return out
    meta = json.loads(meta_p.read_text())
    prev = meta.get("rerender") or {}
    if prev.get("label") == LABEL and int(prev.get("clip_frames") or 0) == int(rec["suffix_steps"]):
        out["status"] = "done"
        out["actions"].append("already published")
        return out

    plan = []
    for cam in CAMS:
        name = f"attempt{attempt}_{cam}_success.mp4"
        src = newd / name
        dst = cell / name
        if not src.is_file():
            out["status"] = f"fail:missing_new_{cam}"
            return out
        plan.append((cam, name, src, dst))

    if not apply_:
        out["status"] = "would_publish"
        out["actions"] = [f"move {p[1]} -> _old/ ; copy new" for p in plan]
        return out

    old_dir = cell / "_old"
    for cam, name, src, dst in plan:
        src_md5 = md5(src)
        if dst.is_file() and md5(dst) == src_md5:
            out["actions"].append(f"{name} already identical")
            continue
        if dst.is_file():
            old_dir.mkdir(exist_ok=True)
            keep = old_dir / name
            if keep.is_file() and md5(keep) != md5(dst):
                keep = old_dir / (name + ".prev")   # never overwrite a parked original
            shutil.move(str(dst), str(keep))
            out["actions"].append(f"moved {name} -> _old/")
        shutil.copy2(src, dst)
        if md5(dst) != src_md5:
            out["status"] = f"fail:copy_md5_{cam}"
            return out
        out["actions"].append(f"copied new {name}")

    meta["rerender"] = rerender_block(rec)
    write_atomic(meta_p, json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    out["actions"].append("meta.json rerender block written")
    out["status"] = "published"
    return out


def update_rerender_tsv(root, recs, apply_):
    p = root / "RERENDER.tsv"
    lines = p.read_text().splitlines()
    header = lines[0].split("\t")
    idx = {k: i for i, k in enumerate(header)}
    by = {r["cell"]: r for r in recs}
    changed = 0
    new_lines = [lines[0]]
    for line in lines[1:]:
        if not line.strip():
            continue
        f = line.split("\t")
        f += [""] * (len(header) - len(f))
        r = by.get(f[idx["cell"]])
        if r:
            f[idx["ghost_before"]] = "" if r.get("delivered_at_switch") is None else str(r["delivered_at_switch"])
            f[idx["ghost_after"]] = "" if r.get("new_f0") is None else str(r["new_f0"])
            f[idx["clip_frames"]] = str(r["suffix_steps"])
            f[idx["gate"]] = r["gate"]
            f[idx["delta_vs_ref"]] = "" if r.get("delta_vs_ref") is None else str(r["delta_vs_ref"])
            if "reason" in idx:
                f[idx["reason"]] = "ok"
            f[idx["note"]] = LABEL
            changed += 1
        new_lines.append("\t".join(f))
    if apply_:
        write_atomic(p, "\n".join(new_lines) + "\n")
    return changed, len(new_lines) - 1


def update_real_verdict_tsv(root, recs, apply_):
    """old_gate -> measured gate, refresh real_reward/real_verdict, append a `note` column."""
    p = root / "REAL_VERDICT.tsv"
    lines = p.read_text().splitlines()
    header = lines[0].split("\t")
    add_note = "note" not in header
    if add_note:
        header = header + ["note"]
    idx = {k: i for i, k in enumerate(header)}
    by = {r["cell"]: r for r in recs}
    changed = 0
    new_lines = ["\t".join(header)]
    for line in lines[1:]:
        if not line.strip():
            continue
        f = line.split("\t")
        f += [""] * (len(header) - len(f))
        r = by.get(f[idx["cell"]])
        if r:
            f[idx["old_gate"]] = r["gate"]
            f[idx["real_reward"]] = "" if r.get("real_reward") is None else str(r["real_reward"])
            f[idx["real_verdict"]] = r.get("real_verdict") or ""
            if r.get("real_reason"):
                f[idx["real_reason"]] = r["real_reason"]
            if r.get("velocity"):
                objs = r["velocity"].get("objects") or {}
                modes = {v.get("velocity") for v in objs.values() if isinstance(v, dict)}
                modes.discard(None)
                if modes:
                    f[idx["velocity_mode"]] = ",".join(sorted(modes))
                    vm = f[idx["velocity_mode"]]
                    if "fluid" in vm and "no_fluid" not in vm:
                        pass
            f[idx["note"]] = LABEL
            changed += 1
        new_lines.append("\t".join(f))
    if apply_:
        write_atomic(p, "\n".join(new_lines) + "\n")
    return changed, len(new_lines) - 1


def regen_checksums(root, apply_):
    rows = []
    for dirpath, _dirs, files in os.walk(root):
        if "meta.json" in files:
            p = os.path.join(dirpath, "meta.json")
            rows.append((sha256(p), os.path.relpath(p, root)))
    rows.sort(key=lambda r: r[1])
    text = "".join(f"{h}  {rel}\n" for h, rel in rows)
    if apply_:
        write_atomic(root / CHECKSUMS_NAME, text)
    return len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", required=True)
    ap.add_argument("--root", default="/mnt/public/hhx/Sim/delivery_20261118/data/arm4")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--report", default=None)
    args = ap.parse_args()

    root = Path(args.root)
    recs = json.loads(Path(args.verify).read_text())
    ok = [r for r in recs if r.get("gate") in ("pass", "pass_relaxed")]
    withheld = [r for r in recs if r not in ok]
    print(f"verified {len(recs)} · publishable {len(ok)} · withheld {len(withheld)}")

    results = [publish_cell(r, root, args.apply) for r in ok]
    counts = {}
    for r in results:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    print("cell status:", counts)

    rc, rn = update_rerender_tsv(root, ok, args.apply)
    vc, vn = update_real_verdict_tsv(root, ok, args.apply)
    nc = regen_checksums(root, args.apply)
    print(f"RERENDER.tsv rows updated {rc}/{rn} · REAL_VERDICT.tsv rows updated {vc}/{vn} "
          f"· CHECKSUMS over {nc} meta.json ({'APPLIED' if args.apply else 'dry-run'})")

    if args.report:
        Path(args.report).write_text(json.dumps(
            {"publishable": [r["cell"] for r in ok],
             "withheld": [{"cell": r["cell"], "gate": r.get("gate"),
                           "problems": r.get("problems"),
                           "delta_vs_ref": r.get("delta_vs_ref")} for r in withheld],
             "cells": results}, indent=1) + "\n")


if __name__ == "__main__":
    main()
