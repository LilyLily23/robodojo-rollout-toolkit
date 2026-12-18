#!/usr/bin/env python3
"""Attach DAgger metadata (VLA1 arm-2/arm-3) to WallX takeover cells.
Writes per-cell dagger_meta.json and out_root/manifest.jsonl (one line per attempt sample).
Usage: dagger_export.py <out_root> <cells_file> [<cells_file> ...]
"""
import glob, hashlib, json, os, sys

OUT = sys.argv[1]
CELL_FILES = sys.argv[2:]
QUALITY = {"fold_clothes": "strong", "pour_liquid_into_cup": "weak"}
YRFS_MEDIA_ROOT = "/mnt/public/hhx/Sim/rd_media_dagger"
MEDIA = YRFS_MEDIA_ROOT + ("/wallx_n2" if "wallx_n2" in OUT else "/wallx")

def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def parse_source(traj):
    parts = (traj or "").split("/")
    return parts[parts.index("farm_sync") + 1] if "farm_sync" in parts else "unknown"

# (task, sel, lay, t) -> traj path; task inferred from the cells filename.
def task_of_file(cf):
    b = os.path.basename(cf).lower()
    if "fold" in b: return "fold_clothes"
    if "pour" in b: return "pour_liquid_into_cup"
    if "make_kong" in b or "mk" in b: return "make_kong"
    return ""
traj_by_seed = {}
for cf in CELL_FILES:
    if not os.path.exists(cf):
        continue
    _task = task_of_file(cf)
    for line in open(cf):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        p = line.split("\t") if "\t" in line else line.split()
        if len(p) < 3:
            continue
        traj = p[3] if len(p) > 3 and p[3] not in ("-", "") else None
        traj_by_seed[(_task, int(p[0]), int(p[1]), float(p[2]))] = traj

_cache = {}
def traj_info(task, sel, lay, t):
    traj = traj_by_seed.get((task, sel, lay, t)) or traj_by_seed.get(("", sel, lay, t))
    if traj is None:
        cands = sorted(glob.glob("/mnt/public/hhx/Sim/v2/farm_sync/*/%s/selector%d/layout%d/traj.npz" % (task, sel, lay)))
        traj = cands[0] if cands else None
    if traj is None or not os.path.exists(traj):
        return None, None, None
    key = (task, sel, lay)
    if key not in _cache:
        _cache[key] = md5(traj)
    return traj, _cache[key], parse_source(traj)

def cell_meta(cell_dir, task, sel, lay, t):
    b3p = os.path.join(cell_dir, "best_of_3.json")
    b3 = {}
    if os.path.exists(b3p):
        try: b3 = json.load(open(b3p))
        except Exception: pass
    traj, tmd5, src = traj_info(task, sel, lay, t)
    L = b3.get("L")
    switch = b3.get("switch_step")
    if switch is None:
        switch = int(round(float(t) * L)) if L else None
    paired = None
    if traj:
        _epj = os.path.join(os.path.dirname(traj), "episode.json")
        try:
            paired = (json.load(open(_epj)).get("success") is False)
        except Exception:
            paired = None
    meta = {
        "task": task, "selector": sel, "layout": lay,
        "traj": traj, "traj_md5": tmd5, "source": src, "paired": paired,
        "t": t, "L": L, "switch_step": switch,
        "T_over_L": (round(switch / L, 6) if (L and switch is not None) else None),
        "expert_model": "wallx",
        "expert_quality": QUALITY.get(task, "unknown"),
        "attempts": [],
    }
    for ap in sorted(glob.glob(os.path.join(cell_dir, "attempt*_episode.json"))):
        try: e = json.load(open(ap))
        except Exception: continue
        n = e.get("attempt")
        suffix = os.path.join(cell_dir, "attempt%d_suffix.npz" % n)
        rec = {
            "attempt": n, "attempt_index": n,
            "sample_npz": (suffix if os.path.exists(suffix) else None),
            "expert_port": e.get("expert_port"), "expert": e.get("expert"),
            "success": e.get("success"), "status": e.get("status"),
            "steps": e.get("steps"), "suffix_steps": e.get("suffix_steps"),
            "wall_s": e.get("wall_s"), "infer_ms_mean": e.get("infer_ms_mean"),
            "infer_count": e.get("infer_count"),
            "media_dir_rel": os.path.join(os.path.basename(MEDIA), task, "selector%d" % sel,
                                          "layout%d" % lay, "t%g" % t),
        }
        meta["attempts"].append(rec)
    meta["video_fps"] = 25
    meta["frames_equal_steps"] = True
    meta["video_covers"] = "suffix_only"
    meta["media_root_yrfs"] = YRFS_MEDIA_ROOT
    meta["success"] = b3.get("success", (meta["attempts"][-1]["success"] if meta["attempts"] else None))
    meta["n_attempts"] = len(meta["attempts"])
    meta["n_success_attempts"] = sum(1 for r in meta["attempts"] if r.get("success"))
    return meta

def main():
    lines = []
    for task in sorted(os.listdir(OUT)):
        tdir = os.path.join(OUT, task)
        if not os.path.isdir(tdir) or task not in QUALITY:
            continue
        for cell_dir in sorted(glob.glob(os.path.join(tdir, "selector*", "layout*", "t*"))):
            try:
                # out/<task>/selector<sel>/layout<lay>/t<t>
                td = os.path.basename(cell_dir)                      # t0.5
                layd = os.path.basename(os.path.dirname(cell_dir))   # layout12
                seld = os.path.basename(os.path.dirname(os.path.dirname(cell_dir)))  # selector0
                t = float(td[1:]); lay = int(layd.split("layout")[1]); sel = int(seld.split("selector")[1])
            except Exception:
                continue
            meta = cell_meta(cell_dir, task, sel, lay, t)
            if not meta["attempts"] and metas_empty_safe(meta):
                continue
            with open(os.path.join(cell_dir, "dagger_meta.json"), "w") as f:
                json.dump(meta, f, indent=2)
            for rec in meta["attempts"]:
                line = dict(meta); line.pop("attempts")
                line.update(rec)
                line["cell_dir"] = cell_dir
                lines.append(line)
    man = os.path.join(OUT, "manifest.jsonl")
    with open(man, "w") as f:
        for line in lines:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
    ok = sum(1 for l in lines if l.get("success"))
    summary = {"out": OUT, "media_root_yrfs": YRFS_MEDIA_ROOT,
               "video_fps": 25, "frames_equal_steps": True, "video_covers": "suffix_only",
               "cells_files": len(CELL_FILES), "samples": len(lines),
               "success_attempts": ok, "by_task": {}}
    for task in ("fold_clothes", "pour_liquid_into_cup"):
        tl = [l for l in lines if l.get("task") == task]
        summary["by_task"][task] = {
            "samples": len(tl), "success_attempts": sum(1 for l in tl if l.get("success")),
            "cells": len(set(l.get("cell_dir") for l in tl)),
            "expert_quality": QUALITY.get(task),
            "paired_samples": sum(1 for l in tl if l.get("paired")),
            "unpaired_samples": sum(1 for l in tl if l.get("paired") is False),
        }
    summary["pour_target_reduced"] = True
    summary["pour_achieved"] = summary["by_task"]["pour_liquid_into_cup"]["success_attempts"]
    with open(os.path.join(OUT, "manifest_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("[dagger_export] out=%s samples=%d success=%d summary=%s/manifest_summary.json" % (OUT, len(lines), ok, OUT))

def metas_empty_safe(meta):
    return False

if __name__ == "__main__":
    main()
