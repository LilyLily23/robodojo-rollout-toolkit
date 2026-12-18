"""Install the individually reviewed videos and repair VPP2 attempt filenames."""

import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

CAMERAS = ("head", "left_wrist", "right_wrist")
RENAME = {
    "vpp2/clean1/make_kong/selector1/layout17/t0.056667": 3,
    "vpp2/clean1/make_kong/selector2/layout50/t0.036667": 3,
    "vpp2/clean2/build_tower/selector2/layout22/t0": 2,
}


def digest(path, algorithm="sha256"):
    with path.open("rb") as fd:
        return hashlib.file_digest(fd, algorithm).hexdigest()


def cams(attempt):
    return [f"attempt{attempt}_cam_{cam}_success.mp4" for cam in CAMERAS]


def video_info(source):
    data = subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
         "-show_entries", "stream=nb_read_frames,width,height,avg_frame_rate",
         "-of", "json", str(source)],
    )
    (s,) = json.loads(data)["streams"]
    return int(s["nb_read_frames"]), int(s["width"]), int(s["height"]), s["avg_frame_rate"]


def read_rows(path):
    with path.open(newline="") as fd:
        return list(csv.DictReader(fd, delimiter="\t"))


def as_tsv(rows):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def replace(path, source=None, data=None):
    fd, name = tempfile.mkstemp(prefix=".arm4-", dir=path.parent)
    os.close(fd)
    tmp = Path(name)
    try:
        if source is None:
            tmp.write_text(data)
        else:
            shutil.copy2(source, tmp)
        tmp.chmod(path.stat().st_mode & 0o777 if path.exists() else 0o644)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("delivery", type=Path)
    parser.add_argument("backup", type=Path)
    parser.add_argument("reports", type=Path, nargs="*",
                        help="rerender.json files for clips that passed visual review")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    root = args.delivery / "data/arm4"
    rows = read_rows(root / "MANIFEST.tsv")
    ledger = read_rows(root / "RERENDER.tsv")
    by_cell = {r["cell"]: r for r in ledger}
    checked = {r["rel_dir"]: r for r in rows}
    replacements = {}
    for report in args.reports:
        result = json.loads(report.read_text())
        rel = result["cell"]
        r = checked[rel]
        n = int(result["suffix_steps"])
        attempt = int(result["attempt"])
        folder = root / rel
        episode = json.loads((folder / f"attempt{attempt}_episode.json").read_text())
        if (attempt != int(r["success_attempt"]) or result["switch_step"] != int(r["switch_step"])
                or n != episode["suffix_steps"] or not result["success"]):
            raise ValueError(f"{rel}: source episode identity mismatch")
        if result["replay"]["max_joint_error_rad"] > 0.005:
            raise ValueError(f"{rel}: recorded joint trajectory differs")
        for filename in cams(attempt):
            source = report.parent / filename
            if video_info(source) != (n, 640, 480, "25/1"):
                raise ValueError(f"{source}: unexpected video format or frame count")
        replacements[rel] = (report, result)
        print(f"{rel}: verified {n} decoded frames × 3")

    renames = {}
    for rel, attempt in RENAME.items():
        folder = root / rel
        olds = [folder / filename for filename in cams(1)]
        news = [folder / filename for filename in cams(attempt)]
        if all(p.is_file() for p in news) and not any(p.exists() for p in olds):
            continue
        if not all(p.is_file() for p in olds) or any(p.exists() for p in news):
            raise ValueError(f"{rel}: unexpected source/destination state for rename")
        episode = json.loads((folder / f"attempt{attempt}_episode.json").read_text())
        if any(video_info(p) != (episode["suffix_steps"], 640, 480, "25/1") for p in olds):
            raise ValueError(f"{rel}: camera frame count disagrees with successful attempt")
        renames[rel] = list(zip(olds, news))
        print(f"{rel}: confirmed attempt{attempt} filenames × 3")

    if not args.apply:
        return
    backups = args.backup
    backups.mkdir(parents=True, exist_ok=False)
    for manifest in (root / "MANIFEST.tsv", root / "RERENDER.tsv",
                     root / "CHECKSUMS.sha256", args.delivery / "md5sums.txt"):
        shutil.copy2(manifest, backups / manifest.name)
    unchanged = {}
    for r in rows:
        rel = r["rel_dir"]
        folder = root / rel
        meta_path = folder / "meta.json"
        meta = json.loads(meta_path.read_text())
        prior = json.loads(meta_path.read_text())
        if rel in renames:
            for old, new in renames[rel]:
                old_backup = backups / rel / old.name
                old_backup.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(old, old_backup)
                old.rename(new)
            meta["files"] = sorted(
                (set(meta["files"]) - set(cams(1))) | set(cams(meta["successful_attempt_index"]))
            )
        if rel in replacements:
            report, result = replacements[rel]
            n = result["suffix_steps"]
            attempt = result["attempt"]
            reviewed_names = cams(attempt)
            backup = backups / rel
            backup.mkdir(parents=True, exist_ok=True)
            original_lengths = {}
            for name in reviewed_names:
                old = folder / name
                old_dir = folder / "_old"
                old_dir.mkdir(exist_ok=True)
                if old.is_file():
                    shutil.copy2(old, backup / name)
                    if not (old_dir / name).is_file():
                        shutil.copy2(old, old_dir / name)
                original = old_dir / name
                if original.is_file():
                    original_lengths[name] = video_info(original)[0]
                replace(old, source=report.parent / name)
            meta["files"] = sorted(set(meta["files"]) | set(reviewed_names))
            previous = by_cell[rel].copy()
            particles = result.get("restore_report", {}).get("types", {}).get("fluid", {})
            estimated_velocity = any(
                info["velocity"] == "backward_difference"
                for info in particles.get("objects", {}).values()
            )
            recipe = "rtx_history_reset"
            if result["render"].get("antialiasing") == "FXAA":
                recipe = "fxaa"
            if estimated_velocity:
                recipe = "fxaa_with_estimated_fluid_velocity"
            reviewed = {
                "recipe": recipe,
                "clip_frames": n, "switch_step": result["switch_step"],
                "first_frame": result["first_frame"], "original_clip_frames": original_lengths,
                "replay": result["replay"], "render": result["render"],
                "camera_sha256": {name: digest(folder / name) for name in reviewed_names},
                "source_attempt": attempt, "review": "head_and_both_wrists",
                "prior_gate": previous, "gate_pass": True,
            }
            if particles.get("objects"):
                reviewed["fluid_restore"] = particles
            if meta.get("rerender"):
                reviewed["prior_rerender"] = meta["rerender"]
            meta["rerender"] = reviewed
            by_cell[rel].update({
                "ghost_before": "", "ghost_after": "", "clip_frames": str(n),
                "gate": "pass", "delta_vs_ref": "",
                "reason": "fluid_velocity_reviewed" if estimated_velocity else "rtx_history_reviewed",
                "note": f"2026-11-21 three-camera review; previous gate={previous['gate']}",
            })
            for f in (folder / "best_of_3.json", *folder.glob("attempt*_suffix.npz"),
                      *folder.glob("attempt*_episode.json"), *folder.glob("attempt*_drift.json")):
                unchanged[str(f.relative_to(root))] = digest(f)
        n_videos = sum((folder / name).is_file() for name in cams(meta["successful_attempt_index"]))
        r["n_videos"] = str(n_videos)
        meta["n_videos"] = n_videos
        if meta != prior:
            backup = backups / rel
            backup.mkdir(parents=True, exist_ok=True)
            shutil.copy2(meta_path, backup / meta_path.name)
            replace(meta_path, data=json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
    replace(root / "MANIFEST.tsv", data=as_tsv(rows))
    replace(root / "RERENDER.tsv", data=as_tsv(ledger))
    replace(root / "CHECKSUMS.sha256", data="".join(
        f"{digest(root / r['rel_dir'] / 'meta.json')}  {r['rel_dir']}/meta.json\n"
        for r in sorted(rows, key=lambda x: x["rel_dir"])
    ))
    doc_checks = args.delivery / "md5sums.txt"
    lines = doc_checks.read_text().splitlines()
    replace(doc_checks, data="".join(
        f"{digest(args.delivery / name, 'md5')}  {name}\n"
        for name in (line.split(maxsplit=1)[1] for line in lines)
    ))
    assert all(digest(root / rel) == sha for rel, sha in unchanged.items())
    (backups / "episode_checksums.json").write_text(json.dumps(unchanged, indent=2) + "\n")


if __name__ == "__main__":
    main()
