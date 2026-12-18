#!/usr/bin/env python3
"""Full-decode integrity validator for rollout mp4 files.

Why: `ffprobe -count_frames` / `ffmpeg -f null -` both exit 0 on these corrupt
files (they quietly salvage frames), so exit codes are useless.  The only
reliable check is: decode every frame and compare the decoded frame count with
the frame count declared in the mp4 `moov` atom.  A truncated/corrupted mdat
with a valid moov shows up as decoded_frames < declared_frames, or as a
PyAV `InvalidDataError` raised mid-stream.

Usage:
    python3 validate_videos.py --root DIR --out bad.json [--jobs N]
    python3 validate_videos.py --jobs jobs_s0.jsonl jobs_s1.jsonl --out bad.json
    python3 validate_videos.py --root DIR --out report.json --only-bad --quiet

Output JSON:
    {
      "generated_at": "...", "elapsed_s": 12.3, "n_files": 1539, "n_bad": 3,
      "n_missing": 0, "roots": [...],
      "files": [{"path":..., "ok":true, "declared_frames":288,
                 "decoded_frames":288, "error":null, "size":123, "mtime":...}],
      "bad":   [ ... only the not-ok entries, same shape ... ]
    }

Exit codes: 0 = all ok, 2 = at least one bad/missing file, 1 = usage error.
Read-only. Safe to run while rollouts are writing (skips files modified in the
last --min-age seconds, which protects against reading a file mid-rename).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

try:
    import av
except ImportError:  # pragma: no cover
    sys.stderr.write("FATAL: PyAV not available. Use /root/flora_work/flora-venv/bin/python\n")
    raise SystemExit(1)

av.logging.set_level(av.logging.PANIC)

STATUS_OK = "ok"


def _one(path):
    rec = {
        "path": path,
        "ok": False,
        "status": "error",
        "declared_frames": None,
        "decoded_frames": 0,
        "error": None,
        "size": None,
        "mtime": None,
    }
    try:
        st = os.stat(path)
        rec["size"] = st.st_size
        rec["mtime"] = round(st.st_mtime, 3)
    except FileNotFoundError:
        rec["status"] = "missing"
        rec["error"] = "file not found"
        return rec
    except Exception as exc:  # noqa: BLE001
        rec["status"] = "stat_error"
        rec["error"] = f"{type(exc).__name__}: {exc}"
        return rec
    if rec["size"] == 0:
        rec["status"] = "empty"
        rec["error"] = "zero-byte file"
        return rec

    container = None
    try:
        container = av.open(path)
        streams = container.streams.video
        if not streams:
            rec["status"] = "no_video_stream"
            rec["error"] = "no video stream in container"
            return rec
        stream = streams[0]
        declared = stream.frames or None           # moov sample count
        rec["declared_frames"] = declared
        n = 0
        try:
            for _ in container.decode(video=0):
                n += 1
        except Exception as exc:                    # noqa: BLE001
            rec["decoded_frames"] = n
            rec["status"] = "decode_error"
            rec["error"] = f"{type(exc).__name__}: {exc}"
            return rec
        rec["decoded_frames"] = n
        if n == 0:
            rec["status"] = "zero_frames"
            rec["error"] = "decoded 0 frames"
            return rec
        if declared and n != declared:
            # Recoverable corruption: decoder salvaged frames but the file is bad.
            rec["status"] = "frame_mismatch"
            rec["error"] = f"decoded {n} != declared {declared}"
            return rec
        rec["status"] = STATUS_OK
        rec["ok"] = True
        return rec
    except Exception as exc:                        # noqa: BLE001
        rec["status"] = "open_error"
        rec["error"] = f"{type(exc).__name__}: {exc}"
        return rec
    finally:
        if container is not None:
            try:
                container.close()
            except Exception:                       # noqa: BLE001
                pass


def _iter_root(root):
    root = os.path.abspath(root)
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            if name.endswith(".mp4"):
                yield os.path.join(dirpath, name)


def _iter_jobs(jobs_files):
    for jf in jobs_files:
        with open(jf, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    job = json.loads(line)
                except json.JSONDecodeError:
                    continue
                for video in job.get("videos") or []:
                    if isinstance(video, str) and video:
                        yield video


def main(argv=None):
    ap = argparse.ArgumentParser(description="Full-decode video integrity validator")
    ap.add_argument("--root", action="append", default=[], metavar="DIR",
                    help="directory to scan recursively for *.mp4 (repeatable)")
    ap.add_argument("--jobs", nargs="+", default=[], metavar="JSONL",
                    help="FLORA jobs jsonl file(s); validate the videos they reference")
    ap.add_argument("--out", required=True, metavar="JSON", help="report path")
    ap.add_argument("--jobs-num", "--workers", dest="workers", type=int, default=0,
                    help="parallel decoder processes (default: min(32, cpu))")
    ap.add_argument("--only-bad", action="store_true",
                    help="store only the failing entries in the report")
    ap.add_argument("--min-age", type=float, default=0.0, metavar="SEC",
                    help="skip files whose mtime is newer than SEC seconds "
                         "(default 0 = validate everything; use e.g. 300 on a live tree)")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    if not args.root and not args.jobs:
        ap.error("give at least one --root or --jobs")

    files = []
    for root in args.root:
        if not os.path.isdir(root):
            sys.stderr.write(f"FATAL: --root not a directory: {root}\n")
            return 1
        files.extend(_iter_root(root))
    files.extend(_iter_jobs(args.jobs))
    files = sorted(dict.fromkeys(files))          # dedupe, stable order
    if not files:
        sys.stderr.write("FATAL: no videos found\n")
        return 1

    skipped_fresh = 0
    if args.min_age > 0:
        cutoff = time.time() - args.min_age
        kept = []
        for path in files:
            try:
                if os.stat(path).st_mtime > cutoff:
                    skipped_fresh += 1
                    continue
            except OSError:
                pass
            kept.append(path)
        files = kept

    workers = args.workers or min(32, os.cpu_count() or 1)
    started = time.time()
    if not args.quiet:
        print(f"[validate] {len(files)} files  workers={workers}", flush=True)

    records = []
    n_done = 0
    with Pool(workers) as pool:
        for rec in pool.imap_unordered(_one, files, chunksize=4):
            records.append(rec)
            n_done += 1
            if not rec["ok"] and not args.quiet:
                print(f"[validate] BAD[{rec['status']}] {rec['path']} "
                      f"decoded={rec['decoded_frames']} declared={rec['declared_frames']} "
                      f"err={rec['error']}", flush=True)
            if n_done % 500 == 0 and not args.quiet:
                print(f"[validate] {n_done}/{len(files)} ({time.time()-started:.0f}s)", flush=True)

    records.sort(key=lambda r: r["path"])
    bad = [r for r in records if not r["ok"]]
    elapsed = round(time.time() - started, 2)
    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "elapsed_s": elapsed,
        "n_files": len(records),
        "n_bad": len(bad),
        "n_missing": sum(1 for r in bad if r["status"] == "missing"),
        "skipped_fresh": skipped_fresh,
        "roots": [os.path.abspath(r) for r in args.root],
        "jobs": args.jobs,
        "bad_ids": [],  # filled by callers that care about job ids
        "bad": bad,
    }
    if not args.only_bad:
        report["files"] = records

    out = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    tmp = out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False)
        fh.write("\n")
    os.replace(tmp, out)

    if not args.quiet:
        print(f"[validate] DONE files={len(records)} bad={len(bad)} "
              f"missing={report['n_missing']} elapsed={elapsed}s -> {out}", flush=True)
        for r in bad:
            print(f"[validate]  BAD {r['path']}", flush=True)
    return 0 if not bad else 2


if __name__ == "__main__":
    sys.exit(main())
