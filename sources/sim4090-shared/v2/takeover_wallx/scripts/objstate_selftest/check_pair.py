#!/usr/bin/env python
"""30-second verdict for "is this sample wrong, and is it brightness or state?".

Compares two images (or one frame of each of two videos) and classifies the
difference with the criteria agreed on 2026-11-06:

    |delta_mean| > 10 grey                  -> BRIGHTNESS_BUG  (env/exporter)
    |delta_mean| <= 10 and strong <= 1.2 %  -> PASS
    |delta_mean| <= 10 and strong <= 3.0 %  -> BORDER
    |delta_mean| <= 10 and strong > 3.0 %   -> STATE_MISMATCH  (restore/objstate)

`strong` is the fraction of pixels whose grey-level difference exceeds 30 (the
same metric the canary gate uses).

Why an extra `norm_strong`: a pure global brightness/tone shift also produces a
large *raw* `strong`, so whenever the verdict is BRIGHTNESS_BUG we additionally
report the strong fraction after normalising both frames to mean 128 / std 45.
If `norm_strong` is small (<1.2 %) the geometry is identical and only lightness
differs -- i.e. the env/exporter bug, not a restore error.

Usage
-----
    python check_pair.py --a ref.png --b frame.png
    python check_pair.py --a ref.png --b frame.png --label "cell stack_2_53"
    python check_pair.py --a ref.mp4 --aframe 300 --b suffix.mp4 --bframe 0
    python check_pair.py --a a.png --b b.png --json

Exit codes: 0 = PASS/BORDER, 2 = BRIGHTNESS_BUG, 3 = STATE_MISMATCH, 1 = error.
"""

import argparse
import json
import os
import sys

import cv2
import numpy as np

STRONG_THRESHOLD = 30.0       # grey levels, same as gate.py
BRIGHTNESS_DELTA = 10.0       # |mean difference| above this -> brightness bug
PASS_STRONG = 1.2             # % of strongly-different pixels
BORDER_STRONG = 3.0
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff")


def load_frame(path, frame=None):
    """Return a BGR uint8 image from an image file or one frame of a video."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"no such file: {path}")
    ext = os.path.splitext(path)[1].lower()
    if ext in IMAGE_EXTS:
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"failed to read image: {path}")
        return img

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"failed to open video: {path}")
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    idx = 0 if frame is None else int(frame)
    if idx < 0:
        idx = max(0, n_frames + idx)  # negative = from the end
    img = None
    if idx == 0:
        ok, img = cap.read()
    else:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, img = cap.read()
        if not ok:  # some codecs cannot seek: read sequentially
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            for _ in range(idx + 1):
                ok, img = cap.read()
                if not ok:
                    break
    cap.release()
    if not ok or img is None:
        raise RuntimeError(f"failed to read frame {idx} of {path} (n_frames={n_frames})")
    return img


def to_grey(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)


def normalise(grey):
    mean = float(grey.mean())
    std = float(grey.std()) or 1.0
    return (grey - mean) / std * 45.0 + 128.0


def strong_fraction(grey_a, grey_b):
    return 100.0 * float(np.mean(np.abs(grey_a - grey_b) > STRONG_THRESHOLD))


def hist_corr(grey_a, grey_b):
    ha = cv2.calcHist([grey_a.astype(np.uint8)], [0], None, [256], [0, 256]).ravel()
    hb = cv2.calcHist([grey_b.astype(np.uint8)], [0], None, [256], [0, 256]).ravel()
    ha, hb = ha - ha.mean(), hb - hb.mean()
    denom = float(np.linalg.norm(ha) * np.linalg.norm(hb))
    return float(np.dot(ha, hb) / denom) if denom else 1.0


def compare(img_a, img_b):
    """Return the metric dict for two BGR images (b is resized to a if needed)."""
    if img_a.shape[:2] != img_b.shape[:2]:
        interp = cv2.INTER_AREA if img_b.shape[0] > img_a.shape[0] else cv2.INTER_LINEAR
        img_b = cv2.resize(img_b, (img_a.shape[1], img_a.shape[0]), interpolation=interp)
    ga, gb = to_grey(img_a), to_grey(img_b)
    mean_a, mean_b = float(ga.mean()), float(gb.mean())
    delta = mean_b - mean_a
    strong = strong_fraction(ga, gb)
    norm_strong = strong_fraction(normalise(ga), normalise(gb))
    # robust shift: median of the per-pixel difference (insensitive to moving objects)
    med_delta = float(np.median(gb - ga))

    if abs(delta) > BRIGHTNESS_DELTA:
        verdict = "BRIGHTNESS_BUG"
    elif strong <= PASS_STRONG:
        verdict = "PASS"
    elif strong <= BORDER_STRONG:
        verdict = "BORDER"
    else:
        verdict = "STATE_MISMATCH"

    return {
        "mean_a": round(mean_a, 2),
        "mean_b": round(mean_b, 2),
        "delta": round(delta, 2),
        "median_delta": round(med_delta, 2),
        "strong": round(strong, 4),
        "norm_strong": round(norm_strong, 4),
        "hist_corr": round(hist_corr(ga, gb), 4),
        "verdict": verdict,
    }


def hint(metrics, a_path, b_path):
    """One-line explanation of what the verdict means in practice."""
    verdict = metrics["verdict"]
    if verdict == "BRIGHTNESS_BUG":
        if metrics["norm_strong"] <= PASS_STRONG:
            return ("global brightness/tone shift with identical geometry -> env render-product/room "
                    "leak or exporter re-encode, NOT a restore error (check the env patch + exporter)")
        return ("brightness differs AND geometry differs -> likely two different episodes/frames; "
                "first check the exporter picks the right video, then re-check the pairing")
    if verdict == "PASS":
        return "frames match within tolerance"
    if verdict == "BORDER":
        return ("small residual difference (moving edges / sub-pixel state drift); "
                "compare against the same cell's other runs before rejecting")
    return ("same brightness but many pixels differ -> object state / restore problem "
            "(check [objstate] restore row errors and switch step)")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Classify a frame pair as PASS / BORDER / BRIGHTNESS_BUG / STATE_MISMATCH.")
    parser.add_argument("--a", required=True, help="reference image or video")
    parser.add_argument("--b", required=True, help="candidate image or video")
    parser.add_argument("--aframe", type=int, default=None, help="frame index for --a video (default 0)")
    parser.add_argument("--bframe", type=int, default=None, help="frame index for --b video (default 0)")
    parser.add_argument("--label", default="", help="prefix for the output line (cell name etc.)")
    parser.add_argument("--json", action="store_true", help="print JSON instead of the one-line report")
    parser.add_argument("--quiet", action="store_true", help="only print the one-line verdict")
    args = parser.parse_args(argv)

    try:
        img_a = load_frame(args.a, args.aframe)
        img_b = load_frame(args.b, args.bframe)
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    metrics = compare(img_a, img_b)
    if args.json:
        metrics.update({"a": args.a, "b": args.b, "aframe": args.aframe, "bframe": args.bframe,
                        "label": args.label, "size_a": list(img_a.shape[:2]),
                        "size_b": list(img_b.shape[:2])})
        print(json.dumps(metrics, ensure_ascii=False))
    else:
        prefix = f"{args.label} " if args.label else ""
        print(f"{prefix}meanA={metrics['mean_a']:.2f} meanB={metrics['mean_b']:.2f} "
              f"delta={metrics['delta']:+.2f} median_delta={metrics['median_delta']:+.2f} "
              f"strong={metrics['strong']:.4f}% norm_strong={metrics['norm_strong']:.4f}% "
              f"hist={metrics['hist_corr']:.4f} verdict={metrics['verdict']}")
        if not args.quiet:
            print(f"  a: {args.a}" + (f" [frame {args.aframe}]" if args.aframe is not None else ""))
            print(f"  b: {args.b}" + (f" [frame {args.bframe}]" if args.bframe is not None else ""))
            print(f"  why: {hint(metrics, args.a, args.b)}")
            print(f"  criteria: |delta|>{BRIGHTNESS_DELTA:.0f} -> BRIGHTNESS_BUG | "
                  f"strong<={PASS_STRONG}% -> PASS | <= {BORDER_STRONG}% -> BORDER | else STATE_MISMATCH")

    return {"PASS": 0, "BORDER": 0, "BRIGHTNESS_BUG": 2, "STATE_MISMATCH": 3}[metrics["verdict"]]


if __name__ == "__main__":
    sys.exit(main())
