#!/usr/bin/env python
"""Narrow down the "+20 grey after the 2nd reset" bug.

Three discriminating measurements in one process:
  A. reset(layout) -> shot.            brightness baseline
  B. render 200 frames (NO physics, NO reset) -> shot.
       if brightness drifts      -> temporal renderer adaptation (auto-exposure/IBL bake)
       if brightness is stable   -> the reset itself is the trigger
  C. reset(layout) again -> shot.
  D. same, but with auto-exposure forced off on the render product / camera prim
     (`omni:rtx:post:aa:autoExposureMode`), to see if that removes the jump.

Also dumps exposure / tonemap attributes of the camera prim after A and C.
"""

import argparse
import os
import sys

TIMING_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, TIMING_DIR)
sys.path.insert(0, os.path.join(TIMING_DIR, "_objstate_wip"))

from isaaclab.app import AppLauncher  # noqa: E402

import boot  # noqa: E402

parser = argparse.ArgumentParser()
boot.add_args(parser)
AppLauncher.add_app_launcher_args(parser)
parser.add_argument("--n-idle-renders", type=int, default=200)
parser.add_argument("--force-exposure", default=None,
                    help="value for omni:rtx:post:aa:autoExposureMode (e.g. 'disabled')")
args = parser.parse_args()

import numpy as np  # noqa: E402
import cv2  # noqa: E402
import carb.settings  # noqa: E402

app = boot.launch(args)
boot.set_app(app)

env, keys = boot.build_env(args)
out_dir = os.path.join(args.out, f"reset2_{args.task}_s{args.selector}_l{args.layout}")
os.makedirs(out_dir, exist_ok=True)

from isaacsim.core.utils.stage import get_current_stage  # noqa: E402

_EXPOSURE_KEYS = ("omni:rtx:post:aa:autoExposureMode", "omni:rtx:post:aa:exposure",
                  "omni:rtx:post:aa:exposureMultiplier", "omni:rtx:post:tonemap:operator",
                  "omni:rtx:post:tonemap:exposureKey", "omni:rtx:post:tonemap:whiteScale",
                  "omni:rtx:post:tonemap:maxWhiteLuminance")


def count_render_prims(tag):
    stage = get_current_stage()
    n_hydra = 0
    for pr in stage.Traverse():
        path = str(pr.GetPath())
        if path.startswith("/Render/OmniverseKit/HydraTextures"):
            n_hydra += 1
            print(f"[r2] {tag} hydra: {path} exp="
                  f"{pr.GetAttribute('omni:rtx:post:aa:autoExposureMode').Get() if pr.GetAttribute('omni:rtx:post:aa:autoExposureMode') else None}",
                  flush=True)
    print(f"[r2] {tag} hydra prims={n_hydra}", flush=True)


def cam_attrs(tag):
    stage = get_current_stage()
    for prim in stage.Traverse():
        nm = prim.GetName().lower()
        if "camera_prim_view" not in nm and "camera" not in nm:
            continue
        d = {}
        for a in prim.GetAttributes():
            n = a.GetName()
            if "exposure" in n.lower() or "tonemap" in n.lower():
                d[n] = str(a.Get())
        if d:
            print(f"[r2] {tag} {prim.GetPath()} {d}", flush=True)
            return prim
    print(f"[r2] {tag}: no camera prim with exposure attrs", flush=True)
    return None


def prim_stats(tag):
    from isaacsim.core.utils.stage import get_current_stage
    stage = get_current_stage()
    counts = {}
    total = 0
    for pr in stage.Traverse():
        path = str(pr.GetPath())
        total += 1
        parts = path.split("/")
        if len(parts) > 3 and parts[1] == "World" and parts[2] == "envs":
            key = parts[3] + ("/" + parts[4] if len(parts) > 4 else "")
            counts[key] = counts.get(key, 0) + 1
    print(f"[r2] {tag} total_prims={total} env={dict(sorted(counts.items()))}", flush=True)


def shot(tag):
    env.obs_manager.render_for_capture()
    obs = env.obs_manager.get_obs(env_idx_list=[0])[0]
    img = np.asarray(obs["vision"]["cam_head"]["color"])
    g = cv2.cvtColor(img[:, :, :3], cv2.COLOR_RGB2BGR)
    cv2.imwrite(os.path.join(out_dir, f"{tag}.png"), g)
    print(f"[r2] {tag:32s} mean_grey={g.mean():7.2f}", flush=True)
    return g.mean()


def idle_renders(n, tag=""):
    for _ in range(n):
        env.obs_manager.render_for_capture()
    return shot(tag or f"after_{n}_idle_renders")


print("=== A: first reset ===", flush=True)
env.reset(seed=[args.layout])
m1 = shot("A_reset1")
prim_stats("A_reset1")
prim = cam_attrs("A_after_reset1")
count_render_prims("A_after_reset1")

print("=== B: idle renders (no physics / no reset) ===", flush=True)
mB = idle_renders(args.n_idle_renders)
print(f"[r2] delta idle - reset1 = {mB - m1:+.2f} grey", flush=True)

print("=== C: second reset ===", flush=True)
env.reset(seed=[args.layout])
m2 = shot("C_reset2")
prim_stats("C_reset2")
cam_attrs("C_after_reset2")
count_render_prims("C_after_reset2")
print(f"[r2] delta reset2 - reset1 = {m2 - m1:+.2f} grey", flush=True)
mC2 = idle_renders(20, "C2_after_20_idle_renders")
print(f"[r2] delta (reset2+20 idle) - reset1 = {mC2 - m1:+.2f} grey", flush=True)
env.reset(seed=[args.layout])
m3 = shot("E_reset3")
prim_stats("E_reset3")
print(f"[r2] delta reset3 - reset1 = {m3 - m1:+.2f} grey", flush=True)

if args.force_exposure:
    print(f"=== D: force omni:rtx:post:aa:autoExposureMode='{args.force_exposure}' ===", flush=True)
    for prim_i in get_current_stage().Traverse():
        if "camera" not in prim_i.GetName().lower():
            continue
        a = prim_i.GetAttribute("omni:rtx:post:aa:autoExposureMode")
        if a:
            try:
                a.Set(args.force_exposure)
                print(f"[r2] set autoExposureMode on {prim_i.GetPath()}", flush=True)
            except Exception as exc:  # noqa: BLE001
                print(f"[r2] set failed: {exc}", flush=True)
    mD = idle_renders(20, "D_after_force_exposure")
    print(f"[r2] delta force-exposure - reset1 = {mD - m1:+.2f} grey", flush=True)
    env.reset(seed=[args.layout])
    mD2 = shot("D_reset3_after_force")
    print(f"[r2] delta reset3(force) - reset1 = {mD2 - m1:+.2f} grey", flush=True)

print(f"\nOUT_DIR {out_dir}", flush=True)
try:
    env.close()
except Exception:  # noqa: BLE001
    pass
app.close()
