#!/usr/bin/env python
"""Test the render-product leak hypothesis for the "+20 grey per reset" bug:
does calling the capture/camera `reset()` (which runs on every env.reset) itself
add HydraTexture/render products and change the brightness?"""
import argparse, os, sys
TIMING_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, TIMING_DIR); sys.path.insert(0, os.path.join(TIMING_DIR, "_objstate_wip"))
from isaaclab.app import AppLauncher  # noqa: E402
import boot  # noqa: E402
parser = argparse.ArgumentParser(); boot.add_args(parser); AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
import numpy as np, cv2  # noqa: E402
app = boot.launch(args); boot.set_app(app)
env, keys = boot.build_env(args)
out_dir = os.path.join(args.out, f"capreset_{args.task}"); os.makedirs(out_dir, exist_ok=True)
from isaacsim.core.utils.stage import get_current_stage  # noqa: E402

def hydra():
    return sum(1 for p in get_current_stage().Traverse()
               if str(p.GetPath()).startswith("/Render/OmniverseKit/HydraTextures/camera_prim_view_tiled_sensor")
               and str(p.GetPath()).count("/") == 3)

def shot(tag):
    env.obs_manager.render_for_capture()
    obs = env.obs_manager.get_obs(env_idx_list=[0])[0]
    img = np.asarray(obs["vision"]["cam_head"]["color"])
    g = cv2.cvtColor(img[:, :, :3], cv2.COLOR_RGB2BGR)
    cv2.imwrite(os.path.join(out_dir, f"{tag}.png"), g)
    print(f"[cr] {tag:28s} grey={g.mean():7.2f} hydra_products={hydra()}", flush=True)
    return g.mean()

env.reset(seed=[args.layout]); m0 = shot("00_after_reset")
cm = env.obs_manager.capture_manager
for i in (1, 2, 3):
    try:
        cm.reset()
    except Exception as exc:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        print(f"[cr] capture_manager.reset failed: {type(exc).__name__}: {exc}", flush=True); break
    m = shot(f"{i:02d}_after_capture_reset")
    print(f"[cr]   delta vs reset1 = {m - m0:+.2f}", flush=True)
try:
    import carb.settings
    print(f"[cr] RTSubframes={carb.settings.get_settings().get('/omni/replicator/RTSubframes')}", flush=True)
except Exception:  # noqa: BLE001
    pass
print(f"OUT_DIR {out_dir}", flush=True)
try: env.close()
except Exception: pass
app.close()
