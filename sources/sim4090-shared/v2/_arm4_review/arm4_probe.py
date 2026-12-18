import json

import carb.settings
import numpy as np
from PIL import Image

AA = "/rtx/post/aa/op"


def grab(env, out_dir, label):
    env.obs_manager.render_for_capture()
    pixels = env.obs_manager.get_obs(env_idx_list=[0])[0]["vision"]
    for cam, data in pixels.items():
        Image.fromarray(np.asarray(data["color"], dtype=np.uint8)).save(
            f"{out_dir}/{label}_{cam}.png"
        )


def compare(env, out_dir):
    settings = carb.settings.get_settings()
    before = settings.get(AA)
    print("[arm4-probe] renderer", {
        k: settings.get(k) for k in (AA, "/rtx/rendermode",
                                     "/rtx/post/dlss/execMode",
                                     "/rtx-transient/resourcemanager/texturestreaming/enabled")
    }, flush=True)
    count = int(env.take_action_cnt[0])
    grab(env, out_dir, "01_temporal")
    try:
        settings.set(AA, 2)
        for i in range(10):
            if i in (0, 2, 9):
                grab(env, out_dir, f"02_fxaa_{i:02d}")
            else:
                env.obs_manager.render_for_capture()
    finally:
        settings.set(AA, before)
    for i in range(10):
        if i in (0, 2, 9):
            grab(env, out_dir, f"03_restored_{i:02d}")
        else:
            env.obs_manager.render_for_capture()
    assert int(env.take_action_cnt[0]) == count
    env._abort_video_writers()
    print("[arm4-probe] snapshots written", out_dir, flush=True)
    return {"success": True}
