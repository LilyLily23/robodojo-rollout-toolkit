"""Flush RTX temporal history after a discontinuity in the scene."""

AA_SETTING = "/rtx/post/aa/op"
LIMITED_OPS_SETTING = "/rtx-transient/post/aa/limitedOps"
FXAA = 2
TEMPORAL_AA = (1, 3, 4)  # TAA, DLSS, DLAA in Isaac Sim 5.1
FXAA_PASSES = 16
RESTORED_PASSES = 48


def reset_render_history(env):
    """Render the current scene with FXAA, then resume the original antialiasing.

    Use the same capture fence as regular observations. No physics steps, scene
    edits, or frames sent to the recorder are needed.
    """
    import carb.settings

    settings = carb.settings.get_settings()
    mode = settings.get("/rtx/rendermode")
    original = settings.get(AA_SETTING)
    if mode != "RaytracedLighting" or original not in TEMPORAL_AA:
        env.obs_manager.render_for_capture()
        return {"render_mode": mode, "antialiasing": original, "reset": False}

    limited_ops = settings.get(LIMITED_OPS_SETTING)
    try:
        if limited_ops:
            settings.set(LIMITED_OPS_SETTING, False)
        settings.set(AA_SETTING, FXAA)
        if settings.get(AA_SETTING) != FXAA:
            raise RuntimeError("Renderer did not select FXAA")
        for _ in range(FXAA_PASSES):
            env.obs_manager.render_for_capture()
            env.obs_manager.get_obs(env_idx_list=[0])
    finally:
        settings.set(AA_SETTING, original)
        if limited_ops:
            settings.set(LIMITED_OPS_SETTING, limited_ops)

    for _ in range(RESTORED_PASSES):
        env.obs_manager.render_for_capture()
        env.obs_manager.get_obs(env_idx_list=[0])
    if settings.get(AA_SETTING) != original:
        raise RuntimeError("Renderer did not restore the original antialiasing")
    return {"render_mode": mode, "antialiasing": original, "reset": True,
            "fxaa_passes": FXAA_PASSES, "restored_passes": RESTORED_PASSES}


def prepare_takeover_capture(env):
    """Discard the anchor replay's recording and prepare the expert's cameras."""
    writers = env.video_writers.get(0, {})
    discarded = {camera: writer.n_frames for camera, writer in writers.items()}
    env._abort_video_writers(env_idx_list=[0])
    report = reset_render_history(env)
    report["discarded_frames"] = discarded
    return report
