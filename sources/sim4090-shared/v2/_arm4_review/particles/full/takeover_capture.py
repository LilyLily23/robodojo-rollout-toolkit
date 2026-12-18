"""Prepare the camera recorder for an offline ARM4 suffix."""

AA_SETTING = "/rtx/post/aa/op"
FXAA = 2
CAPTURE_PASSES = 24


def prepare_takeover_capture(env):
    """Warm the cameras at the restored state with the encoder idle."""
    import carb.settings

    settings = carb.settings.get_settings()
    mode = settings.get("/rtx/rendermode")
    aa = settings.get(AA_SETTING)
    if mode != "RaytracedLighting" or aa != FXAA:
        raise RuntimeError(f"Expected RTX real-time with FXAA, got {mode!r} and AA mode {aa!r}")
    writers = env.video_writers.get(0, {})
    discarded = {camera: writer.n_frames for camera, writer in writers.items()}
    env._abort_video_writers(env_idx_list=[0])
    for _ in range(CAPTURE_PASSES):
        env.obs_manager.render_for_capture()
        env.obs_manager.get_obs(env_idx_list=[0])
    return {"render_mode": mode, "antialiasing": "FXAA",
            "capture_warmup_passes": CAPTURE_PASSES, "discarded_frames": discarded}
