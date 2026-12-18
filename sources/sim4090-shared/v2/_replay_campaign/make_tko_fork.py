#!/usr/bin/env python
"""Fork the validated offline replay driver, adding an opt-in takeover capture.

Nothing in the shared toolchain is modified: the fork is a byte copy under
_replay_campaign/tko/ plus one insertion in `_rerender_after_restore`, placed
exactly where TAKEOVER_CAPTURE_SPEC says (restore -> estimated fluid velocity ->
4 ms surface refresh -> capture -> first expert action).

Modes:
  * default                : unchanged replay (the fork is only used for capture)
  * RD_TKO_CAPTURE_ONLY=1  : capture, write capture.json, **skip the suffix replay
                             and the mp4 encode** -- used for the post-hoc capture
                             pass over already-published cells.
"""
import shutil
from pathlib import Path

SRC = Path("/mnt/public/hhx/Sim/v2/_verdict_eval")
DST = Path("/mnt/public/hhx/Sim/v2/_replay_campaign/tko")
DST.mkdir(parents=True, exist_ok=True)
(DST / "fixed").mkdir(exist_ok=True)
for name in ("rerender_cells.py", "worker.sh", "run_lane.sh"):
    shutil.copy2(SRC / name, DST / name)
for name in ("rerender_arm4.py", "real_verdict.py", "recorded_suffix.py",
             "fluid_state.py", "takeover_capture.py"):
    shutil.copy2(SRC / "fixed" / name, DST / "fixed" / name)

drv = DST / "fixed" / "rerender_arm4.py"
text = drv.read_text()

ANCHOR = """    render = prepare_takeover_capture(env)
    refresh = None
    if getattr(args, "refresh_surface", False):
        refresh = _refresh_liquid_surface(env)
"""
assert text.count(ANCHOR) == 1, text.count(ANCHOR)

INSERT = ANCHOR + '''
    # ---- TAKEOVER_CAPTURE_SPEC v1: dump the takeover-moment object state ----
    # Additive and opt-in; the replay below is untouched. Reads the live scene only.
    tko_capture = None
    if os.environ.get("RD_TKO_CAPTURE", "").strip().lower() not in ("", "0", "false", "no"):
        try:
            _cap_path = os.path.join(out_dir, f"attempt{attempt}_objstate_takeover.npz")
            tko_capture = objstate.snapshot_takeover(
                env, int(switch_step), _cap_path, robots=robots,
                archive=entry["objstate"],
                meta={"cell": entry["rel"], "policy": entry.get("policy"),
                      "pass": entry.get("pass"), "task": entry.get("task"),
                      "selector": entry.get("selector"), "layout": entry.get("layout"),
                      "t": entry.get("t"), "attempt": attempt,
                      "anchor_step": entry.get("anchor_step"),
                      "switch_step": int(switch_step), "task_L": entry.get("L"),
                      "suffix_steps": expected,
                      "fluid_velocity": "estimated:archive_backward_difference",
                      "source": "offline replay restore (post surface refresh)"})
            print(f"[tko] captured takeover state -> {_cap_path} "
                  f"{json.dumps(_json_safe(tko_capture))[:400]}", flush=True)
        except Exception as _cap_err:  # noqa: BLE001 - never fail the cell on capture
            tko_capture = {"ok": False, "error": f"{type(_cap_err).__name__}: {_cap_err}"}
            print(f"[tko] capture failed (cell continues): {tko_capture['error']}", flush=True)
    if os.environ.get("RD_TKO_CAPTURE_ONLY", "").strip().lower() not in ("", "0", "false", "no"):
        episode = {
            "cell": entry["rel"], "attempt": attempt, "switch_step": switch_step,
            "success": bool(env.success[0]), "suffix_steps": expected,
            "capture_only": True, "takeover_capture": tko_capture,
            "render": render, "refresh_surface": refresh,
            "objstate": entry["objstate"],
            "restore_report": restore_report,
        }
        _capjson = json.dumps(_json_safe(episode), indent=1) + "\\n"
        (Path(out_dir) / "capture.json").write_text(_capjson)
        # also write rerender.json so rerender_cells.py counts the cell as done and
        # the lane does not retry it (this out root is never fed to verify_replay.py)
        (Path(out_dir) / "rerender.json").write_text(_capjson)
        print("[tko] capture-only: skipping suffix replay and encode", flush=True)
        return
'''
text = text.replace(ANCHOR, INSERT)
assert "RD_TKO_CAPTURE_ONLY" in text
drv.write_text(text)
print("patched", drv, drv.stat().st_size)
