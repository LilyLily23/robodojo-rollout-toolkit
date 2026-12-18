#!/usr/bin/env python3
"""Wire the TAKEOVER_CAPTURE_SPEC v1 capture point into the four takeover drivers.

restore completes -> snapshot_takeover() -> §4 checks -> first expert action.
Everything is additive and behind RD_TKO_CAPTURE=1; with the flag unset each
driver behaves exactly as before (the helper returns None immediately).
"""
import hashlib
import os
import sys

HELPER = '''
# --------------------------------------------------------------------------
# TAKEOVER CAPTURE (TAKEOVER_CAPTURE_SPEC.md v1) -- additive, RD_TKO_CAPTURE=1
# --------------------------------------------------------------------------
_TKO_CAP = None


def _tko_capture_point(env, robots, out_dir, attempt, switch_step, anchor_step=None,
                       objdata=None, next_action=None, extra_meta=None):
    """restore done -> dump `attempt<N>_objstate_takeover.npz` -> §4 checks.

    Writes the single-frame snapshot (rigid/art/garment/fluid/robot/appearance +
    garment+fluid velocities + fluid Isosurface mesh + meta), runs the four
    TAKEOVER_CAPTURE_SPEC §4 checks and returns the block that goes into
    `attempt<N>_episode.json` as `objstate_takeover`.

    No-op (returns None) unless RD_TKO_CAPTURE=1, so the four production lines
    are byte-equivalent with the flag off.  The snapshot itself only reads the
    live scene -- it cannot perturb the rollout.
    """
    global _TKO_CAP
    import objstate as _objstate

    if not _objstate.capture_enabled():
        return None
    tag = "attempt%d" % int(attempt)
    npz_path = os.path.join(out_dir, tag + "_objstate_takeover.npz")
    meta = {
        "driver": os.path.basename(os.path.abspath(__file__)),
        "argv": list(sys.argv), "host": os.uname().nodename, "pid": os.getpid(),
        "task": args.task, "selector": int(args.selector), "layout": int(args.layout),
        "t": float(args.t), "task_L": int(args.L),
        "E_frame": int(round(float(args.t) * int(args.L))),
        "policy": os.environ.get("RD_POLICY", ""),
        "seed": os.environ.get("ROBODOJO_RUN_ID", ""),
        "switch_step": int(switch_step),
        "anchor_step": (None if anchor_step is None else int(anchor_step)),
        "restore_only": bool(_RESTORE_ONLY),
    }
    meta.update(extra_meta or {})
    try:
        cap = _objstate.snapshot_takeover(env, int(switch_step), npz_path, robots=robots,
                                          archive=objdata, meta=meta, verbose=True)
    except Exception as exc:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        _TKO_CAP = {"path": os.path.basename(npz_path), "status": "capture_failed",
                    "error": "%s: %s" % (type(exc).__name__, exc)}
        return _TKO_CAP
    check4 = os.environ.get("RD_TKO_CAPTURE_CHECK4", "0").strip().lower() not in (
        "", "0", "false", "no")
    try:
        checks = _objstate.validate_capture(
            env, npz_path, robots=robots, archive=objdata,
            next_action=(next_action if check4 else None), verbose=True)
    except Exception as exc:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        checks = {"ok": False, "error": "%s: %s" % (type(exc).__name__, exc)}
    cap["checks"] = checks
    cap["checks_ok"] = (bool(checks.get("position", {}).get("ok"))
                        and bool(checks.get("velocity", {}).get("ok"))
                        and bool(checks.get("isosurface", {}).get("ok")))
    block = {
        "path": os.path.basename(npz_path), "sha256": cap["sha256"],
        "n_rigid": cap["n_rigid"], "n_fluid": cap["n_fluid"],
        "n_particles": cap["n_particles"], "bytes": cap["bytes"],
        "has_velocities": cap["has_velocities"],
        "has_isosurface": cap["has_isosurface"],
        "velocity_modes": cap["velocity_modes"],
        "capture_status": "ok" if cap["checks_ok"] else "capture_invalid",
        "checks": {
            "position_ok": checks.get("position", {}).get("ok"),
            "position_max_abs": checks.get("position", {}).get("max_abs_overall"),
            "velocity_ok": checks.get("velocity", {}).get("ok"),
            "isosurface_ok": checks.get("isosurface", {}).get("ok"),
            "one_step_rms_mm": checks.get("one_step", {}).get("rms_mm"),
        },
    }
    _TKO_CAP = block
    for suffix, payload in (("_capture_checks.json", {"summary": block, "checks": checks}),
                            ("_objstate_takeover.json", block)):
        p = os.path.join(out_dir, tag + suffix)
        try:
            with open(p, "w") as f:
                json.dump(_objstate.json_safe(payload), f, indent=1)
        except Exception as exc:  # noqa: BLE001
            print("[tko] capture dump failed %s: %s" % (p, exc), flush=True)
    print("[tko] objstate_takeover " + json.dumps(_objstate.json_safe(block)), flush=True)
    return block


'''

CALL = '''        # --- TAKEOVER CAPTURE (spec v1): restore done -> capture -> first expert action
        _tko_next_act = None
        try:
            if prefix_acts and int(switch_step) < len(prefix_acts):
                _tko_next_act = prefix_acts[int(switch_step)]
        except Exception:  # noqa: BLE001
            _tko_next_act = None
        _tko_capture_point(env, ALL_ROBOTS, out_dir, attempt, switch_step,
                           anchor_step=(_anchor if restore_mode else None),
                           objdata=(_objdata if restore_mode else None),
                           next_action=_tko_next_act)
'''


def patch(path, restore_only_anchor, merge_anchor_extra=None):
    src = open(path).read()
    orig = src
    # 1) helper before _pid_alive
    assert "def _pid_alive(pid):" in src, path
    if "def _tko_capture_point(" not in src:
        src = src.replace("def _pid_alive(pid):", HELPER + "def _pid_alive(pid):", 1)
    # 2) capture call immediately before the restore_only early-exit
    marker = "        if _RESTORE_ONLY:"
    assert marker in src, (path, "restore_only marker")
    if "_tko_capture_point(env, ALL_ROBOTS" not in src:
        src = src.replace(marker, CALL + marker, 1)
    # 3) merge the block into the episode json(s)
    merge = ('        if _TKO_CAP is not None:\n'
             '            ep["objstate_takeover"] = _TKO_CAP\n')
    if merge_anchor_extra:
        anchor = merge_anchor_extra[0]
        assert anchor in src, (path, "merge anchor", anchor[:60])
        head = "        }\n"
        if head in anchor:
            i = src.index(anchor) + len(head)
            src = src[:i] + merge + src[i:]
    assert src != orig, path
    open(path, "w").write(src)
    return src


FILES = [
    ("takeover_restore_bin_takeover_restore.py",
     '                "restore_objstate": _cell_obj, "restore_settle": args.restore_settle,\n',
     ['        }\n        with open(os.path.join(out_dir, f"attempt{attempt}_episode.json"), "w") as f:\n            json.dump(ep, f, indent=2)\n\n        out = {}']),
    ("takeover_vpp2_bin_takeover_restore_vpp2.py",
     '                "restore_objstate": _cell_obj, "restore_settle": args.restore_settle,\n',
     ['        }\n        with open(os.path.join(out_dir, f"attempt{attempt}_episode.json"), "w") as f:\n            json.dump(ep, f, indent=2)\n\n        out = {}']),
    ("takeover_vpp2_bin_takeover_restore_bt.py",
     '                "restore_objstate": _cell_obj, "restore_settle": args.restore_settle,\n',
     ['        }\n        with open(os.path.join(out_dir, f"attempt{attempt}_episode.json"), "w") as f:\n            json.dump(ep, f, indent=2)\n\n        out = {}']),
    ("takeover_wallx_scripts_takeover_wallx.py",
     '                "restore_objstate": restore_path, "restore_settle": args.restore_settle,\n',
     ['        }\n        with open(os.path.join(out_dir, f"attempt{attempt}_episode.json"), "w") as f:\n            json.dump(ep, f, indent=2)\n\n        out = {}']),
]

if __name__ == "__main__":
    for name, ro, mg in FILES:
        patch(name, ro, mg)
        h = hashlib.md5(open(name, "rb").read()).hexdigest()
        n = open(name).read().count("_tko_capture_point")
        print("%-46s md5=%s call_sites=%d" % (name, h, n))
