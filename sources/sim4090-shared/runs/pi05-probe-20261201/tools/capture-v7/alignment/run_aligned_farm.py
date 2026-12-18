#!/usr/bin/env python3
"""Run the historical farm driver with in-memory action-RPC alignment hooks."""

from pathlib import Path
import os
import tokenize

from rollout_alignment import RolloutAlignment


# Each anchor is specific to the mirrored farm driver. Fail before starting
# Kit if a selected driver has drifted from the tested execution structure.
PATCHES = (
    (
        "os.chdir(ROOT)\n",
        "_probe.validate_args(args, layouts)\nos.chdir(ROOT)\n",
    ),
    (
        "env = ee.create_eval_env(env_cfg, simulation_app)\n",
        "env = _probe.create_env(ee.create_eval_env, env_cfg, simulation_app)\n",
    ),
    (
        "    query_idx = 0\n    step = 0\n",
        "    _probe.start_episode(env, ep_dir, args.task, args.selector, li)\n"
        "    query_idx = 0\n    step = 0\n",
    ),
    (
        "        while not hook_done and not env.is_episode_end() and step < 1200:\n"
        "            _obs_raw = env.get_obs()\n",
        "        while not hook_done and not env.is_episode_end() and step < 1200:\n"
        "            _obs_raw = _probe.observe(step)\n",
    ),
    (
        '            elif USE_INFER:\n'
        '                actions = mc.infer(obs)\n'
        '            else:\n'
        '                mc.call(func_name="update_obs", obs=obs)\n'
        '                actions = mc.call(func_name="get_action")\n',
        '            elif USE_INFER:\n'
        '                actions = _probe.query(mc, query_idx, atomic=True, obs=obs)\n'
        '            else:\n'
        '                mc.call(func_name="update_obs", obs=obs)\n'
        '                actions = _probe.query(mc, query_idx)\n',
    ),
    (
        '                if not USE_INFER:\n'
        '                    mc.call(func_name="update_obs", obs=obs)\n'
        '        final_score = cur_score(env)\n',
        '                if not USE_INFER:\n'
        '                    mc.call(func_name="update_obs", obs=obs)\n'
        '            _probe.finish_query(step)\n'
        '        final_score = cur_score(env)\n',
    ),
    (
        '            json.dump(ep, f, indent=2)\n'
        '        save_traj(os.path.join(ep_dir, "traj.npz"), acts, states, ees)\n'
        '        # ---- object state (takeover without replay) ------------------------\n',
        '            json.dump(ep, f, indent=2, default=_probe.encode_verdict_value)\n'
        '        save_traj(os.path.join(ep_dir, "traj.npz"), acts, states, ees)\n'
        '        # ---- object state (takeover without replay) ------------------------\n',
    ),
    (
        '            json.dump(ep, f, indent=2)\n'
        '        save_traj(os.path.join(ep_dir, "traj.npz"), acts, states, ees)\n'
        '        if RECORD and rec_chunks:\n',
        '            json.dump(ep, f, indent=2, default=_probe.encode_verdict_value)\n'
        '        save_traj(os.path.join(ep_dir, "traj.npz"), acts, states, ees)\n'
        '        if RECORD and rec_chunks:\n',
    ),
    (
        '            print(f"[farm] layout{li} save_video failed: {e}", flush=True)\n',
        '            print(f"[farm] layout{li} save_video failed: {e}", flush=True)\n'
        '            raise\n'
        '        _probe.commit(ep, med_dir)\n',
    ),
)


def instrument(driver: Path):
    with tokenize.open(driver) as handle:
        source = handle.read()
    for original, patched in PATCHES:
        if source.count(original) != 1:
            raise ValueError(f"Unsupported farm driver {driver}: expected one anchor {original.splitlines()[0].strip()!r}")
        source = source.replace(original, patched, 1)
    return source


def main():
    driver = Path(os.environ["RD_PROBE_LEGACY_DRIVER"]).resolve(strict=True)
    alignment = RolloutAlignment(Path(os.environ["RD_PROBE_EPISODE"]).resolve(strict=True))
    code = compile(instrument(driver), str(driver), "exec")
    # The driver resolves obs_shrink, objstate, and real_verdict beside its
    # original source. sys.argv keeps the aligned entry for the launcher.
    exec(code, {"__name__": "__main__", "__file__": str(driver), "__package__": None, "_probe": alignment})
    if not alignment.committed:
        raise RuntimeError("The historical farm driver exited without a complete probe alignment index")


if __name__ == "__main__":
    main()
