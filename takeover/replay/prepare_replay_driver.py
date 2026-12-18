"""Build an isolated repaired offline replay driver from the audited inputs."""

from pathlib import Path

HERE = Path(__file__).resolve().parent


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f'Expected one patch site: {old!r}')
    return source.replace(old, new)


def load(name):
    return (HERE / 'reference' / 'old' / name).read_text()


def build():
    src = load('rerender_arm4.py')
    src = replace_once(src, 'args = parser.parse_args()\n', '''args = parser.parse_args()
if args.rerender and os.environ.get('RD_REPAIR_MATERIAL_ROOT'):
    from seed_materials import seed_for_campaign
    seed_for_campaign(os.environ['RD_REPAIR_MATERIAL_ROOT'], os.environ.get('XDG_CACHE_HOME'))
''')
    old = '    OmegaConf.update(env_cfg, "sim.render.antialiasing_mode", "FXAA", force_add=True)'
    src = replace_once(src, old, old + '''
    from repair_capture import DENOISER, SPP, profile
    _name, _overrides, _passes = profile()
    if SPP in _overrides:
        OmegaConf.update(env_cfg, "sim.render.samples_per_pixel", _overrides[SPP], force_add=True)
        OmegaConf.update(env_cfg, "sim.render.enable_dl_denoiser", _overrides[DENOISER], force_add=True)''')
    src = replace_once(src, '    if fluid_archive is not None:\n', '''    if args.rerender:
        from rigid_restore import restore_rigid_motion

        report["rigid_motion"] = restore_rigid_motion(env, data, row, _objstate)
        print(f"[rr] rigid motion readback after restore: {json.dumps(report['rigid_motion'])}", flush=True)
    if fluid_archive is not None:
''')
    src = replace_once(src, '            restore_report["anchor_plan"] = _aplan\n', '''            if args.rerender:
                env.take_action_cnt[0] = int(_anchor)
            restore_report["anchor_plan"] = _aplan
''')
    src = replace_once(src, '''                if env.take_action_cnt[0] != max(0, switch_step - _anchor):
                    raise RuntimeError("Recorded anchor actions were not all applied")
                return _rerender_after_restore(env, out_dir, _rr_ent, switch_step, restore_report)''', '''                if env.take_action_cnt[0] != switch_step:
                    raise RuntimeError("Recorded anchor actions were not all applied")
                from repair_replay import replay
                return replay(env, out_dir, _rr_ent, restore_report, robots, ALL_ROBOTS,
                              real_verdict_mod, _refresh_liquid_surface if args.refresh_surface else None)''')
    (HERE / 'repair_driver.py').write_text(src)

    suffix = load('recorded_suffix.py')
    suffix = replace_once(suffix, 'expected_frames, robots, skip_obs=False):',
                          'expected_frames, robots, skip_obs=False, *, trace=None, capture=None, record_to=None, source_frames=None):')
    suffix = replace_once(suffix, '    for key, values in (actions | states).items():', '''    full_length = expected_frames if source_frames is None else int(source_frames)
    if full_length < expected_frames:
        raise ValueError('The expected replay is longer than its source suffix')
    for key, values in (actions | states).items():''')
    suffix = replace_once(suffix, 'values.ndim != 2 or len(values) != expected_frames or not np.isfinite(values).all()',
                          'values.ndim != 2 or len(values) != full_length or not np.isfinite(values).all()')
    suffix = replace_once(suffix, '    errors = np.empty(expected_frames)', '''    errors = np.empty(expected_frames)
    observations = {key: [] for key in states}
    poses = {key: [] for key in states}''')
    suffix = replace_once(suffix, '''            errors[i] = max(
                float(np.abs(
                    np.asarray(env.robot_manager.get_joint(robot)[0])
                    - states[env.robot_manager.process_name(robot.arm_name)][i]
                ).max())
                for robot in robots
            )''', '''            step_errors = []
            for robot in robots:
                key = env.robot_manager.process_name(robot.arm_name)
                joint = np.asarray(env.robot_manager.get_joint(robot)[0], dtype=np.float64)
                observations[key].append(joint.copy())
                pose = env.robot_manager.get_real_endpose(robot, env_idx_list=[0], is_relative=False)[0]
                poses[key].append(np.asarray(pose, dtype=np.float64).copy())
                step_errors.append(float(np.abs(joint - states[key][i]).max()))
            errors[i] = max(step_errors)''')
    suffix = replace_once(suffix, '    if skip_obs:\n', '''    if record_to is not None:
        tensors = {f'{ACTION_PREFIX}{key}': values[:expected_frames] for key, values in actions.items()}
        tensors.update({f'suffix_state_{key}': values for key, values in observations.items()})
        tensors.update({f'suffix_ee_{key}': values for key, values in poses.items()})
        if any(len(values) != expected_frames or not np.isfinite(values).all() for values in tensors.values()):
            raise RuntimeError('Invalid newly replayed action or realized arm state array')
        np.savez_compressed(record_to, **tensors)
    if skip_obs:
''')
    suffix = replace_once(suffix, '            if not skip_obs:\n                obs = env.get_obs()', '''            if trace is not None:
                trace.append(env)
            if not skip_obs:
                obs = capture(env) if capture else env.get_obs()''')
    (HERE / 'recorded_suffix.py').write_text(suffix)


if __name__ == '__main__':
    build()
