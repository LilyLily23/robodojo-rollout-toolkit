"""Replay and record a historical expert suffix on the restored task state."""

from functools import partial
from hashlib import file_digest
import json
from pathlib import Path

import objstate
from recorded_suffix import record_suffix, save_videos
from repair_capture import RigidTrace, frozen_probe, prepare, profile, sampled_frame, visibility


def replay(env, out_dir, entry, restore, robots, all_robots, verifier, refresh_surface):
    out = Path(out_dir)
    attempt, switch, count = (int(entry[key]) for key in ('attempt', 'switch_step', 'suffix_steps'))
    if not 0 < count <= int(entry['L']) or env.take_action_cnt[0] != switch:
        raise RuntimeError('Replay has an invalid switch, budget or suffix length')
    if (out / 'rerender.json').exists():
        raise FileExistsError(f'Existing closed replay in {out}')
    visibility_at_switch = visibility(env)
    refresh = refresh_surface(env) if refresh_surface else None
    if visibility(env) != visibility_at_switch:
        raise RuntimeError('Surface refresh changed scene visibility')
    render = prepare(env, out)
    if profile()[0] == 'frozen_probe':
        return frozen_probe(env, out / 'frozen')
    archive = objstate.load_objstate(entry['objstate'])
    snap_file = out / f'attempt{attempt}_objstate_takeover.npz'
    source = {'source_traj_sha256': entry['source_traj_sha256'],
              'source_objstate_sha256': entry['source_objstate_sha256'],
              'source_suffix_sha256': entry['source_suffix_sha256']}
    snap = objstate.snapshot_takeover(env, switch, str(snap_file), robots=all_robots, archive=archive,
                                    meta={'task': entry['task'], 'selector': entry['selector'],
                                          'layout': entry['layout'], 'anchor_step': entry['anchor_step'],
                                          'task_L': entry['L'], 'driver': 'repair_driver.py', **source},
                                    verbose=False)
    trace = RigidTrace(env)
    trace.append(env)
    try:
        capture = partial(sampled_frame, passes=profile()[2])
        suffix_file = out / f'attempt{attempt}_suffix.npz'
        original_steps = entry.get('replay_original_steps', count)
        stats = record_suffix(env, entry['npz'], count, robots, trace=trace, capture=capture,
                              record_to=suffix_file, source_frames=original_steps)
        if env.take_action_cnt[0] != switch + count:
            raise RuntimeError('Incorrect action count at the end of the clip')
        if visibility(env) != visibility_at_switch:
            raise RuntimeError('Rigid visibility changed during the replay')
        verdict = verifier.read(env)
        trace_file = out / f'attempt{attempt}_rigid_trace.npz'
        trace.save(trace_file)
        # Persist the videos for physical/visual QA even when the task fails.
        videos = save_videos(env, out, attempt)
    finally:
        env._abort_video_writers()
    with suffix_file.open('rb') as stream:
        suffix_sha = file_digest(stream, 'sha256').hexdigest()
    result = {
        'replayed_suffix': {'path': suffix_file.name, 'sha256': suffix_sha},
        'requested_switch_step': entry.get('requested_switch_step', switch),
        'replay_original_steps': original_steps,
        'cell': entry['rel'], 'id': entry['id'], 'task': entry['task'], 'expert': entry['policy'],
        'selector': entry['selector'], 'layout': entry['layout'], 't': entry['t'],
        'attempt': attempt, 'L': entry['L'], 'switch_step': switch, 'steps': switch + count,
        'suffix_steps': count, 'first_frame': 'after first recorded suffix action',
        'render': render, 'replay': stats, 'videos': videos, 'npz': entry['npz'],
        'objstate': entry['objstate'], 'refresh_surface': refresh,
        'real_verdict': verdict, 'real_success': verdict.get('verdict') == 'pass',
        'objstate_takeover': {**snap, 'path': snap_file.name}, 'rigid_trace': trace_file.name,
        'restore_report': restore, **source,
    }
    target = out / 'rerender.json'
    temp = target.with_suffix('.json.tmp')
    temp.write_text(json.dumps(objstate.json_safe(result), indent=2, allow_nan=False) + '\n')
    temp.replace(target)
    print(f'[repair] {entry["id"]} verdict={verdict.get("verdict")} recorded={count}', flush=True)
    return result
