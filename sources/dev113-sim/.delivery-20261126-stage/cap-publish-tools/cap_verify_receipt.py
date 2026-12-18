"""Verify a closed CAP replay before the worker makes it available for review."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

CAMERAS = ('head', 'left_wrist', 'right_wrist')


def digest(path):
    result = sha256()
    with path.open('rb') as stream:
        while chunk := stream.read(1024 * 1024):
            result.update(chunk)
    return result.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(entry_path, output, driver_version=None):
    output = output.resolve(strict=True)
    receipt_path = output / 'receipt.json'
    require(receipt_path.is_file() and not receipt_path.is_symlink(), 'Missing ordinary CAP receipt')
    entry = json.loads(entry_path.read_bytes())
    receipt = json.loads(receipt_path.read_bytes())
    if driver_version is not None:
        require(receipt.get('driver_version') == driver_version, 'Unexpected CAP driver version')
    length = entry['terminal_native_step']
    boundaries = [row['step'] for row in entry['boundaries']]
    require(receipt['case'] == entry['case'] and receipt['task'] == entry['task'], 'Mismatched replay identity')
    require(receipt['entry_sha256'] == digest(entry_path) and receipt['actions_sha256'] == entry['actions_sha256'],
            'Mismatched replay input hashes')
    layout_sha = entry.get('provenance', {}).get('layout_sha256')
    if layout_sha is not None:
        require(receipt['scene']['scene_layout_sha256'] == layout_sha, 'CAP replay used a different layout')
    require(receipt['steps'] == receipt['actions'] == length, 'Unexpected replay action count')
    require(receipt['restore_boundaries_before_steps'] == boundaries, 'Missing, extra or shifted restore boundaries')
    require(receipt['frames'] == length + 1 == receipt['terminal_native_step'] + 1 and receipt['frame_rate'] == 25,
            'Wrong replay frame count or native rate')
    require(receipt['frame_alignment'] == 'pre_action_then_terminal', 'Media clock does not begin with pre-action S0')
    require(receipt['camera_frames'] == dict.fromkeys(CAMERAS, length + 1)
            and set(receipt['videos']) == set(receipt['terminal_frames']) == set(CAMERAS), 'Missing camera outputs')
    first_tick = receipt['first_physics_step']
    require(receipt['physics_substeps_per_action'] == 10 and receipt['physics_dt_seconds'] == 0.004
            and receipt['terminal_physics_step'] - first_tick == length * 10, 'Unexpected physics clock')
    require(receipt['final_reward_checks'] == 1, 'Final reward was not evaluated exactly once')
    require([row['step'] for row in receipt['boundaries']] == boundaries, 'Missing restored state records')
    render_samples = [receipt['initial_render']] if 0 not in boundaries else []
    for record, source in zip(receipt['boundaries'], entry['boundaries']):
        step = source['step']
        require(record['input'] == source and record['action_count'] == step and record['physics_step'] == first_tick + 10 * step
                and record['restore_action_delta'] == record['restore_physics_delta'] == 0 and record['visibility_stable'],
                f'Unexpected scene or clock change at restore step {step}')
        if driver_version == 2:
            proof = record['rigid_readback']
            latest = proof['phases']['after_canonical_capture']
            require(proof['field_atol'] == 1e-5, f'Unexpected rigid readback tolerance at {step}')
            for name, measurements in latest.items():
                errors = [value for key, value in measurements.items() if key.startswith('max_abs_')]
                require(len(errors) == 4 and all(math.isfinite(error) and error <= 1e-5 for error in errors)
                        and measurements['physics_handle_active'], f'CAP output lost archived rigid state for {name}')
        render_samples.append(record['render'])
    for render in render_samples:
        require(render['fxaa_op'] == 2 and render['dlaa_op'] == 4 and render['warmup_passes'] == 64
                and render['physics_steps_in_warmup'] == 0, 'Unexpected render settings or physics in warmup')
    reward = receipt['real_verdict']
    require(math.isfinite(reward['reward']) and reward['verdict'] in ('pass', 'fail'), 'No same-run final reward')
    expected_success = reward['verdict'] == 'pass' and reward['reward'] > 0.999
    require(receipt['success'] is expected_success, 'Inconsistent reward and success label')
    required = {'trajectory.npz', 'objstate.npz'}
    required.update(receipt['videos'].values())
    required.update(receipt['terminal_frames'].values())
    for step in boundaries:
        required.update(f'boundaries/S{step:06d}-{when}.npz' for when in ('before', 'after'))
    require(required <= set(receipt['files']), 'Missing state or media from verified replay file list')
    for name, info in receipt['files'].items():
        path = output / name
        require(path.resolve(strict=True) == path and path.is_relative_to(output) and path != output
                and path.is_file() and path != receipt_path, f'Unexpected replay file {name}')
        require(path.stat().st_size == info['bytes'] > 0 and digest(path) == info['sha256'],
                f'Incomplete replay file or hash mismatch: {name}')
    return entry, receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('entry', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--driver-version', type=int)
    args = parser.parse_args()
    try:
        entry, receipt = verify(args.entry, args.output, args.driver_version)
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.exit(1, f'CAP receipt unavailable or incomplete: {error}\n')
    print(f"Verified {entry['case']} at step {receipt['steps']} with reward {receipt['real_verdict']['reward']}")


if __name__ == '__main__':
    main()
