#!/usr/bin/env python3
"""Verify that a CAP replay actually applied every archived boundary pose."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

import numpy as np

from cap_replay import RIGID_FIELDS, ROBOT_FIELDS, digest, load_entry


# The native Liquid S222 proof used this setter/readback tolerance as well.
READBACK_ATOL = 1e-5


def stable_counter_name(name):
    return re.sub(r'_[0-9]+(?=#[0-9]+$)', '', name)


def match_names(expected, actual, *, match_process_counter=False):
    actual_indices = {name: index for index, name in enumerate(actual)}
    if len(actual) != len(actual_indices):
        raise ValueError(f'Duplicate live object names: {actual}')
    pending = set(actual_indices)
    matches = {name: name for name in expected if name in pending}
    pending -= matches.keys()
    for name in expected:
        if name in matches:
            continue
        candidates = [target for target in pending if match_process_counter
                      and stable_counter_name(target) == stable_counter_name(name)]
        if len(candidates) != 1:
            raise ValueError(f'Cannot match archived object {name} uniquely in {actual}')
        matches[name] = candidates[0]
        pending.remove(candidates[0])
    ordered = [(name, matches[name], index, actual_indices[matches[name]])
               for index, name in enumerate(expected)]
    return ordered, sorted(pending)


def unpad(array):
    if np.isinf(array).any():
        raise ValueError('Non-finite measured state')
    finite = np.flatnonzero(np.isfinite(array))
    if not np.array_equal(finite, np.arange(len(finite))):
        raise ValueError('Unexpected gap in padded joint field')
    return array[:len(finite)]


def error(expected, actual, *, padded=False, quaternion=False, root_pose=False):
    expected, actual = np.asarray(expected, np.float64), np.asarray(actual, np.float64)
    if padded:
        expected, actual = unpad(expected), unpad(actual)
    if expected.shape != actual.shape or not np.isfinite(expected).all() or not np.isfinite(actual).all():
        raise ValueError(f'Different shapes or non-finite values {expected.shape} / {actual.shape}')
    if quaternion or root_pose:
        orient = slice(3, 7) if root_pose else slice(None)
        left, right = expected[orient], actual[orient]
        if np.linalg.norm(left) == 0 or np.linalg.norm(right) == 0:
            raise ValueError('Invalid all-zero orientation')
        if np.dot(left, right) < 0:
            actual = actual.copy()
            actual[orient] *= -1
    return float(np.max(np.abs(expected - actual), initial=0.0))


def verify_state(source, source_row, source_step, actual, actual_row, actual_step):
    fields = {
        'rigid': RIGID_FIELDS,
        'robot': ROBOT_FIELDS,
        'art': ('art_joint_pos', 'art_joint_vel', 'art_root'),
        'garment': ('garment_root',),
        'fluid': (),
    }
    errors, missing_coverage = {}, {}
    for group, keys in fields.items():
        names_key = f'{group}_names'
        matches, extras = match_names(source.get(names_key, []), actual.get(names_key, []),
                                      match_process_counter=group in ('fluid', 'garment'))
        if extras:
            missing_coverage[group] = extras
        for source_name, live_name, j, k in matches:
            if group == 'rigid' and 'rigid_inst_names' in source:
                source_instance = re.sub(r'_\d+$', '', source['rigid_inst_names'][j])
                actual_instance = re.sub(r'_\d+$', '', actual['rigid_inst_names'][k])
                if actual_instance != source_instance:
                    raise ValueError(f'Archived and live rigid models differ for {source_name}')
            for key in keys:
                errors[f'{source_name}/{key}'] = error(
                    source[key][source_row, j], actual[key][actual_row, k],
                    padded=group in ('art', 'robot') and key != 'art_root',
                    quaternion=key == 'rigid_quat', root_pose=key in ('art_root', 'garment_root'))
            if group == 'garment':
                errors[f'{source_name}/points'] = error(source[f'garment_{j}_points'][source_row],
                                                        actual[f'garment_{k}_points'][actual_row])
            if group == 'fluid':
                s = np.flatnonzero(source['fluid_step_idx'] == source_step)
                a = np.flatnonzero(actual['fluid_step_idx'] == actual_step)
                if len(s) != 1 or len(a) != 1:
                    raise ValueError(f'Missing exact fluid particle sample for {live_name}')
                expected = np.asarray(source[f'fluid_{j}_particles'][s[0]], dtype=np.float32)
                observed = np.asarray(actual[f'fluid_{k}_particles'][a[0]], dtype=np.float32)
                if not np.array_equal(expected, observed):
                    raise ValueError(f'Fluid particles lack exact float32 readback for {live_name}')
                errors[f'{source_name}/particles'] = 0.0
    for counter in ('task_support_qlen', 'task_support_qtimes', 'task_support_checked'):
        if counter in source:
            if int(source[counter][source_row]) != int(actual[counter][actual_row]):
                raise ValueError(f'Archived task-state counter differs: {counter}')
            errors[counter] = 0.0
    failures = {key: value for key, value in errors.items() if value > READBACK_ATOL}
    if failures:
        raise ValueError(f'Restore setter/readback tolerance {READBACK_ATOL} exceeded: {failures}')
    return {'max_abs_errors': errors, 'unrecorded_live_objects': missing_coverage}


def verify_case(entry_path, result, objstate):
    entry, entry_sha, actions, boundaries = load_entry(entry_path, objstate)
    receipt = json.loads((result / 'receipt.json').read_bytes())
    if (receipt['case'] != entry['case'] or receipt['entry_sha256'] != entry_sha
            or receipt['actions_sha256'] != entry['actions_sha256'] or receipt['frames'] != len(actions) + 1
            or receipt['restore_boundaries_before_steps'] != list(boundaries)):
        raise ValueError('Receipt does not bind the exact CAP inputs')
    results = []
    if boundaries:
        live = objstate.load_objstate(str(result / 'objstate.npz'))
    for proof, (step, (_spec, expected, row, archive_step)) in zip(receipt['boundaries'], boundaries.items(), strict=True):
        relative = f'boundaries/S{step:06d}-after.npz'
        if (proof['step'] != step or proof['after'] != relative
                or proof['restore_action_delta'] != 0 or proof['restore_physics_delta'] != 0
                or not proof['visibility_stable']):
            raise ValueError(f'Run did not preserve the restore clock at S{step}')
        after_file = result / relative
        if digest(after_file) != receipt['files'][relative]['sha256']:
            raise ValueError(f'Boundary evidence digest differs at S{step}')
        actual_after = objstate.load_objstate(str(after_file))
        if actual_after['step_idx'].tolist() != [step]:
            raise ValueError(f'Incorrect boundary time in recorded after state S{step}')
        current = verify_state(expected, row, archive_step, actual_after, 0, step)
        main_row = objstate.step_index(live, step)
        canonical = verify_state(actual_after, 0, step, live, main_row, step)
        results.append({'step': step, 'archive_readback': current, 'canonical_frame_readback': canonical})
    return {'case': entry['case'], 'entry_sha256': entry_sha, 'atol': READBACK_ATOL,
            'boundaries': results, 'recorded_fields_agree': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--entry', required=True, type=Path)
    parser.add_argument('--result', required=True, type=Path)
    parser.add_argument('--runtime', type=Path,
                        default=Path(__file__).resolve().parent.parent / 'runtime-v5')
    args = parser.parse_args()
    sys.path.insert(0, str(args.runtime.resolve(strict=True)))
    import objstate

    print(json.dumps(verify_case(args.entry, args.result, objstate), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
