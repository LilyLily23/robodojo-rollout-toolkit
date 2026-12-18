#!/usr/bin/env python3
"""Compare saved initial liquid-task object states without launching a simulator."""

import argparse
import json
from pathlib import Path

import numpy as np


def initial_states(episode):
    with np.load(episode / 'objstate.npz', allow_pickle=False) as state:
        names = state['rigid_names']
        names = json.loads(names.item()) if names.ndim == 0 else names.tolist()
        objects = {}
        for index, name in enumerate(names):
            if name.split('/')[1] in {'wuliangye', 'mug', 'goblet'}:
                objects[name] = (state['rigid_pos'][0, index].astype(np.float64),
                                 state['rigid_quat'][0, index].astype(np.float64))
        particle_counts = [int(state[name].shape[1]) for name in state.files if name.endswith('_particles')]
    if sum('wuliangye' in name for name in objects) != 1 or len(particle_counts) != 1:
        raise ValueError(f'Expected one bottle and one fluid system in {episode}')
    return objects, particle_counts[0]


def report(reference, candidate):
    original, reference_particles = initial_states(reference)
    observed, candidate_particles = initial_states(candidate)
    if original.keys() != observed.keys():
        raise ValueError(f'Object names differ between {reference} and {candidate}')
    objects = {}
    for name, (old_pos, old_rot) in original.items():
        new_pos, new_rot = observed[name]
        cosine = abs(float(np.dot(old_rot, new_rot) / (np.linalg.norm(old_rot) * np.linalg.norm(new_rot))))
        objects[name] = {'ref_xyz': old_pos.tolist(), 'new_xyz': new_pos.tolist(),
                         'offset_m': float(np.linalg.norm(new_pos - old_pos)),
                         'rotation_degrees': float(2 * np.degrees(np.arccos(np.clip(cosine, 0, 1))))}
    return {'reference': str(reference), 'candidate': str(candidate), 'reference_particles': reference_particles,
            'candidate_particles': candidate_particles, 'objects': objects}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('candidate', type=Path)
    args = parser.parse_args()
    print(json.dumps(report(args.reference, args.candidate), indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
