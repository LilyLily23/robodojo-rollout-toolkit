#!/usr/bin/env python3
"""Compare the deployed Pi0.5 checkpoint with capture on identical input and noise."""

import argparse
import json
from pathlib import Path
import sys
import time

import jax
import numpy as np


HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE / 'policy')]
from hidden.sampler import PolicySampler
from policy_server import load_policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repo', type=Path)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--profile', choices=('stock', 'capture'))
    parser.add_argument('--profile-output', type=Path)
    parser.add_argument('--cases', type=int, default=1)
    args = parser.parse_args()
    if not 1 <= args.cases <= 16:
        parser.error('--cases must be between 1 and 16')
    policy = load_policy(args.repo, args.checkpoint, 'build_tower').policy
    sampler = PolicySampler(policy)
    rng = np.random.default_rng(51205)
    observation = {'images': {name: rng.integers(0, 256, size=(3, 224, 224), dtype=np.uint8)
                               for name in ('cam_high', 'cam_left_wrist', 'cam_right_wrist')},
                   'state': np.zeros(14, dtype=np.float32), 'prompt': 'Build a tower with the blocks.'}
    key = jax.random.key(2026121000)
    noise = rng.standard_normal((50, 32), dtype=np.float32)
    if args.profile:
        from hashlib import sha256
        import os
        import subprocess

        stats = jax.devices()[0].memory_stats()
        capture = args.profile == 'capture'
        warm_output, _, warm_native = sampler._infer(observation, noise, key, capture=capture)
        timings = []
        for _ in range(12):
            start = time.perf_counter_ns()
            outputs, _, native = sampler._infer(observation, noise, key, capture=capture)
            timings.append((time.perf_counter_ns() - start) / 1_000_000)
        assert np.array_equal(warm_output['actions'], outputs['actions']), 'Repeat changed the policy action'
        if args.profile_output is not None:
            np.savez(args.profile_output, native=np.asarray(native), actions=outputs['actions'],
                     first_native=np.asarray(warm_native))
        gpu = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,used_gpu_memory',
                                       '--format=csv,noheader,nounits'], text=True)
        process_mib = [int(line.split(',')[1]) for line in gpu.splitlines() if line.split(',')[0] == str(os.getpid())]
        report = {'profile': args.profile, 'median_ms': float(np.median(timings)),
                  'action_sha256': sha256(np.asarray(outputs['actions']).tobytes()).hexdigest(),
                  'allocator_before': stats, 'allocator_after': jax.devices()[0].memory_stats(),
                  'nvml_process_mib': sum(process_mib)}
        print(json.dumps(report, allow_nan=False), flush=True)
        return
    result = sampler.verify_equivalence(observation, rng=key, noise=noise)
    cases = [result]
    prompts = ('Fold the clothes.', 'Pour the liquid into the cup.', 'Stack the three bowls together.',
               'Make a kong with the mahjong tiles.', 'Put the bottles into the dustbin.')
    for index in range(1, args.cases):
        candidate = {'images': {name: rng.integers(0, 256, size=(3, 224, 224), dtype=np.uint8)
                                for name in observation['images']},
                     'state': rng.uniform(-0.5, 0.5, size=14).astype(np.float32),
                     'prompt': prompts[(index - 1) % len(prompts)]}
        cases.append(sampler.verify_equivalence(candidate, rng=jax.random.fold_in(key, index),
                                                noise=rng.standard_normal((50, 32), dtype=np.float32)))
    durations = {}
    for label, capture in (('stock', False), ('capture', True)):
        samples = []
        for _ in range(4):
            start = time.perf_counter()
            output, _, _ = sampler._infer(observation, noise, key, capture=capture)
            np.asarray(output['actions'])
            samples.append((time.perf_counter() - start) * 1000)
        durations[label] = float(np.median(samples))
    print(json.dumps({'checkpoint': str(args.checkpoint), 'jax': jax.__version__, 'platform': jax.default_backend(),
                      'same_input_same_noise': result, 'warm_median_ms': durations, 'cases': cases},
                     allow_nan=False), flush=True)
    max_error = max(check[part]['max_abs_diff'] for check in cases for part in ('native', 'transformed'))
    if max_error > 1e-5:
        raise RuntimeError('Captured actions diverge from the stock checkpoint at fixed input and noise')


if __name__ == '__main__':
    main()
