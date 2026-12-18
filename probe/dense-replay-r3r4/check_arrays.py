"""Check dense replay archive schemas and sample-axis alignment before publication."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import json
from pathlib import Path
import zipfile

import numpy as np

from worker import CHECKPOINT, GRIP_BACKSTEP_S, GRIP_SCALE, SCHEMA, SEED_DOMAIN, read_plan, require


FIELDS = {
    'vlm_pooled': ('<u2', (19, 4, 2048)),
    'ae_pooled': ('<u2', (19, 10, 1024)),
    'ae_final_tokens': ('<u2', (10, 50, 1024)),
    'ae_selected_tokens': ('<u2', (3, 2, 50, 1024)),
    'token_ids': ('<i4', (200,)),
    'token_mask': ('|b1', (200,)),
    'modality_valid_counts': ('<i4', (4,)),
    'instruction_token_mask': ('|b1', (200,)),
    'state_token_mask': ('|b1', (200,)),
    'text_span_known': ('|b1', ()),
    'denoise_t': ('<f4', (10,)),
    'selected_layers': ('<i4', (3,)),
    'selected_steps': ('<i4', (2,)),
    'selected_t': ('<f4', (2,)),
    'predicted_actions': ('<f8', (50, 14)),
    'control_step': ('<i4', ()),
    'video_frame': ('<i4', ()),
    'state_row': ('<i4', ()),
    'replay_state': ('<f4', (14,)),
    'grid_10': ('|b1', ()),
    'grid_25': ('|b1', ()),
}


def audit(root, row, digest, deep=False):
    episode = root / row['id']
    receipt = json.loads((episode/'receipt.json').read_bytes())
    steps = np.asarray(row['added_steps'])
    n = len(steps)
    require(receipt['schema'] == SCHEMA and receipt['id'] == row['id'] and receipt['plan_sha256'] == digest
            and receipt['policy_seed'] == row['policy_seed'] and receipt['additions'] == n
            and receipt['steps'] == row['added_steps'] and receipt['video_frames'] == row['added_video_frames']
            and receipt['state_rows'] == row['added_state_rows'], f'{episode}: receipt')
    require(receipt['source'] == 'offline_reconstructed_observation' and receipt['checkpoint'] == CHECKPOINT
            and not receipt['executed'] and receipt['rng_domain'] == SEED_DOMAIN
            and receipt['gripper_scale'] == list(GRIP_SCALE) and receipt['gripper_backstep_s'] == GRIP_BACKSTEP_S,
            f'{episode}: provenance')
    anchors, matches = receipt['state_anchor_tokens_total'], receipt['state_anchor_tokens_exact']
    require(0 <= matches <= anchors == len(row['original_steps'])-1, f'{episode}: original anchor counters')
    path = episode/'arrays.npz'
    with zipfile.ZipFile(path) as bundle:
        members = bundle.infolist()
        require(len(members) == len(FIELDS) and {x.filename for x in members} == {k+'.npy' for k in FIELDS},
                f'{episode}: wrong archive members')
        for item in members:
            field = item.filename.removesuffix('.npy')
            with bundle.open(item) as stream:
                version = np.lib.format.read_magic(stream)
                require(version == (1, 0), f'{episode}: unsupported NPY header {item.filename}')
                shape, order, dtype = np.lib.format.read_array_header_1_0(stream)
                expected_dtype, trailing = FIELDS[field]
                require(shape == (n, *trailing) and dtype.str == expected_dtype and not order
                        and item.file_size == stream.tell() + int(np.prod(shape))*dtype.itemsize,
                        f'{episode}: invalid {field} array layout')
        if deep:
            require(bundle.testzip() is None, f'{episode}: CRC failure')
    with np.load(path, allow_pickle=False) as arrays:
        expected = {'control_step': steps, 'video_frame': row['added_video_frames'], 'state_row': row['added_state_rows'],
                    'grid_10': steps%10==0, 'grid_25': steps%25==0}
        for field, value in expected.items():
            require(np.array_equal(arrays[field], value), f'{episode}: invalid {field}')
        ids, mask = arrays['token_ids'], arrays['token_mask']
        instruction, state = arrays['instruction_token_mask'], arrays['state_token_mask']
        counts = arrays['modality_valid_counts']
        require(np.all(ids >= 0) and np.all(counts[:, :3] == 256) and np.array_equal(counts[:, 3], mask.sum(axis=1))
                and not (instruction & state).any() and not ((instruction | state) & ~mask).any(), f'{episode}: token groups')
        require(np.all(arrays['selected_layers'] == [6, 12, 16]) and np.all(arrays['selected_steps'] == [1, 10])
                and np.array_equal(arrays['selected_t'], arrays['denoise_t'][:, [0, -1]])
                and np.isfinite(arrays['replay_state']).all() and np.isfinite(arrays['predicted_actions']).all(),
                f'{episode}: timestep or prediction metadata')
        if deep:
            for field, (dtype, _) in FIELDS.items():
                if dtype == '<u2':
                    require(not np.any(arrays[field] & 0x7f80 == 0x7f80), f'{episode}: non-finite hidden {field}')
    return Counter(episodes=1, queries=n, anchors=anchors, exact_anchors=matches, bytes=path.stat().st_size)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--shards', type=int, default=1)
    parser.add_argument('--deep', action='store_true')
    args = parser.parse_args()
    require(0 <= args.shard < args.shards and 1 <= args.workers <= 32, 'Invalid workers or shard')
    rows, digest = read_plan(args.plan)
    rows = rows[args.shard::args.shards]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        totals = sum(pool.map(lambda row: audit(args.root, row, digest, args.deep), rows), Counter())
    print(json.dumps({'plan_sha256': digest, 'shard': args.shard, 'shards': args.shards, 'deep': args.deep, **totals}, sort_keys=True))


if __name__ == '__main__':
    main()
