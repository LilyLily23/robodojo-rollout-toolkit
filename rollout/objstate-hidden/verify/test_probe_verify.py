import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import probe_verify as probe


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / 'raw-sync'))
from test_raw_sync import make_cell, update
sys.path.pop(0)

RAW = probe.raw
ROUND_03, ROUND_04 = probe.ROUNDS


def rewrite_npz(path, change):
    with np.load(path, allow_pickle=False) as bundle:
        arrays = {name: bundle[name] for name in bundle.files}
    change(arrays)
    np.savez_compressed(path, **arrays)


def rows(path):
    return [RAW.json_read(line) for line in path.read_bytes().splitlines()]


def write_rows(path, records):
    path.write_text(''.join(json.dumps(row, allow_nan=False) + '\n' for row in records))


def probe_arrays(index):
    arrays = {name: np.zeros(shape, dtype=storage) for name, (shape, _, storage) in probe.ARRAY_SPECS.items()}
    arrays['token_ids'][:8] = [2, 24, 6, 989, 7, 14, 200, 11]
    arrays['token_mask'][:8] = True
    arrays['instruction_token_mask'][2:4] = True
    arrays['state_token_mask'][5:7] = True
    arrays['text_span_known'][()] = True
    arrays['modality_valid_counts'][:] = [256, 256, 256, 8]
    arrays['denoise_t'][:] = np.arange(10, 0, -1) / 10
    arrays['selected_layers'][:] = [6, 12, 16]
    arrays['selected_steps'][:] = [1, 10]
    arrays['selected_t'][:] = arrays['denoise_t'][[0, 9]]
    arrays['predicted_actions'][:] = (index + np.arange(14)) / 100
    return arrays


def fixture_query(cell, identity, index, steps):
    start, end = index * probe.HORIZON, min((index + 1) * probe.HORIZON, steps)
    chunks = cell / 'probe' / probe.query_path(index)
    chunks.mkdir(parents=True)
    baseline = index * 100 + 1
    timing = {f'{event}_{clock}': origin + baseline + offset * 10
              for clock, origin in zip(probe.CLOCKS, (1_000_000_000, 1_796_097_600_000_000_000))
              for offset, event in enumerate(probe.SERVER_EVENTS, start=1)}
    rpc = {'request_id': f'fixture-req-{index}', 'type': 'call', 'step': index,
           'evaluation_id': 'fixture-evaluation', 'trial_id': 'fixture-trial'}
    identity = identity | {'query_idx': index}
    metadata = {'schema': probe.HIDDEN_SCHEMA, **identity, 'rpc': rpc, 'timing': timing, 'arrays': probe.ARRAY_MANIFEST}
    (chunks / 'query.json').write_bytes(RAW.json_bytes(metadata))
    alignment = {
        'schema_version': 1, **identity, 'rpc': 'CALL.get_action', 'request_id': rpc['request_id'],
        'control_step': start, 'physics_step': index * 10, 'physics_dt_s': 0.01, 'sim_time_s': index * 10 * 0.01,
        'video_frames': {camera: {'frame_idx': index * 2 + position, 'video_fps': 25}
                         for position, camera in enumerate(probe.CAMERAS)},
        'server': timing, 'probe_chunk': probe.query_path(index).as_posix(), 'predicted_steps': probe.HORIZON,
        'executed_start_step': start, 'executed_end_step': end,
    }
    for clock in probe.CLOCKS:
        alignment[f'request_{clock}'] = timing[f'request_received_{clock}'] - 10
        alignment[f'response_{clock}'] = timing[f'capture_written_{clock}'] + 10
    return alignment


def probe_cell(root, task, selector, layout, video, packets, round_name=ROUND_03, steps=3):
    seed = probe.expected_seed(round_name, task, selector, layout, root.name)
    cell = make_cell(root, task, selector, layout, seed, video, round_name)
    episode = RAW.json_read((cell / 'episode.json').read_bytes())
    episode['steps'] = episode['real_verdict']['take_action_cnt'] = steps
    episode['score_curve'] = [[index * 25, None] for index in range(1, steps // 25 + 1)]
    (cell / 'episode.json').write_bytes(RAW.json_bytes(episode))
    identity = {'round': round_name, 'task': task, 'selector': selector, 'layout': layout,
                'policy_seed': seed, 'dataset': root.name}
    records = []
    for index in range(probe.query_count(steps)):
        records.append(fixture_query(cell, identity, index, steps))
        (cell / 'probe' / probe.query_path(index) / 'arrays.npz').write_bytes(packets[index])
    write_rows(cell / probe.ALIGNMENT, records)

    def state_steps(arrays):
        for name, array in list(arrays.items()):
            if array.ndim and array.shape[0] == 3:
                arrays[name] = array[np.arange(steps) % 3]
        for name in ('step_idx', 'fluid_step_idx'):
            if name in arrays:
                arrays[name] = np.arange(1, steps + 1)
        state_meta = RAW.json_read(arrays['meta'].item())
        state_meta['n_steps'] = steps
        arrays['meta'] = RAW.json_bytes(state_meta).decode()

    def traj_steps(arrays):
        for name, array in list(arrays.items()):
            arrays[name] = array[np.arange(steps) % 3]
        columns = (slice(0, 6), slice(6, 7), slice(7, 13), slice(13, 14))
        actions = np.concatenate([probe_arrays(index)['predicted_actions'] for index in range(probe.query_count(steps))])[:steps]
        for name, column in zip(probe.ACTION_KEYS, columns):
            arrays[name] = actions[:, column]

    if steps != 3:
        rewrite_npz(cell / 'objstate.npz', state_steps)
    rewrite_npz(cell / 'traj.npz', traj_steps)
    return cell


class ProbeVerifyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory(dir=HERE, prefix='.verify-test-')
        cls.addClassCleanup(tmp.cleanup)
        cls.base = Path(tmp.name)
        cls.video = cls.base / 'source.mp4'
        subprocess.run([RAW.tool('ffmpeg'), '-nostdin', '-v', 'error', '-f', 'lavfi', '-i',
                        'color=blue:size=640x480:rate=25', '-frames:v', '7', '-c:v', 'libx264', '-threads', '1',
                        str(cls.video)], check=True, timeout=30)
        cls.packets = []
        for index in range(2):
            path = cls.base / f'packet{index}.npz'
            np.savez_compressed(path, **probe_arrays(index))
            cls.packets.append(path.read_bytes())

    def setUp(self):
        case = self.base / self._testMethodName
        self.source = case / probe.DATASET
        self.local = case / 'workstation'
        self.a100 = case / 'a100'

    def cli(self, *args, ok=True, env=None):
        result = subprocess.run([sys.executable, '-B', str(HERE / 'probe_verify.py'), *map(str, args)],
                                capture_output=True, text=True, timeout=180, env=env)
        if not ok:
            self.assertNotEqual(result.returncode, 0, result.stdout)
            return result.stderr
        self.assertEqual(result.returncode, 0, result.stderr)
        return RAW.json_read(result.stdout)

    def fixture(self):
        return probe_cell(self.source, 'build_tower', 0, 0, self.video, self.packets, steps=51)

    def verify_cell(self, cell, previous=None):
        return probe.inspect_cell(cell, ROUND_03, 'build_tower', 0, 0, previous)

    def test_camera_decode_receipt_and_exact_executed_actions(self):
        cell = self.fixture()
        receipt = self.base / 'receipt.json'
        evidence = self.cli('verify-cell', '--cell', cell, '--round', ROUND_03, '--task', 'build_tower',
                            '--selector', 0, '--layout', 0, '--receipt', receipt)
        self.assertEqual(evidence['frames'], 7)
        self.assertEqual(evidence['steps'], 51)
        self.assertEqual(evidence['queries'], 2)
        self.assertEqual(len(evidence['files']), 11)
        self.assertEqual(RAW.json_read(receipt.read_bytes()), evidence)
        with patch.object(RAW, 'inspect_video', side_effect=AssertionError('receipt should avoid full decode')):
            self.assertEqual(self.verify_cell(cell, evidence), (evidence, True))
        rewrite_npz(cell / 'traj.npz', lambda arrays: arrays[probe.ACTION_KEYS[2]].__setitem__((50, 0), 0.7))
        with patch.object(RAW, 'inspect_video', return_value=7):
            with self.assertRaisesRegex(ValueError, 'query-000001: Executed trajectory actions differ'):
                self.verify_cell(cell, evidence)

    def test_policy_writer_output_and_truncated_verified_span(self):
        import runpy
        from ml_dtypes import bfloat16

        writer = runpy.run_path(str(HERE.parent / 'policy' / 'sidecar.py'))
        cell = self.fixture()
        capture = cell / 'probe'
        index_path = capture / 'alignment.jsonl'
        aligned = rows(index_path)
        identity = {key: aligned[0][key] for key in ('round', 'task', 'selector', 'layout')}
        episode = writer['Episode'](identity, aligned[0]['policy_seed'], aligned[0]['dataset'], capture)
        for index, row in enumerate(aligned):
            directory = capture / probe.query_path(index)
            (directory / 'query.json').unlink()
            (directory / 'arrays.npz').unlink()
            directory.rmdir()
            arrays = probe_arrays(index)
            # Real tokenizer metadata can verify visible instruction tokens after the state suffix is truncated.
            arrays['state_token_mask'][:] = False
            for name in probe.BF16_SHAPES:
                arrays[name] = arrays[name].view(bfloat16)
            actions = arrays.pop('predicted_actions')
            row['rpc'] = 'INFER'
            rpc = {'request_id': row['request_id'], 'type': 'infer', 'step': 0,
                   'evaluation_id': 'fixture-evaluation', 'trial_id': None}
            request = writer['clock']('request')
            timing = writer['clock']('request_received') | writer['clock']('action_ready')
            row['probe_chunk'], row['server'] = writer['write_query'](
                episode, index, rpc=rpc, timing=timing, hidden=arrays, actions=actions,
            )
            row.update(request | writer['clock']('response'))
        write_rows(index_path, aligned)
        with patch.object(RAW, 'inspect_video', return_value=7):
            evidence, _ = self.verify_cell(cell)
        self.assertEqual(evidence['queries'], 2)
        self.assertEqual(evidence['steps'], 51)

    def test_reject_misaligned_rpc_records(self):
        cell = self.fixture()
        path = cell / probe.ALIGNMENT
        valid = rows(path)

        def mutate(index, change, expected):
            altered = copy.deepcopy(valid)
            change(altered[index])
            write_rows(path, altered)
            with self.assertRaisesRegex(ValueError, expected):
                self.verify_cell(cell)

        with patch.object(RAW, 'inspect_video', return_value=7):
            write_rows(path, valid[:1])
            with self.assertRaisesRegex(ValueError, 'Alignment row count'):
                self.verify_cell(cell)
            mutate(0, lambda row: row.update(executed_end_step=49), 'Invalid action interval')
            mutate(1, lambda row: row.update(control_step=51), 'Invalid action interval')
            mutate(0, lambda row: row.update(policy_seed=123), 'Alignment identity')
            mutate(0, lambda row: row.update(query_idx=False), 'Alignment identity')
            mutate(1, lambda row: row.update(request_id=valid[0]['request_id']), 'Duplicate action RPC request ID')
            mutate(1, lambda row: row.update(sim_time_s=3.4), 'Sim time must equal')
            mutate(1, lambda row: row['video_frames']['cam_left_wrist'].update(frame_idx=7), 'frame index must increase')
            mutate(1, lambda row: row['video_frames']['cam_head'].update(frame_idx=0), 'frame index must increase')
            mutate(0, lambda row: row.update(response_monotonic_ns=1), 'Invalid monotonic_ns order')
            mutate(0, lambda row: row['server'].update(action_ready_unix_ns=1000), 'Server timing differs')
            mutate(0, lambda row: row.update(probe_chunk='hidden/query-000001'), 'Wrong aligned hidden chunk path')
            write_rows(path, valid)
            chunk = cell / 'probe' / probe.query_path(1) / 'query.json'
            update(chunk, lambda metadata: metadata.update(round=ROUND_04))
            with self.assertRaisesRegex(ValueError, 'Hidden query identity'):
                self.verify_cell(cell)

    def test_reject_invalid_shape_dtype_tokens_and_noise(self):
        cell = self.fixture()
        path = cell / 'probe' / probe.query_path(0) / 'arrays.npz'
        cases = [
            (lambda arrays: arrays.update(vlm_pooled=arrays['vlm_pooled'][:18]), 'vlm_pooled: expected'),
            (lambda arrays: arrays.update(ae_final_tokens=arrays['ae_final_tokens'].astype('<f4')), 'ae_final_tokens: expected'),
            (lambda arrays: arrays['ae_pooled'].__setitem__((0, 0, 0), 0x7F80), 'non-finite BF16'),
            (lambda arrays: arrays['predicted_actions'].__setitem__((49, 0), np.inf), 'non-finite float64'),
            (lambda arrays: arrays['token_ids'].__setitem__(0, 257152), 'Token IDs'),
            (lambda arrays: arrays['token_mask'].__setitem__(0, False), 'Token IDs'),
            (lambda arrays: arrays['modality_valid_counts'].__setitem__(0, 257), '256 patch tokens'),
            (lambda arrays: arrays['instruction_token_mask'].__setitem__(5, True), 'spans overlap'),
            (lambda arrays: arrays['text_span_known'].__setitem__((), False), 'empty masks'),
            (lambda arrays: arrays['denoise_t'].__setitem__(9, 0.01), 'denoise steps or t values'),
            (lambda arrays: arrays['selected_layers'].__setitem__(0, 5), 'selected layers'),
        ]
        with patch.object(RAW, 'inspect_video', return_value=7):
            for change, expected in cases:
                with self.subTest(expected=expected):
                    path.write_bytes(self.packets[0])
                    rewrite_npz(path, change)
                    with self.assertRaisesRegex(ValueError, expected):
                        self.verify_cell(cell)
            path.write_bytes(self.packets[0])
            update(cell / 'episode.json', lambda episode: episode['raw_rollout'].update(policy_seed=1))
            with self.assertRaisesRegex(ValueError, 'Policy seed differs'):
                self.verify_cell(cell)

    def test_exact_hidden_tree_and_damaged_raw_input(self):
        cell = self.fixture()
        chunk = cell / 'probe' / probe.query_path(0)
        extra = chunk.parent / 'query-000002'
        extra.mkdir()
        with self.assertRaisesRegex(ValueError, 'unexpected.*query-000002'):
            self.verify_cell(cell)
        extra.rmdir()
        stale = chunk / '.partial-write'
        stale.write_bytes(b'truncated')
        with self.assertRaisesRegex(ValueError, 'unexpected.*partial-write'):
            self.verify_cell(cell)
        stale.unlink()
        relative = f'rollout_cam_{RAW.CAMERAS[0]}_success.mp4'
        (cell / relative).unlink()
        with self.assertRaisesRegex(ValueError, 'missing.*cam_head'):
            self.verify_cell(cell)

    def test_two_production_grids_seal_then_rsync_both_legs(self):
        for round_name in probe.ROUNDS:
            for task, selector, layout in probe.GRID:
                probe_cell(self.source, task, selector, layout, self.video, self.packets, round_name=round_name)
        round03 = RAW.round_tree(self.source, ROUND_03)
        extra = round03 / 'build_tower' / 'selector0' / 'layout55'
        extra.mkdir()
        with self.assertRaisesRegex(ValueError, 'unexpected.*layout55'):
            probe.seal_round(self.source, ROUND_03, 4)
        self.assertFalse((round03 / RAW.INTEGRITY).exists())
        extra.rmdir()
        with patch.object(RAW, 'inspect_video', return_value=7):
            seals = {round_name: probe.seal_round(self.source, round_name, 4) for round_name in probe.ROUNDS}
        digest03 = seals[ROUND_03]['seal']
        self.assertNotEqual(digest03, seals[ROUND_04]['seal'])
        self.assertEqual(seals[ROUND_03]['totals']['episodes'], 1020)
        self.assertEqual(seals[ROUND_03]['totals']['queries'], 1020)
        self.assertEqual(seals[ROUND_03]['totals']['files'], 9180)
        inv03, _, _ = probe.read_seal(round03, ROUND_03)
        inv04, _, _ = probe.read_seal(RAW.round_tree(self.source, ROUND_04), ROUND_04)
        self.assertFalse({row['policy_seed'] for row in inv03['episodes']} & {row['policy_seed'] for row in inv04['episodes']})
        self.assertEqual(probe.seal_round(self.source, ROUND_03, 4)['seal'], digest03)
        with self.assertRaisesRegex(ValueError, 'unsupported probe seal'):
            probe.verify_round(round03, ROUND_04, None, 4)
        with self.assertRaisesRegex(ValueError, 'differs from source'):
            probe.verify_round(round03, ROUND_03, '0' * 64, 4)

        # Use actual rsync and stream the actual remote-verifier program to a fake SSH transport.
        bin_dir = self.base / 'bin'
        bin_dir.mkdir()
        fake_ssh = bin_dir / 'ssh'
        fake_ssh.write_text('''#!/bin/sh
while [ "$#" -gt 0 ]; do
    case "$1" in -o|-p|-l) shift 2;; *) break;; esac
done
case "$1" in user@fake|fake) shift;; *) exit 99;; esac
exec sh -c "$*"
''')
        fake_ssh.chmod(0o700)
        env = os.environ | {'PATH': f'{bin_dir}:{os.environ["PATH"]}'}
        for round_name in probe.ROUNDS:
            arguments = ['sync-round', '--round', round_name, '--source-root', self.source,
                         '--local-root', self.local, '--a100-root', self.a100, '--slurm-host', 'user@fake',
                         '--a100-host', 'user@fake']
            if round_name == ROUND_03:
                victim = round03 / 'build_tower/selector0/layout0/probe/hidden/query-000000/arrays.npz'
                original = victim.read_bytes()
                info = victim.stat()
                victim.write_bytes(b'X' * len(original))
                os.utime(victim, ns=(info.st_atime_ns, info.st_mtime_ns))
                self.assertIn('SHA-256 or size differs', self.cli(*arguments, env=env, ok=False))
                self.assertTrue(RAW.staging_tree(self.local, ROUND_03).exists())
                self.assertFalse(RAW.round_tree(self.local, ROUND_03).exists())
                self.assertFalse(self.a100.exists())
                victim.write_bytes(original)
                os.utime(victim, ns=(info.st_atime_ns, info.st_mtime_ns))
                arguments.append('--checksum')
            result = self.cli(*arguments, env=env)
            self.assertEqual(result['seal'], seals[round_name]['seal'])
        self.assertEqual(self.cli(*arguments, '--source', 'local', env=env)['seal'], seals[ROUND_04]['seal'])
        claim_root = self.source.parent / 'conflicting-claim'
        self.assertEqual(probe.prepare_destination(claim_root, ROUND_03, digest03, 4)['state'], 'incoming')
        with self.assertRaisesRegex(ValueError, 'another seal already owns this round'):
            probe.prepare_destination(claim_root, ROUND_03, '0' * 64, 4)
        for root in (self.local, self.a100):
            self.assertFalse(any(RAW.staging_tree(root, round_name).exists() for round_name in probe.ROUNDS))
        victim = RAW.round_tree(self.a100, ROUND_04) / 'build_tower/selector0/layout0/probe/hidden/query-000000/arrays.npz'
        victim.write_bytes(b'broken bytes')
        self.assertIn('SHA-256 or size differs', self.cli(*arguments, env=env, ok=False))


if __name__ == '__main__':
    unittest.main()
