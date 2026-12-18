import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import raw_sync as raw


SCRIPT = Path(raw.__file__).resolve()
ROUND = 'round-01'
WORKSPACE = SCRIPT.parent


def make_cell(root, task, selector, layout, seed, video, round_name=ROUND):
    cell = raw.round_tree(root, round_name) / raw.cell_path(task, selector, layout)
    cell.mkdir(parents=True)
    kong = task == 'make_kong'
    steps = 3
    passed = seed % 2 == 0
    identity = {'task': task, 'selector': selector, 'layout': layout}
    episode = {
        **identity, 'success': True, 'episode_end': True, 'steps': steps,
        'score_curve': [], 'final_score': None, 'wall_s': 0.1, 'server_port': 6410,
        'raw_rollout': {'dataset': root.name, 'round': round_name,
                        'episode_id': f'{round_name}/{raw.cell_path(task, selector, layout)}',
                        'policy': 'pi05', 'policy_checkpoint': 'RoboDojo-sim-arx_x5-joint-0/59999',
                        'takeover': False, 'policy_seed': seed},
        'real_verdict': {'verdict': 'pass' if passed else 'fail', 'take_action_cnt': steps,
                         'source': 'env.reward_manager.get_reward(final_check=True)[0]',
                         'pass_threshold': 0.999, 'reward': float(passed)},
    }
    (cell / 'episode.json').write_bytes(raw.json_bytes(episode))
    trajectory = {}
    names = ['left_arm_joint_state', 'right_arm_joint_state', 'left_ee_joint_state', 'right_ee_joint_state']
    for name in names[:2]:
        trajectory[f'action_{name}'] = np.zeros((steps, 6))
        trajectory[f'state_{name}'] = np.zeros((steps, 6))
        trajectory[f'ee_{name}'] = np.zeros((steps, 7))
    for name in names[2:]:
        trajectory[f'action_{name}'] = np.zeros((steps, 1))
    np.savez_compressed(cell / 'traj.npz', **trajectory)
    robot_names = names[:2] + (['support_arm0_joint_state'] if kong else [])
    arm_width = 7 if kong else 6
    arms = np.zeros((steps, len(robot_names), arm_width), np.float32)
    if kong:
        arms[:, :2, 6] = np.nan
    rigid = {'build_tower': 8, 'fold_clothes': 0, 'make_kong': 22,
             'pour_liquid_into_cup': 2, 'put_bottles_into_dustbin': 4, 'stack_bowls': 3}[task]
    state = {
        'meta': json.dumps({**identity, 'quat_convention': 'wxyz', 'n_steps': steps, 'record_every': 1,
                            'particle_every': 1, 'replay_traj': None, 'objstate_steps': None, 'robot_keys': names}),
        'step_idx': np.arange(1, steps + 1), 'rigid_names': json.dumps(list(map(str, range(rigid)))),
        'rigid_inst_names': json.dumps(list(map(str, range(rigid)))), 'art_names': '[]', 'art_inst_names': '[]',
        'art_max_dof': 0, 'robot_names': json.dumps(robot_names), 'robot_arm_width': arm_width,
        'robot_grip_width': 2, 'appearance': '{}', 'garment_names': '[]', 'fluid_names': '[]',
        'rigid_pos': np.zeros((steps, rigid, 3)), 'rigid_quat': np.zeros((steps, rigid, 4)),
        'rigid_linvel': np.zeros((steps, rigid, 3)), 'rigid_angvel': np.zeros((steps, rigid, 3)),
        'robot_arm_pos': arms, 'robot_arm_vel': arms,
        'robot_grip_pos': np.zeros((steps, len(robot_names), 2)),
        'robot_grip_vel': np.zeros((steps, len(robot_names), 2)),
    }
    if kong:
        for name in ('task_support_qlen', 'task_support_qtimes', 'task_support_checked'):
            state[name] = np.zeros((steps,), int)
    if task == 'fold_clothes':
        state.update(garment_names='["shirt"]', garment_root=np.zeros((steps, 1, 7)),
                     garment_0_points=np.zeros((steps, 10, 3)))
    if task == 'pour_liquid_into_cup':
        state.update(fluid_names='["water"]', fluid_step_idx=state['step_idx'],
                     fluid_0_particles=np.zeros((steps, 10, 3)))
    np.savez_compressed(cell / 'objstate.npz', **state)
    for camera in raw.CAMERAS:
        os.link(video, cell / f'rollout_cam_{camera}_success.mp4')
    return cell


def update(path, change):
    episode = json.loads(path.read_bytes())
    change(episode)
    path.write_bytes(raw.json_bytes(episode))


def command(*args, env=None, ok=True):
    result = subprocess.run([sys.executable, str(SCRIPT), *map(str, args)],
                            env=env, capture_output=True, text=True, timeout=120)
    if ok and result.returncode:
        raise RuntimeError(result.stderr)
    return json.loads(result.stdout) if ok else result


class TestRawSync(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=WORKSPACE, prefix='.test-')
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.source = self.base / 'source'
        self.local = self.base / 'local'
        self.a100 = self.base / 'a100'
        self.video = self.base / 'fixture.mp4'
        subprocess.run([raw.tool('ffmpeg'), '-nostdin', '-v', 'error', '-f', 'lavfi', '-i',
                        'color=blue:size=640x480:rate=25', '-frames:v', '7', '-c:v', 'libx264',
                        '-threads', '1', str(self.video)], check=True, timeout=30)

    def test_real_full_decode_semantics_and_cache(self):
        task = 'make_kong'
        cell = make_cell(self.source, task, 0, 0, 1, self.video)
        args = ['verify-cell', '--cell', cell, '--task', task, '--selector', 0, '--layout', 0, '--round', ROUND]
        receipt = self.base / 'receipt.json'
        evidence = command(*args, '--receipt', receipt)
        self.assertEqual(evidence['verdict'], 'fail')
        self.assertTrue(evidence['simulator_success'])
        self.assertEqual(evidence['frames'], 7)
        self.assertEqual(evidence['steps'], 3)
        self.assertEqual(evidence, json.loads(receipt.read_text()))
        with patch.object(raw, 'inspect_video', side_effect=AssertionError('receipt should prevent decoding')):
            self.assertEqual(raw.inspect_cell(cell, ROUND, task, 0, 0, evidence), (evidence, True))
        episode_path = cell / 'episode.json'
        update(episode_path, lambda episode: episode.__setitem__('episode_end', False))
        self.assertIn('terminal episode', command(*args, ok=False).stderr)
        update(episode_path, lambda episode: episode.__setitem__('episode_end', True))
        update(episode_path, lambda episode: episode['raw_rollout'].__setitem__('takeover', True))
        self.assertIn('takeover=false', command(*args, ok=False).stderr)
        update(episode_path, lambda episode: episode['raw_rollout'].__setitem__('takeover', False))
        stale = cell / 'rollout_cam_head_fail.mp4'
        os.link(self.video, stale)
        self.assertIn('unexpected', command(*args, ok=False).stderr)
        stale.unlink()
        mp4 = cell / 'rollout_cam_head_success.mp4'
        mp4.unlink()
        mp4.write_bytes(self.video.read_bytes()[:500])
        self.assertNotEqual(command(*args, ok=False).returncode, 0)
        mp4.unlink()
        os.link(self.video, mp4)
        with np.load(cell / 'traj.npz') as bundle:
            arrays = {name: bundle[name] for name in bundle.files}
        arrays['action_right_arm_joint_state'][0, 0] = np.nan
        np.savez_compressed(cell / 'traj.npz', **arrays)
        self.assertIn('Invalid trajectory array', command(*args, ok=False).stderr)

    def test_failure_then_seal_exact_round_and_sync_both_legs(self):
        layout_counts = sum(raw.TASKS.values())
        seed = 0
        for task, layouts in raw.TASKS.items():
            for selector in range(3):
                for layout in range(layouts):
                    seed += 1
                    make_cell(self.source, task, selector, layout, seed, self.video)
        raw_tree = raw.round_tree(self.source, ROUND)
        extra = raw_tree / 'build_tower' / 'selector0' / 'layout55'
        extra.mkdir()
        with self.assertRaisesRegex(ValueError, 'unexpected.*layout55'):
            raw.seal_round(self.source, ROUND, 4)
        extra.rmdir()
        # The separate test above exercises real video decoding. Use known byte-identical
        # video fixtures here to exercise all 1020 cell and 6120 file paths cheaply.
        with patch.object(raw, 'inspect_video', return_value=7) as decode:
            result = raw.seal_round(self.source, ROUND, 4)
        self.assertEqual(decode.call_count, 3 * layout_counts * 3)
        self.assertEqual(result['totals']['episodes'], layout_counts * 3)
        self.assertEqual(result['totals']['files'], layout_counts * 18)
        self.assertEqual(result['totals']['pass'], 510)
        self.assertEqual(result['totals']['fail'], 510)
        self.assertEqual(raw.seal_round(self.source, ROUND, 4)['seal'], result['seal'])
        seal = result['seal']

        # A fake SSH transport uses real rsync and the real Python receiver against
        # isolated local directories. No remote host is contacted.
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
        env = {**os.environ, 'PATH': f'{bin_dir}:{os.environ["PATH"]}'}
        arguments = ['sync-round', '--round', ROUND, '--source-root', self.source,
                     '--local-root', self.local, '--a100-root', self.a100, '--slurm-host', 'user@fake',
                     '--a100-host', 'user@fake']
        delivered = command(*arguments, env=env)
        self.assertEqual(delivered['seal'], seal)
        self.assertEqual(command(*arguments, env=env)['seal'], seal)
        fresh_a100 = self.base / 'a100-local-source'
        self.assertEqual(command(*arguments, '--source', 'local', '--a100-root', fresh_a100, env=env)['seal'], seal)
        incoming_root = self.base / 'conflict'
        self.assertEqual(raw.prepare_destination(incoming_root, ROUND, seal, 4)['state'], 'incoming')
        with self.assertRaisesRegex(ValueError, 'another seal already owns this round'):
            raw.prepare_destination(incoming_root, ROUND, '0' * 64, 4)
        for root in (self.local, self.a100, fresh_a100):
            self.assertFalse(raw.staging_tree(root, ROUND).exists())
            self.assertEqual(raw.verify_round(raw.round_tree(root, ROUND), ROUND, seal, 4)['seal'], seal)
        victim = raw.round_tree(self.a100, ROUND) / 'build_tower/selector0/layout0/traj.npz'
        victim.write_bytes(b'broken bytes')
        error = command(*arguments, env=env, ok=False)
        self.assertNotEqual(error.returncode, 0)
        self.assertIn('SHA-256 or size differs', error.stderr)
        self.assertFalse(raw.staging_tree(self.a100, ROUND).exists())


if __name__ == '__main__':
    unittest.main()
