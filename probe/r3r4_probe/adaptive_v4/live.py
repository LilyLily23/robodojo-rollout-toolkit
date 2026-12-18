"""V4 readout and execution prefixes in the aligned RoboDojo farm."""

from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import monotonic_ns

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'v4')]
from adaptive_farm import AdaptiveAlignment, RolloutAlignment, adaptive_source, launch
from onset_stream import Detector
from prepare import write_json

ARMS = ('left_arm_joint_state', 'left_ee_joint_state', 'right_arm_joint_state', 'right_ee_joint_state')
SLOTS = (slice(0, 6), slice(6, 7), slice(7, 13), slice(13, 14))
SOFT = (.45, .55)
MODES = ('q50', 'q25', 'q10', 'adaptive', 'clock-budget', 'branch50', 'branch25', 'branch10', 'replay')
FLAG = 'RD_ADAPTIVE_V4_INSIDE_LEGACY'


def actions(matrix):
    return [dict(zip(ARMS, (row[s].tolist() for s in SLOTS), strict=True)) for row in matrix]


class Schedule:
    def __init__(self, mode, low=SOFT[0], high=SOFT[1], schedule=(50,)):
        if mode not in MODES or not 0 <= low < high <= 1:
            raise ValueError('Invalid V4 cadence')
        if not schedule or any(type(x) is not int or not 1 <= x <= 50 for x in schedule):
            raise ValueError('Invalid fixed schedule')
        self.mode, self.low, self.high = mode, low, high
        self.schedule = tuple(schedule)

    def prefix(self, reading, query_idx):
        if self.mode == 'clock-budget':
            return self.schedule[query_idx % len(self.schedule)], 'fixed_budget'
        if self.mode in ('q50', 'q25', 'q10'):
            return int(self.mode[1:]), 'fixed'
        if self.mode.startswith('branch'):
            return 50, 'paired_suffix'
        if reading['alarm']:
            return 50, 'hard_shadow'
        raw = reading['onset_score']
        length = 10 if raw > self.high else 25 if raw > self.low else 50
        return length, 'v4_soft' if length < 50 else 'default'


class Live(AdaptiveAlignment):
    def __init__(self, metadata, root, interval, mode, raw=None):
        RolloutAlignment.__init__(self, metadata)
        self.mode = mode
        self.cadence = Schedule(mode, *self.metadata.get('soft_thresholds', SOFT), self.metadata.get('clock_schedule', (50,)))
        self.detector = Detector(root, interval, self.metadata['task'])
        self.probe_hash = sha256((root / 'frozen-onset.json').read_bytes()).hexdigest()
        self.branch_t = self.resume = 0
        self.seed_reference = None
        self.would_stop = None
        self.first_short = None
        if mode.startswith('branch') or mode == 'replay':
            if raw is None:
                raise ValueError('Archived branch requires the r3/r4 raw root')
            case = self.metadata['branch_case']
            source = raw / case['archive']
            index = [json.loads(line) for line in (source / 'probe' / 'alignment.jsonl').read_text().splitlines()]
            if tuple(index[0][k] for k in ('round','task','selector','layout')) != tuple(self.metadata[k] for k in ('round','task','selector','layout')):
                raise ValueError('Archived branch identity disagrees')
            self.branch_t, j = case['branch_step'], case['source_query']
            if index[j]['control_step'] != self.branch_t:
                raise ValueError('Archived branch control step disagrees')
            self.recorded_clock = [x['control_step'] for x in index]
            with np.load(source / 'traj.npz', allow_pickle=False) as c:
                self.recorded = np.column_stack([c['action_' + k] for k in ARMS])
            with np.load(source / 'objstate.npz', allow_pickle=False) as s:
                matches = np.flatnonzero(s['step_idx'] == self.branch_t)
                if len(matches) != 1:
                    raise ValueError('Archived state missing at branch step')
                k = matches[0]
                self.robot_names = json.loads(str(s['robot_names']))
                self.reference_q = np.asarray(s['robot_arm_pos'][k])
                self.reference_rigid = np.asarray(s['rigid_pos'][k])
                self.rigid_names = json.loads(str(s['rigid_names']))
            for r in index[:j+1]:
                packet = source / 'probe' / r['probe_chunk'] / 'arrays.npz'
                self.seed_reference = self.detector.score(packet, r['control_step'])
            with np.load(packet, allow_pickle=False) as c:
                self.shared_plan = c['predicted_actions'].copy()
            if self.shared_plan.shape != (50, 14):
                raise ValueError('Invalid archived first plan')
            n = min(50, len(self.recorded) - self.branch_t)
            if n < 1 or not np.array_equal(self.shared_plan[:n], self.recorded[self.branch_t:self.branch_t+n]):
                raise ValueError('Initial branch plan differs from the recorded executed prefix')
            self.resume = len(self.recorded) if mode == 'replay' else self.branch_t + int(mode[6:])
            if mode in ('branch10','branch25'):
                self.first_short = self.branch_t
            self.reference_delta = None

    def preplanned(self, step):
        if not self.resume or step >= self.resume:
            return None
        if step == self.branch_t:
            self.check_anchor()
        if self.mode == 'replay' or step < self.branch_t:
            next_steps = [s for s in self.recorded_clock if s > step]
            end = min(next_steps[0] if next_steps else len(self.recorded), self.resume)
            return actions(self.recorded[step:end])
        return actions(self.shared_plan[step-self.branch_t:self.resume-self.branch_t])

    def check_anchor(self):
        # This is an independent replay-from-reset arm. Check archived objstate
        # readback before any branch-specific action is issued.
        manager = self.env.robot_manager
        robots = {manager.process_name(r.arm_name):r for r in manager.robot_list if getattr(r, 'robot_type', None) == 'arm'}
        errors = []
        for j, name in enumerate(self.robot_names):
            expected = self.reference_q[j][np.isfinite(self.reference_q[j])]
            actual = np.asarray(manager.get_joint(robots[name])[0], dtype=float).reshape(-1)
            if len(actual) != len(expected):
                raise ValueError('Archived and replay robots have incompatible dimensions')
            errors.extend(np.abs(actual - expected))
        joint_max = float(max(errors, default=0.))
        from objstate import build_index
        index = build_index(self.env.scene_manager, 0)
        bodies = {name: obj for name, _, obj in index['rigid'] + index['dynamic']}
        actual = []
        for name in self.rigid_names:
            position, _ = bodies[name].get_world_pose()
            if hasattr(position, 'detach'):
                position = position.detach().cpu().numpy()
            actual.append(np.asarray(position, dtype=float).reshape(3))
        rigid_max = float(np.max(np.abs(np.asarray(actual) - self.reference_rigid), initial=0)) if actual else 0.
        if not np.isfinite([joint_max, rigid_max]).all():
            raise ValueError('Nonfinite archived-state readback')
        self.reference_delta = {'step': self.branch_t, 'joint_max_rad': joint_max, 'rigid_max_m': rigid_max}
        print('V4_BRANCH_ANCHOR', json.dumps(self.reference_delta), flush=True)

    def aligned_query(self, client, query_idx, **kwargs):
        proposal = RolloutAlignment.query(self, client, query_idx, **kwargs)
        row = self.pending
        t = row['control_step']
        started = monotonic_ns()
        reading = self.detector.score(self.probe_path / row['probe_chunk'] / 'arrays.npz', t)
        ready = monotonic_ns()
        if len(proposal) != 50:
            raise ValueError('Expected the native 50-step policy plan')
        length, reason = self.cadence.prefix(reading, query_idx)
        if self.mode in ('branch10','branch25') and t < self.branch_t + 50:
            length, reason = self.branch_t + 50 - t, 'synchronise_at_original_boundary'
        prior_soft = bool(self.rows and self.rows[-1]['prefix_reason'] == 'v4_soft')
        prior_soft |= self.mode in ('branch10','branch25') and t == self.resume
        if reading['alarm'] and self.would_stop is None:
            self.would_stop = {'control_step': t, 'query_idx': query_idx, 'after_shortening': prior_soft,
                               'onset_alarm': reading['onset_alarm'], 'interval_alarm': reading['interval_alarm']}
        if reason == 'v4_soft' and self.first_short is None and self.would_stop is None:
            self.first_short = t
        row.update(reading, selected_prefix=length, prefix_reason=reason, after_shortening=prior_soft,
                   score_start_monotonic_ns=started, score_ready_monotonic_ns=ready, probe_sha256=self.probe_hash)
        return proposal[:length]

    def issue(self, step):
        if self.pending is not None:
            super().issue(step)

    def finish_query(self, step):
        if self.pending is None:
            self.observation = None
            return
        row = self.pending
        start = row['control_step']
        earlier = self.rows[-1]['executed_end_step'] if self.rows else self.resume
        if (int(self.env.take_action_cnt[0]) != step or start != earlier or
                not 0 < step - start <= row['selected_prefix'] or 'first_command_monotonic_ns' not in row):
            raise RuntimeError('Invalid V4 execution interval')
        row.update(executed_start_step=start, executed_end_step=step)
        self.rows.append(row)
        self.pending = None

    def commit(self, episode, media_dir):
        if self.mode == 'replay':
            if episode['steps'] != len(self.recorded) or self.reference_delta is None:
                raise RuntimeError('Recorded replay was truncated before its physical endpoint')
            self.probe_path.mkdir(parents=True, exist_ok=True)
            self.committed = True
        else:
            super().commit(episode, media_dir)
        write_json(self.probe_path / 'adaptive-v4.json', {
            'mode': self.mode, 'branch_step': self.branch_t, 'first_new_query_step': self.resume,
            'shared_initial_reading': self.seed_reference, 'anchor': getattr(self, 'reference_delta', None),
            'first_would_stop': self.would_stop, 'first_short_after': self.first_short, 'probe_sha256': self.probe_hash,
            'real_verdict': episode['real_verdict']['verdict'], 'steps': episode['steps']})


def instrument(driver):
    src = adaptive_source(driver)
    originals = {
        '            if replay_acts is not None:\n                if step >= len(replay_acts):\n':
            '            _prefix = _probe.preplanned(step)\n            if _prefix is not None:\n                actions = _prefix\n            elif _probe.mode == "replay":\n                break\n            elif replay_acts is not None:\n                if step >= len(replay_acts):\n',
        '_probe.query(mc, query_idx': '_probe.aligned_query(mc, query_idx',
        '            query_idx += 1\n            for action in actions:\n':
            '            if _prefix is None:\n                query_idx += 1\n            for action in actions:\n',
    }
    for anchor, replacement in originals.items():
        needed = 2 if anchor.startswith('_probe.') else 1
        if src.count(anchor) != needed:
            raise ValueError(f'Unsupported V4 driver anchor: {anchor!r}')
        src = src.replace(anchor, replacement)
    return src


def run():
    import torch
    torch.set_num_threads(1)
    driver = Path(os.environ['RD_PROBE_LEGACY_DRIVER']).resolve(strict=True)
    specification = Path(os.environ['RD_PROBE_EPISODE']).resolve(strict=True)
    model = Path(os.environ['RD_V4_ONSET']).resolve(strict=True)
    interval = Path(os.environ['RD_V4_INTERVAL']).resolve(strict=True)
    case = json.loads(specification.read_text())
    raw = Path(os.environ['RD_V4_RAW']) if 'RD_V4_RAW' in os.environ else None
    hook = Live(specification, model, interval, case['mode'], raw)
    code = compile(instrument(driver), str(driver), 'exec')
    exec(code, {'__name__': '__main__', '__file__': str(driver), '__package__': None, '_probe': hook})
    if not hook.committed:
        raise RuntimeError('Simulator closed before publishing a V4 experiment result')


if __name__ == '__main__':
    if os.environ.get(FLAG) == '1':
        run()
    else:
        launch(Path(__file__).resolve(), run, FLAG)
