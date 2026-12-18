"""Run a V4 paired cell on an allocated GPU, keeping each arm isolated."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

from live import ROOT, MODES, ARMS
from adaptive_farm import STAGE
from prepare import write_json

import numpy as np
import probe_rollout as farm


def load_cell(args):
    plan = json.loads(args.plan.read_text())
    cells = plan[args.split]
    if not 0 <= args.index < len(cells):
        raise ValueError('Requested index is outside the frozen plan')
    cell = cells[args.index]
    old_modes = ('replay','branch50','branch25','branch10')
    live_modes = ('q50','q25','clock-budget','adaptive') if 'clock_schedule' in cell else ('q50','q25','adaptive')
    modes = args.modes or (old_modes if 'branch_step' in cell else live_modes)
    allowed = old_modes if 'branch_step' in cell else live_modes
    if len(set(modes)) != len(modes) or any(mode not in allowed for mode in modes):
        raise ValueError(f'Use unique paired arms from {allowed}')
    if args.repeat not in (0, 1):
        raise ValueError('This campaign defines two paired policy seeds')
    return cell, modes


def verify(path, cell, mode, raw=None):
    packet = json.loads((path / 'probe/adaptive-v4.json').read_text())
    ep = json.loads((path / 'episode.json').read_text())
    if packet['mode'] != mode or packet['steps'] != ep['steps'] or packet['real_verdict'] not in ('pass','fail'):
        raise ValueError(f'Incomplete V4 arm {path}')
    with np.load(path / 'traj.npz', allow_pickle=False) as z:
        issued = np.column_stack([z[f'action_{k}'] for k in ARMS])
    if len(issued) != packet['steps']:
        raise ValueError(f'Executed actions do not match final clock {path}')
    if 'branch_step' in cell:
        anchor = packet['anchor']
        if raw is None or anchor is None or anchor['step'] != cell['branch_step']:
            raise ValueError(f'Missing archived comparison at the fork {path}')
        with np.load(raw / cell['archive'] / 'traj.npz', allow_pickle=False) as z:
            prior = np.column_stack([z[f'action_{k}'] for k in ARMS])
        start = min(packet['first_new_query_step'], len(prior))
        if not np.array_equal(issued[:start], prior[:start]):
            raise ValueError(f'Logged shared prefix drifted {path}')
    if mode == 'replay':
        return packet
    rows = [json.loads(line) for line in (path / 'probe/alignment.jsonl').read_text().splitlines()]
    step = packet['first_new_query_step']
    for index, row in enumerate(rows):
        end = row['executed_end_step']
        if (row['query_idx'] != index or row['executed_start_step'] != step or row['control_step'] != step or
                not 0 < end-step <= row['selected_prefix'] <= 50 or
                not row['request_monotonic_ns'] <= row['response_monotonic_ns'] <= row['score_start_monotonic_ns'] <=
                row['score_ready_monotonic_ns'] <= row['first_command_monotonic_ns']):
            raise ValueError(f'Unaligned V4 action interval {path} query {index}')
        with np.load(path / 'probe' / row['probe_chunk'] / 'arrays.npz', allow_pickle=False) as payload:
            if not np.array_equal(issued[step:end], payload['predicted_actions'][:end-step]):
                raise ValueError(f'Executed actions diverge from plan {path} query {index}')
        step = end
    if step != packet['steps']:
        raise ValueError(f'Arm ended between logged queries {path}')
    return packet | {'queries': len(rows)}


def run(args, cell, modes):
    import os
    import signal

    selector = args.gpu or os.environ.get('CUDA_VISIBLE_DEVICES')
    if not selector or ',' in selector:
        raise ValueError('Use --gpu or CUDA_VISIBLE_DEVICES to select exactly one GPU')
    uuid = subprocess.check_output(['nvidia-smi', '-i', selector, '--query-gpu=uuid',
                                    '--format=csv,noheader'], text=True).strip()
    if not uuid.startswith('GPU-') or '\n' in uuid:
        raise RuntimeError('The selected GPU is not available')
    version = subprocess.check_output([args.sim_python, '-B', '-c',
                    'from importlib.metadata import version; print(version("isaacsim"))'], text=True).strip()
    if '.'.join(version.split('.')[:2]) != cell['sim_version']:
        raise ValueError(f"Task requires Isaac Sim {cell['sim_version']}, launcher has {version}")
    environment = dict(os.environ)
    for key in ('RD_MEDIA_ROOT', 'RD_FARM_FORCE_RERUN', 'RD_ADAPTIVE_V4_INSIDE_LEGACY'):
        environment.pop(key, None)
    environment.update(RAW_SIM_ROOT=str(args.suite), RD_ROOT=str(args.repo), RD_PROBE_STAGE=str(STAGE),
                       RD_PROBE_LEGACY_DRIVER=str(args.legacy_driver), RD_V4_ONSET=str(args.onset),
                       RD_V4_INTERVAL=str(args.interval), RD_V4_RAW=str(args.raw), RD_USE_INFER='0',
                       RD_OBS_SHRINK='1', RD_FARM_RECORD='0', RD_OUT_TASK_TAG='', RD_FARM_MAX_UPTIME_S='0',
                       RD_FARM_MAX_GPU_MB='0', CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=uuid)
    if cell['task'] == 'make_kong':
        environment['RD_PROBE_DEFER_MAHJONG_IK'] = '1'
    else:
        environment.pop('RD_PROBE_DEFER_MAHJONG_IK', None)
    if cell['sim_version'] == '5.1':
        environment['RD_PROBE_WORKSTATION'] = '1'
    relative = Path(cell['task']) / f"selector{cell['selector']}" / f"layout{cell['layout']}"
    casekey = Path(args.split) / cell['round'] / f"r{args.repeat}" / relative
    workroot, logs = args.out / '_attempts', args.out / 'logs' / casekey
    workroot.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    process = None
    seed = (cell['policy_seed'] + args.repeat*104729) % (2**32)
    with farm.lock(logs / 'pair.lock'):
        work = Path(tempfile.mkdtemp(prefix='v4-pair-', dir=workroot))
        sim_state = work / 'sim'
        sim_state.mkdir()
        completed = {}
        try:
            for mode in modes:
                destination = args.out / casekey / mode
                if destination.exists():
                    completed[mode] = verify(destination, cell, mode, args.raw)
                    continue
                if process is None:
                    process = farm.start_policy(args, cell['task'], work, logs / 'policy.log', environment)
                    port = farm.policy_port(process, work, args.policy_timeout)
                attempt = work / mode
                attempt.mkdir()
                spec = {'task':cell['task'],'selector':cell['selector'],'layout':cell['layout'],'round':cell['round'],
                        'policy_seed':seed,'dataset':f'adaptive-v4-{mode}','mode':mode,
                        'probe_path':str(attempt / relative / 'probe')}
                if 'branch_step' in cell:
                    spec['branch_case'] = cell
                if 'soft_thresholds' in cell:
                    spec['soft_thresholds'] = cell['soft_thresholds']
                if mode == 'clock-budget':
                    spec['clock_schedule'] = cell['clock_schedule']
                base = work / 'episode-probe.json'
                write_json(base, spec)
                (work / 'episode-seed').write_text(f'{seed}\n')
                env = environment | {'RD_PROBE_EPISODE': str(base), 'ROBODOJO_RUN_ID': f'v4_{mode}_{seed}',
                                     'ROBODOJO_EVAL_ROOT': str(attempt / '.robodojo-eval')}
                command = ['bash', Path(__file__).with_name('run_sim.sh'), args.sim_python, sim_state,
                           Path(__file__).with_name('live.py'), '--task', cell['task'], '--selector', str(cell['selector']),
                           '--layouts', str(cell['layout']), '--server', str(port), '--headless', '--enable_cameras',
                           '--out', attempt, '--objstate', '--objstate-every', '1', '--objstate-particles-every', '1']
                with (logs / f'{mode}.log').open('ab') as handle:
                    subprocess.run(command, cwd=args.suite, env=env, stdout=handle, stderr=subprocess.STDOUT,
                                   timeout=args.cell_timeout, check=True)
                captured = attempt / relative
                completed[mode] = verify(captured, cell, mode, args.raw)
                destination.parent.mkdir(parents=True, exist_ok=True)
                captured.rename(destination)
                print(f'Verified {mode}: {destination}', flush=True)
            write_json(logs / 'pair.json', {'cell': cell, 'repeat':args.repeat, 'policy_seed':seed, 'arms':completed})
        finally:
            if process is not None and process.poll() is None:
                process.send_signal(signal.SIGTERM)
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
        shutil.rmtree(work)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('plan','raw','suite','data','repo','legacy-driver','sim-python','policy-python','out'):
        p.add_argument(f'--{name}', type=lambda s: Path(s).resolve(), required=name=='plan')
    p.add_argument('--onset', type=lambda s: Path(s).resolve(), default=ROOT/'v4/release')
    p.add_argument('--interval', type=lambda s: Path(s).resolve(), default=ROOT/'v3/release')
    p.add_argument('--index', type=int, required=True)
    p.add_argument('--split', choices=('canary','development','full_development','full_validation'), default='canary')
    p.add_argument('--repeat', type=int, default=0)
    p.add_argument('--gpu')
    p.add_argument('--modes', choices=MODES, nargs='+')
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--pi05-memory-fraction', type=float, default=.35)
    p.add_argument('--policy-timeout', type=int, default=480)
    p.add_argument('--cell-timeout', type=int, default=2400)
    args = p.parse_args()
    cell, modes = load_cell(args)
    if args.dry_run:
        print(json.dumps({'cell':cell,'modes':modes,'repeat':args.repeat}, indent=2))
        return
    for name in ('raw','suite','data','repo','legacy_driver','sim_python','policy_python','out'):
        if getattr(args, name) is None:
            p.error(f'--{name.replace("_", "-")} is required for live execution')
    run(args, cell, modes)


if __name__ == '__main__':
    main()
