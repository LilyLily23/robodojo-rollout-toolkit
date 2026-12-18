#!/usr/bin/env python3
"""Copy verified, atomically committed cells into each receiver's round staging tree."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shlex
import subprocess
import sys
from threading import Lock


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'verify'))
from probe_verify import ROUNDS, SEED_TASKS, SOURCE_ROOT, raw


SLURM_HOST = 'hehexie@112.49.20.163'
A100_HOST = 'root@113.56.214.18'


PREPARE_A100 = '''
import fcntl, os, sys
from pathlib import Path
root, lock, stage, final = map(Path,sys.argv[1:])
assert root.resolve(strict=True) == root
assert lock.resolve() == lock and stage.resolve() == stage and final.resolve() == final
lock.parent.mkdir(parents=True, exist_ok=True)
with lock.open('a') as handle:
    fcntl.flock(handle, fcntl.LOCK_EX)
    if os.path.lexists(final):
        print('published')
    else:
        stage.mkdir(parents=True, exist_ok=True)
        assert stage.resolve(strict=True) == stage and stage.is_dir()
        print('staging')
'''


def prestage(round_name):
    local_final = raw.round_tree(raw.LOCAL_DELIVERY, round_name)
    local_stage = raw.staging_tree(raw.LOCAL_DELIVERY, round_name)
    source = raw.round_tree(SOURCE_ROOT, round_name)
    a100_lock = raw.round_lock(raw.A100_DELIVERY, round_name)
    a100_final = raw.round_tree(raw.A100_DELIVERY, round_name)
    a100_stage = raw.staging_tree(raw.A100_DELIVERY, round_name)
    raw.real_directory(raw.LOCAL_DELIVERY)
    status = SOURCE_ROOT / 'tools/capture-v3/launcher/status.py'
    command = shlex.join(['python3', '-Bu', str(status), str(SOURCE_ROOT)])
    available = raw.json_read(subprocess.check_output([*raw.ssh_options(65301), SLURM_HOST, command], timeout=30))
    counts = {task: available['rounds'][round_name][task].get('complete', 0) for task in SEED_TASKS}
    tasks = sorted((task for task in SEED_TASKS if counts[task]), key=counts.get)
    if not tasks:
        return
    with raw.locked(raw.round_lock(raw.LOCAL_DELIVERY, round_name)):
        if local_final.exists():
            print(f'{round_name} already published', flush=True)
            return
        local_stage.mkdir(parents=True, exist_ok=True)
        raw.real_directory(local_stage)
        prepare = shlex.join(['python3', '-Bu', '-c', PREPARE_A100, str(raw.A100_DELIVERY), str(a100_lock),
                             str(a100_stage), str(a100_final)])
        state = subprocess.check_output([*raw.ssh_options(41275), A100_HOST, prepare], text=True, timeout=60).strip()
        if state not in ('staging', 'published'):
            raise ValueError(f'Unexpected A100 staging state: {state}')
        # Queue here so a waiting sender does not spend its rsync I/O timeout
        # waiting for another task to release the remote round lock.
        a100_transfer = Lock()

        def transfer(task):
            target = local_stage / task
            target.mkdir(exist_ok=True)
            raw.real_directory(target)
            raw.sync_files(f'{SLURM_HOST}:{source / task}', target, port=65301)
            count = len(list(target.glob('selector*/layout*/episode.json')))
            if count < counts[task]:
                raise RuntimeError(f'{round_name}/{task} staged {count} cells, expected at least {counts[task]}')
            print(json.dumps({'round': round_name, 'task': task, 'local_staged_cells': count}), flush=True)
            if state == 'staging':
                with a100_transfer:
                    raw.sync_files(target, f'{A100_HOST}:{a100_stage / task}', port=41275,
                                   guard=(a100_lock, a100_final))
                print(json.dumps({'round': round_name, 'task': task, 'a100_staged_cells': count}), flush=True)

        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(transfer, tasks))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('round', choices=ROUNDS, nargs='+')
    for name in parser.parse_args().round:
        prestage(name)
