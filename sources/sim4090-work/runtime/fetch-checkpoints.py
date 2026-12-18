from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import hashlib
import math
import os
import subprocess
import sys
import time

archive = Path('/shared/public/hehexie/Sim')
staging = archive / '.transfer-20261125'
handover = Path('/shared/home/hehexie/Projects/Sim/handover')
if staging.resolve() != staging or not staging.is_dir():
    raise SystemExit('Expected the project migration staging directory')


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def fetch(url, output, size, *, byte_range=None):
    output.parent.mkdir(parents=True, exist_ok=True)
    assert output.resolve() == output and output.is_relative_to(staging)
    command = [
        'curl', '--fail', '--silent', '--show-error', '--location', '--connect-timeout', '14',
        '--speed-time', '90', '--speed-limit', '65536', '--max-filesize', str(size),
    ]
    if byte_range is not None:
        if output.is_file() and output.stat().st_size == size:
            return
        subprocess.run(command + ['--range', byte_range, '--retry', '2', '--max-time', '1200',
                                  '--output', str(output), url], check=True)
    else:
        stalled = 0
        current = output.stat().st_size if output.exists() else 0
        while current < size:
            result = subprocess.run(command + ['--continue-at', '-', '--max-time', '360',
                                               '--output', str(output), url])
            previous = current
            current = output.stat().st_size if output.exists() else 0
            if current > previous:
                stalled = 0
                if current < size:
                    print(f'Checkpoint progress {output.name}: {current}/{size}', flush=True)
            else:
                stalled += 1
                if stalled >= 4:
                    result.check_returncode()
                    raise IOError(f'Multiple download attempts made no progress for {output.name}')
                time.sleep(stalled * 3)
    if output.stat().st_size != size:
        raise IOError(f'{output.name} has {output.stat().st_size} bytes, expected {size}')


def run_pool(entries, worker, count):
    with ThreadPoolExecutor(max_workers=count) as pool:
        futures = [pool.submit(worker, entry) for entry in entries]
        for future in as_completed(futures):
            future.result()


def pi05():
    name = 'RoboDojo-sim-arx_x5-joint-0/59999'
    root = staging / 'pi05_ckpt' / name
    mirror = 'https://modelscope.cn/datasets/RoboDojo-Benchmark/RoboDojo/resolve/master/ckpt/RoboDojo/Pi_05'
    hashes = {relative: digest for digest, relative in (line.split('  ', 1) for line in (handover / 'legacy-core.sha256').read_text().splitlines())}
    lengths = [(relative, int(size)) for relative, size in (line.split() for line in (handover / 'pi05_ckpt_manifest.txt').read_text().splitlines())]

    def download(entry):
        relative, size = entry
        dest = root / relative
        expected = hashes[dest.relative_to(staging).as_posix()]
        if dest.is_file():
            if dest.stat().st_size == size and sha256(dest) == expected:
                print('Verified existing', relative, size, flush=True)
                return
            raise IOError(f'Unexpected existing Pi05 file {dest}')
        temporary = dest.with_name(dest.name + '.modelscope.partial')
        started = time.monotonic()
        fetch(f'{mirror}/{name}/{relative}', temporary, size)
        if sha256(temporary) != expected:
            raise IOError(f'Source checksum mismatch for {relative}')
        assert temporary.resolve() == temporary and dest.resolve() == dest
        os.replace(temporary, dest)
        print('Verified', relative, size, f'{time.monotonic() - started:.1f}s', flush=True)

    run_pool(lengths, download, 5)
    tokenizer = staging / 'pi05_cache/big_vision/paligemma_tokenizer.model'
    if sha256(tokenizer) != hashes[tokenizer.relative_to(staging).as_posix()]:
        raise IOError('Pi05 tokenizer checksum mismatch')
    print('Verified all Pi05 checkpoint files and tokenizer', flush=True)


def wallx():
    size = 24_433_177_504
    expected = '771b82f375eedcd55a24f5a5327a2dab6b84daf142be025f7faa1fd1146a8940'
    root = staging / 'v2/takeover_4090/ckpts/wall-oss-1.0-lite-robodojo/checkpoint'
    dest = root / 'model.safetensors'
    parts = staging / 'wallx-mirror-parts'
    parts.mkdir(mode=0o700, exist_ok=True)
    url = 'https://hf-mirror.com/x-square-robot/wall-oss-1.0-lite-robodojo/resolve/main/checkpoint/model.safetensors'
    chunk_size = 256 * 1024**2
    entries = []
    for index in range(math.ceil(size / chunk_size)):
        start = index * chunk_size
        length = min(chunk_size, size - start)
        entries.append((index, start, length, parts / f'part-{index:03d}'))

    if dest.is_file():
        if dest.stat().st_size != size or sha256(dest) != expected:
            raise IOError(f'Unexpected existing WallX model {dest}')
        print('Verified existing WallX model', expected, flush=True)
        return

    def download(entry):
        index, start, length, path = entry
        started = time.monotonic()
        fetch(url, path, length, byte_range=f'{start}-{start + length - 1}')
        print('Received WallX part', index, length, f'{time.monotonic() - started:.1f}s', flush=True)

    run_pool(entries, download, 8)
    temporary = dest.with_name('model.safetensors.assembling')
    digest = hashlib.sha256()
    with temporary.open('wb') as output:
        for _, _, length, part in entries:
            assert part.stat().st_size == length
            with part.open('rb') as source:
                while data := source.read(8 * 1024**2):
                    output.write(data)
                    digest.update(data)
        if output.tell() != size or digest.hexdigest() != expected:
            raise IOError('WallX checkpoint did not match the old SHA-256 when assembled')
    assert temporary.resolve() == temporary and dest.resolve() == dest
    os.replace(temporary, dest)
    print('Verified WallX model', size, expected, flush=True)


{'pi05': pi05, 'wallx': wallx}[sys.argv[1]]()
