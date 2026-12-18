#!/usr/bin/env python3
"""Populate A100 staging videos directly from the byte-identical source recordings."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
import json
import os
from pathlib import Path
import re
import shutil
import sys
from tempfile import NamedTemporaryFile


SOURCE = Path('/mnt/public/hhx/dataset/robodojo_dagger_qiuyi')
DESTINATION = Path('/mnt/public/hhx/Sim/.delivery-20261201-stage/bundle/arm4/human')
RECORDINGS = {
    'robodojo_bottles_into_dustbin_seed0_dagger': 54,
    'robodojo_stack_bowls_dagger_ep175': 175,
}
CAMERA_FILE = re.compile(r'\Aarm4/human/([^/]+)/videos/chunk-000/(observation\.images\.[\w.]+)/episode_([0-9]{6})\.mp4\Z')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def load_mapping():
    require(SOURCE.resolve(strict=True) == SOURCE, 'Unexpected human source directory')
    require(DESTINATION.resolve() == DESTINATION, 'Unexpected human destination directory')
    result = {}
    for dataset, count in RECORDINGS.items():
        rows = [json.loads(line) for line in (DESTINATION / dataset / 'meta/episodes.jsonl').read_bytes().splitlines()]
        result[dataset] = {row['episode_index']: row['source_episode_index'] for row in rows}
        require(len(rows) == count and set(result[dataset]) == set(range(count)), f'Wrong episode IDs for {dataset}')
    return result


def copy_video(video):
    digest, source, dest = video
    require(source.is_file() and source.resolve(strict=True) == source, f'Invalid video source {source}')
    require(dest.resolve() == dest, f'Invalid video destination {dest}')
    if dest.is_file() and sha(dest) == digest:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=dest.parent, prefix='.copy-', delete=False) as temp:
        path = Path(temp.name)
        try:
            with source.open('rb') as stream:
                shutil.copyfileobj(stream, temp, length=1024 * 1024)
            temp.flush()
            os.fsync(temp.fileno())
            require(sha(path) == digest, f'Video differs from sealed output {source}')
            path.chmod(0o644)
            path.replace(dest)
        finally:
            if path.is_file() and path.resolve(strict=True) == path and path.parent == dest.parent:
                path.unlink()


def main():
    mapping = load_mapping()
    records = []
    for line in sys.stdin:
        digest, separator, path = line.strip().partition('  ')
        require(separator and re.fullmatch(r'[a-f0-9]{64}', digest), 'Malformed SHA256 manifest row')
        match = CAMERA_FILE.fullmatch(path)
        require(match is not None, f'Unexpected video path {path}')
        dataset, key, new_id = match.groups()
        source_id = mapping[dataset][int(new_id)]
        source = SOURCE / dataset / 'videos/chunk-000' / key / f'episode_{source_id:06d}.mp4'
        dest = DESTINATION / dataset / 'videos/chunk-000' / key / f'episode_{new_id}.mp4'
        records.append((digest, source, dest))
    require(len(records) == 3 * sum(RECORDINGS.values()) and len({row[2] for row in records}) == len(records),
            'Missing or duplicate human cameras')
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(copy_video, records))
    print(f'Verified {len(records)} videos copied from the A100 source.', flush=True)


if __name__ == '__main__':
    main()
