from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv
import hashlib
import json
import re
import sys
import zipfile

archive = Path('/shared/public/hehexie/Sim')
handover = Path('/shared/home/hehexie/Projects/Sim/handover')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def check_hashes(base, manifest, prefixes=('',)):
    rows = []
    for line in manifest.read_text().splitlines():
        if not line.strip():
            continue
        digest, name = line.split('  ', 1)
        if name.startswith(prefixes):
            relative = Path(name)
            require(not relative.is_absolute() and '..' not in relative.parts, f'Invalid path {name!r}')
            rows.append((digest, relative))
    require(bool(rows), f'No checksum entries for {prefixes} in {manifest}')

    def check(row):
        digest, relative = row
        path = base / relative
        if not path.is_file() or sha256(path) != digest:
            return str(relative)
        return None

    with ThreadPoolExecutor(max_workers=6) as pool:
        failures = [failure for failure in pool.map(check, rows) if failure]
    require(not failures, f'{len(failures)}/{len(rows)} mismatches in {manifest.name}: {failures[:8]}')
    print(f'SHA-256 OK {len(rows)} files ({manifest.name}, {base})', flush=True)


def delivery():
    root = archive / 'delivery_20261118/data/arm4'
    check_hashes(archive, handover / 'legacy-core.sha256', ('delivery_20261118/',))
    check_hashes(root, root / 'CHECKSUMS.sha256')
    with (root / 'REAL_VERDICT.tsv').open(newline='') as stream:
        counts = Counter(row['verdict_final'] for row in csv.DictReader(stream, delimiter='\t'))
    require(counts == {'pass': 498, 'fail': 72, 'ambiguous': 32, 'inconclusive': 18}, counts)
    print(f'arm4 verdicts {dict(counts)}', flush=True)


def farm_archives():
    check_hashes(archive / 'delivery_20261118/data', handover / 'local-delivery-farm.sha256')
    check_hashes(archive / 'v2', handover / 'legacy-farm.sha256')
    check_hashes(archive, handover / 'viewer-original-files.sha256')
    viewer = archive / 'takeover_effect_v4.html'
    require(sha256(viewer) == '00de984c326598dded9a5608662b849870f88d50120ad54da461bb767f13c499', 'Viewer SHA-256 changed')
    with viewer.open() as stream:
        source = stream.read()
    payload = json.loads(re.search(r'<script id="payload" type="application/json">(.*?)</script>', source, re.S).group(1))
    require(len(payload['cells']) == 620, 'Viewer card count changed')
    videos = {value for row in payload['cells'] for source in ('orig', 'cur', 'old') for value in (row.get(source) or {}).values() if value}
    missing = sorted(path for path in videos if not (archive / path).is_file() or not (archive / path).stat().st_size)
    require(len(videos) == 5442, f'Viewer video count changed: {len(videos)}')
    require(not missing, f'{len(missing)} video paths are unavailable: {missing[:8]}')
    print(f'Viewer video paths OK ({len(videos)} unique mp4)', flush=True)


def r1124():
    check_hashes(archive, handover / 'legacy-core.sha256', ('v2/farm_r1124/',))
    root = archive / 'v2/farm_r1124'
    episodes = sorted(root.glob('clean*/*/selector*/layout*/episode.json'))
    counts = Counter(json.loads(p.read_text())['real_verdict']['verdict'] for p in episodes)
    require(counts == {'pass': 79, 'fail': 193}, counts)
    snapshots = sorted(root.glob('tko/*/selector*/layout*/t*/*_objstate_takeover.npz'))
    require(len(snapshots) == 85 and len({p.parent for p in snapshots}) == 62, 'Snapshot count changed')
    for snapshot in snapshots:
        info = json.loads(snapshot.with_suffix('.json').read_text())
        require(info['sha256'] == sha256(snapshot), f'Snapshot sidecar mismatch: {snapshot}')
        with zipfile.ZipFile(snapshot) as bundle:
            names = bundle.namelist()
        if 'pour_liquid_into_cup' in snapshot.parts:
            keys = ('fluid_0_vel.npy', 'fluid_0_isosurface_points.npy', 'fluid_0_isosurface_faces.npy')
        else:
            keys = ('garment_0_vel.npy',)
        require(set(keys) <= set(names), f'Capture fields are missing: {snapshot}')
    print(f'r1124 {len(episodes)} farm episodes, 85 snapshots, 62 takeover cells, verdicts {dict(counts)}', flush=True)


def checkpoints():
    check_hashes(archive, handover / 'legacy-core.sha256', ('pi05_ckpt/', 'pi05_cache/'))
    model = archive / 'v2/takeover_4090/ckpts/wall-oss-1.0-lite-robodojo/checkpoint/model.safetensors'
    require(model.stat().st_size == 24_433_177_504, 'Wrong WallX model size')
    require(sha256(model) == '771b82f375eedcd55a24f5a5327a2dab6b84daf142be025f7faa1fd1146a8940', 'Wrong WallX model SHA-256')
    print(f'WallX model SHA-256 OK ({model.stat().st_size} bytes)', flush=True)


def assets():
    check_hashes(archive / 'projects/RoboDojo/Assets', handover / 'legacy-assets.sha256')
    check_hashes(archive / 'assets/x1pro-assets', handover / 'legacy-x1pro-assets.sha256')


def pipeline():
    check_hashes(archive, handover / 'legacy-pipeline.sha256')
    check_hashes(archive, handover / 'dagger-source-trajectories.sha256')
    dataset = archive / 'v2/dagger_v1/dataset_v1'
    original = [json.loads(line) for line in (dataset / 'index.jsonl').read_text().splitlines()]
    rebased = [json.loads(line) for line in (dataset / 'index.new-cluster.jsonl').read_text().splitlines()]
    require(len(original) == len(rebased) == 4263, 'DAgger row count changed')
    trajectories = set()
    for source, target in zip(original, rebased, strict=True):
        sample = dataset / target['path']
        path = target.get('traj_path')
        require(sample.is_relative_to(dataset) and sample.is_dir(), f'Missing sample {sample}')
        if path:
            mapped = archive / source['traj_path'].removeprefix('/mnt/public/hhx/Sim/')
            require(Path(path) == mapped and mapped.is_file(), f'Missing or wrong trajectory {path}')
            trajectories.add(mapped)
            source['traj_path'] = path
        require(source == target, f'DAgger index data changed for {sample}')
    require(len(trajectories) == 1717, 'DAgger source trajectory count changed')
    print(f'DAgger {len(rebased)} rows, {len(trajectories)} resolved source trajectories', flush=True)


checks = {'delivery': delivery, 'farm': farm_archives, 'r1124': r1124, 'checkpoints': checkpoints, 'assets': assets, 'pipeline': pipeline}
parser = ArgumentParser()
parser.add_argument('checks', nargs='*', choices=tuple(checks))
for name in parser.parse_args().checks or checks:
    try:
        checks[name]()
    except (OSError, ValueError) as error:
        print(f'{name}: {error}', file=sys.stderr)
        raise SystemExit(1) from error
