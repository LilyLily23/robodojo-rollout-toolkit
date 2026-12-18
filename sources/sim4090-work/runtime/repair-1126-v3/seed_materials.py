"""Prepare the original public materials before the campaign starts Kit."""
import hashlib
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile


def seed_for_campaign(output_path, cache_home):
    if not cache_home:
        return
    seed = Path(output_path).parent / 'http-materials/seed'
    manifest = seed / 'verified.json'
    if not manifest.is_file():
        return
    destination = (Path(cache_home) / 'client/https').resolve()
    destination.mkdir(parents=True, exist_ok=True)
    rows = json.loads(manifest.read_text())
    copied = 0
    for name, entry in sorted(rows.items()):
        if not re.fullmatch(r'[0-9a-f]{64}\.(mdl|png)', name):
            raise ValueError(f'Invalid material cache key {name!r}')
        content = (seed / name).read_bytes()
        digest = entry['sha256']
        if len(content) != entry['bytes'] or hashlib.sha256(content).hexdigest() != digest:
            raise ValueError(f'Wrong original material bytes for {name}')
        target = destination / name
        if target.resolve() != target:
            raise ValueError(f'Unexpected material cache link {target}')
        if target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest() == digest:
            continue
        with NamedTemporaryFile(dir=destination, prefix=name + '.', delete=False) as stream:
            stream.write(content)
        Path(stream.name).replace(target)
        copied += 1
    print(f'[tko] Verified {len(rows)} original materials in Kit HTTP cache ({copied} copied)', flush=True)
