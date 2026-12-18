"""Independently verify the completed dense-replay delivery from its final path."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from publish_dense import (
    GENERATED, HEX, OPTIONAL, ROUNDS, SCHEMA, check, check_seals, expected_tree,
    grid, inspected_path, jsonl, parse_json, read_file, scan_tree,
)

EXPECTED_EPISODES = 2040
EXPECTED_POINTS = 112195


def verify(final, raw_root, audit_path, workers):
    check(1 <= workers <= 32, 'invalid worker count')
    root = inspected_path(final)
    raw_root = inspected_path(raw_root)
    audit_path = inspected_path(audit_path)
    check(not audit_path.is_relative_to(root), 'publication receipt must be outside the delivery')
    audit, _, _ = read_file(audit_path, retain=True)
    receipt = parse_json(audit, audit_path)
    check(receipt['path'] == str(root) and receipt['mode'] == '0777', 'publication receipt path or mode differs')

    manifest, manifest_info, manifest_sig = read_file(root/'manifest.json', retain=True, single_link=True)
    sums, sums_info, sums_sig = read_file(root/'SHA256SUMS', retain=True, single_link=True)
    check(manifest_info['sha256'] == receipt['manifest_sha256'] and sums_info['sha256'] == receipt['sha256sums_sha256'],
          'publication receipt does not anchor the on-disk integrity records')
    meta = parse_json(manifest, root/'manifest.json')
    check(meta['schema'] == SCHEMA and meta['mode'] == '0777' and meta['rounds'] == receipt['rounds']
          and meta['totals'] == receipt['totals'] and meta['checksum_file'] == 'SHA256SUMS', 'manifest differs from receipt')
    check(meta['totals']['episodes'] == EXPECTED_EPISODES and meta['totals']['added_queries'] == EXPECTED_POINTS,
          'publication coverage differs from campaign')
    semantic_path = inspected_path(audit_path.with_name('semantic-audit.json'))
    semantic_bytes, semantic_info, _ = read_file(semantic_path, retain=True, single_link=True)
    semantic = parse_json(semantic_bytes, semantic_path)
    totals = meta['totals']
    check(semantic['deep'] is True and (semantic['shard'], semantic['shards']) == (0, 1)
          and semantic['plan_sha256'] == meta['plan']['sha256']
          and semantic['episodes'] == totals['episodes'] and semantic['queries'] == totals['added_queries']
          and semantic['bytes'] == totals['arrays_bytes']
          and 0 <= semantic['exact_anchors'] <= semantic['anchors'] == totals['original_queries'] - totals['episodes'],
          'full deep archive audit differs from published counts')

    checksums = {}
    for line in sums.decode().splitlines():
        digest, sep, name = line.partition('  ')
        check(sep and HEX.fullmatch(digest) and name not in checksums, f'invalid or duplicate checksum record: {name!r}')
        checksums[name] = digest
    ids = set().union(*(grid(name) for name in ROUNDS))
    dirs, arrays_and_receipts = expected_tree(ids)
    check(meta['optional_files'].keys() == OPTIONAL, 'required delivery documentation is missing')
    files = arrays_and_receipts | GENERATED | OPTIONAL
    check(checksums.keys() == files - {'SHA256SUMS'}, 'checksum file set is not exact')
    before = scan_tree(root, dirs, files, modes=True)
    check(before['manifest.json'] == manifest_sig and before['SHA256SUMS'] == sums_sig,
          'integrity records changed after reading publication receipt')
    check(len(files) == receipt['published_files'] and len(dirs) == receipt['published_directories'], 'file counts differ from receipt')

    inv, inv_info, inv_sig = read_file(root/'inventory.jsonl', retain=True, single_link=True)
    check(inv_sig == before['inventory.jsonl'] and meta['inventory'] == {'path': 'inventory.jsonl', **inv_info},
          'inventory differs from manifest')
    rows = list(jsonl(inv, root/'inventory.jsonl'))
    check(len(rows) == len(ids) and {row['id'] for row in rows} == ids, 'inventory trajectory grid differs')
    check(sum(len(row['added_steps']) for row in rows) == meta['totals']['added_queries'], 'inventory point count differs')
    sizes = {name: info['bytes'] for name, info in meta['optional_files'].items()}
    sizes.update({'manifest.json': manifest_info['bytes'], 'inventory.jsonl': inv_info['bytes']})
    for row in rows:
        check(row['files'].keys() == {'arrays.npz', 'receipt.json'}, f"{row['id']}: unexpected inventory members")
        for name, info in row['files'].items():
            member = f"{row['id']}/{name}"
            check(checksums[member] == info['sha256'], f'{member}: inventory checksum differs')
            sizes[member] = info['bytes']
    for name, info in meta['optional_files'].items():
        check(checksums[name] == info['sha256'], f'{name}: manifest checksum differs')
    check(meta['original_round_seals'] == {name: check_seals(raw_root, name)[1] for name in ROUNDS},
          'original round seals differ')

    def verify_file(name):
        _, info, sig = read_file(root/name, single_link=True)
        check(sig == before[name] and info['sha256'] == checksums[name] and info['bytes'] == sizes[name],
              f'{name}: bytes or metadata differ')
        return info['bytes']

    with ThreadPoolExecutor(max_workers=workers) as pool:
        total_bytes = sum(pool.map(verify_file, sorted(checksums)))
    check(scan_tree(root, dirs, files, modes=True) == before, 'publication changed during independent verification')
    return dict(path=str(root), files=len(files), checksummed_files=len(checksums), directories=len(dirs), mode='0777',
                sha256sums_sha256=sums_info['sha256'], manifest_sha256=manifest_info['sha256'], bytes=total_bytes,
                semantic_audit_sha256=semantic_info['sha256'], original_token_anchors=semantic['anchors'],
                exact_token_anchors=semantic['exact_anchors'], episodes=len(rows), added_points=totals['added_queries'])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--final', type=Path, required=True)
    parser.add_argument('--raw-root', type=Path, required=True)
    parser.add_argument('--publish-audit', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    print(json.dumps(verify(args.final, args.raw_root, args.publish_audit, args.workers), sort_keys=True))


if __name__ == '__main__':
    main()
