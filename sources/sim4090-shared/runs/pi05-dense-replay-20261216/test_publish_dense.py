"""Executable stdlib tests for publish_dense.py; all writes are in temp trees."""

import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import publish_dense as publisher
import verify_published as verifier


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def wire(obj):
    return (json.dumps(obj) + '\n').encode()


class PublicationTests(unittest.TestCase):
    def setUp(self):
        temp = self.enterContext(tempfile.TemporaryDirectory())
        self.base = Path(temp)
        self.raw = self.base / 'raw'
        self.stage = self.base / '.payload'
        self.final = self.base / 'dense_replay_r3r4'
        self.plan = self.base / 'replay_plan.jsonl'
        self.episode_id = 'round-03/tower/selector0/layout0'
        self.row = dict(id=self.episode_id, steps=62, frames=64, policy_seed=9, original_steps=[0, 50],
                        added_steps=[10, 20, 25, 30, 40, 60], added_video_frames=[10, 20, 25, 30, 40, 61],
                        added_state_rows=[9, 19, 24, 29, 39, 59])
        self.plan.write_bytes(wire(self.row))
        self.alignment = self.raw / self.episode_id / 'probe/alignment.jsonl'
        self.alignment.parent.mkdir(parents=True)
        alignment_content = b''.join(wire(dict(
            control_step=step, task='tower', round='round-03', selector=0, layout=0, policy_seed=9,
            query_idx=index, video_frames={cam: {'frame_idx': frame} for cam in
                                          ('cam_head', 'cam_left_wrist', 'cam_right_wrist')}))
            for index, (step, frame) in enumerate(((0, 0), (50, 51))))
        self.alignment.write_bytes(alignment_content)
        checksums = f'{sha(alignment_content)}  tower/selector0/layout0/probe/alignment.jsonl\n'.encode()
        episode = {k: self.row[k] for k in ('id', 'steps', 'frames', 'policy_seed')}
        episode.update(queries=2, files={'probe/alignment.jsonl': {'bytes': len(alignment_content),
                                                                   'sha256': sha(alignment_content)}})
        self.inventory = self.raw / 'round-03/_integrity/inventory.json'
        self.inventory.parent.mkdir()
        inventory_data = wire(dict(schema='pi05-probe-round-v1', round='round-03', sha256_manifest=sha(checksums),
                                   episodes=[episode], totals=dict(episodes=1, files=1, queries=2,
                                                                   bytes=len(alignment_content))))
        self.inventory.write_bytes(inventory_data)
        self.inventory.with_name('SHA256SUMS').write_bytes(checksums)
        self.enterContext(patch.multiple(publisher, ROUNDS=('round-03',),
                                         ORIGINAL_SEALS={'round-03': (sha(inventory_data), sha(checksums))}))
        self.enterContext(patch.object(publisher, 'grid', return_value={self.episode_id}))
        self.episode_dir = self.stage / self.episode_id
        self.episode_dir.mkdir(parents=True)
        self.arrays = self.episode_dir / 'arrays.npz'
        with zipfile.ZipFile(self.arrays, 'w') as archive:
            archive.writestr('demo.npy', b'payload for a receipt-hash fixture')
        self.receipt = self.episode_dir / 'receipt.json'
        self.receipt_obj = dict(id=self.episode_id, schema='pi05-dense-replay-v1',
                                steps=self.row['added_steps'], bytes=self.arrays.stat().st_size,
                                sha256=sha(self.arrays.read_bytes()), plan_sha256=sha(self.plan.read_bytes()),
                                policy_seed=self.row['policy_seed'], video_frames=self.row['added_video_frames'],
                                state_rows=self.row['added_state_rows'], extra={'label': 'optional'})
        self.receipt.write_bytes(wire(self.receipt_obj))

    def publish(self):
        return publisher.publish(self.raw, self.plan, self.stage, self.final, 2)

    def assert_refused(self, match):
        with self.assertRaisesRegex(publisher.AuditError, match):
            self.publish()
        self.assertTrue(self.stage.is_dir())
        self.assertFalse(self.final.exists())

    def test_publish_exact_tree_and_checksum_chain(self):
        (self.stage / 'README.md').write_text('Fixture\n')
        (self.stage / 'canary-audit.json').write_text('{}\n')
        self.stage.chmod(0o700)
        self.arrays.chmod(0o644)
        report = self.publish()
        self.assertFalse(self.stage.exists())
        self.assertEqual(report['totals']['added_queries'], 6)
        self.assertEqual(report['totals']['original_queries'], 2)
        self.assertEqual(report['published_files'], 7)
        self.assertEqual(report['published_directories'], 5)
        for path in (self.final, *self.final.rglob('*')):
            self.assertEqual(stat.S_IMODE(path.lstat().st_mode), 0o777, path)
        checksums = self.final / 'SHA256SUMS'
        self.assertEqual(sha(checksums.read_bytes()), report['sha256sums_sha256'])
        found = set()
        for line in checksums.read_text().splitlines():
            expected, name = line.split('  ', 1)
            self.assertEqual(expected, sha((self.final / name).read_bytes()))
            found.add(name)
        self.assertEqual(found, {'README.md', 'canary-audit.json', 'inventory.jsonl', 'manifest.json',
                                 f'{self.episode_id}/arrays.npz', f'{self.episode_id}/receipt.json'})
        manifest = self.final / 'manifest.json'
        self.assertEqual(sha(manifest.read_bytes()), report['manifest_sha256'])
        metadata = json.loads(manifest.read_bytes())
        self.assertEqual(metadata['original_round_seals']['round-03']['inventory']['sha256'],
                         sha(self.inventory.read_bytes()))
        self.assertEqual(metadata['inventory']['sha256'], sha((self.final / 'inventory.jsonl').read_bytes()))

    def test_reject_tampered_original_inventory(self):
        self.inventory.write_bytes(self.inventory.read_bytes() + b' ')
        self.assert_refused('sealed inventory or checksum hash mismatch')

    def test_include_only_complete_source_audit_in_checksum_chain(self):
        _, _, seals, _ = publisher.audit_inputs(self.raw, self.plan)
        audit = self.stage / 'source-audit.json'
        records = {'round-03': {'files': 7, 'episodes': 1, 'bytes': self.alignment.stat().st_size}}
        report = dict(complete_coverage=True, original_round_seals=seals, rounds=records)
        audit.write_bytes(wire(report))
        self.assert_refused('does not cover all consumed files')
        records['round-03']['files'] = 8
        audit.write_bytes(wire(report))
        expected = sha(audit.read_bytes())
        self.publish()
        self.assertIn(f'{expected}  source-audit.json\n', (self.final / 'SHA256SUMS').read_text())

    def test_verify_final_tree_and_detect_changed_payload(self):
        _, _, seals, _ = publisher.audit_inputs(self.raw, self.plan)
        (self.stage / 'README.md').write_text('Fixture\n')
        (self.stage / 'canary-audit.json').write_text('{}\n')
        (self.stage / 'source-audit.json').write_bytes(wire({
            'complete_coverage': True, 'original_round_seals': seals,
            'rounds': {'round-03': {'files': 8, 'episodes': 1, 'bytes': self.alignment.stat().st_size}},
        }))
        audit = self.base / 'publish-audit.json'
        audit.write_bytes(wire(self.publish()))
        semantic = audit.with_name('semantic-audit.json')
        semantic_report = dict(deep=True, shard=0, shards=1, plan_sha256=sha(self.plan.read_bytes()),
                               episodes=1, queries=6, bytes=(self.final / self.episode_id / 'arrays.npz').stat().st_size,
                               anchors=1, exact_anchors=1)
        semantic.write_bytes(wire(semantic_report))
        with patch.multiple(verifier, ROUNDS=('round-03',), EXPECTED_EPISODES=1, EXPECTED_POINTS=6,
                            grid=publisher.grid):
            self.assertEqual(verifier.verify(self.final, self.raw, audit, 2)['checksummed_files'], 7)
            semantic.write_bytes(wire(dict(semantic_report, queries=5)))
            with self.assertRaisesRegex(publisher.AuditError, 'full deep archive audit differs'):
                verifier.verify(self.final, self.raw, audit, 2)
            semantic.write_bytes(wire(semantic_report))
            path = self.final / self.episode_id / 'arrays.npz'
            data = path.read_bytes()
            path.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
            with self.assertRaisesRegex(publisher.AuditError, 'bytes or metadata differ'):
                verifier.verify(self.final, self.raw, audit, 2)

    def test_reject_tampered_original_alignment(self):
        self.alignment.write_bytes(self.alignment.read_bytes() + b' ')
        self.assert_refused('original alignment SHA-256/bytes mismatch')

    def test_raw_root_with_linked_round_requires_physical_root(self):
        logical_raw = self.base / 'delivery' / 'raw'
        logical_raw.mkdir(parents=True)
        (logical_raw / 'round-03').symlink_to(self.raw / 'round-03', target_is_directory=True)
        with self.assertRaisesRegex(publisher.AuditError, 'symlink not allowed'):
            publisher.audit_inputs(logical_raw, self.plan)
        _, _, _, counts = publisher.audit_inputs(self.raw, self.plan)
        self.assertEqual(counts['round-03']['added_queries'], 6)

    def test_reject_invalid_plan_video_grid(self):
        self.row['added_video_frames'][-1] = 60
        self.plan.write_bytes(wire(self.row))
        self.assert_refused('replay plan mismatch in added_video_frames')

    def test_reject_missing_and_extra_tree_entries(self):
        extra = self.stage / 'unexpected'
        extra.mkdir()
        self.assert_refused('unexpected staging entry')
        extra.rmdir()
        self.receipt.unlink()
        self.assert_refused('missing 1 required entries')

    def test_reject_symlink_and_hardlink(self):
        outside = self.base / 'outside.npz'
        self.arrays.rename(outside)
        outside.chmod(0o600)
        self.arrays.symlink_to(outside)
        self.assert_refused('expected regular file with one link')
        self.arrays.unlink()
        os.link(outside, self.arrays)
        self.assert_refused('expected regular file with one link')
        self.assertEqual(stat.S_IMODE(outside.stat().st_mode), 0o600)

    def test_reject_wrong_archive_digest_with_equal_byte_count(self):
        data = self.arrays.read_bytes()
        self.arrays.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
        self.assert_refused('receipt SHA-256/bytes mismatch')

    def test_reject_wrong_receipt_plan_sha_or_step_type(self):
        self.receipt.write_bytes(wire(dict(self.receipt_obj, plan_sha256='0' * 64)))
        self.assert_refused('invalid plan_sha256')
        self.receipt.write_bytes(wire(dict(self.receipt_obj, steps=[10.0, 20, 25, 30, 40, 60])))
        self.assert_refused('invalid steps')

    def test_reject_foreign_generated_metadata(self):
        putative = self.stage / 'inventory.jsonl'
        putative.write_text('foreign\n')
        self.assert_refused('stale or foreign audit artifact')
        self.assertEqual(putative.read_text(), 'foreign\n')

    def test_existing_final_is_not_overwritten(self):
        self.final.mkdir()
        with self.assertRaisesRegex(publisher.AuditError, 'final path already exists'):
            self.publish()
        with self.assertRaises(FileExistsError):
            publisher.rename_noreplace(self.stage, self.final)
        self.assertEqual(list(self.final.iterdir()), [])
        self.assertTrue(self.stage.is_dir())

    def test_matching_audit_artifacts_are_reusable_after_interruption(self):
        with patch.object(publisher, 'rename_noreplace', side_effect=InterruptedError):
            with self.assertRaises(InterruptedError):
                self.publish()
        old_manifest = (self.stage / 'manifest.json').read_bytes()
        self.assertFalse(self.final.exists())
        report = self.publish()
        self.assertEqual(report['manifest_sha256'], sha(old_manifest))


if __name__ == '__main__':
    unittest.main()
