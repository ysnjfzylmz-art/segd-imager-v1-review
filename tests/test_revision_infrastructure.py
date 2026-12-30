"""Revision-specific preview contracts using independently assembled byte records.

These cases verify the explicitly bounded raw/IEEE preview profiles. They do not
represent recorder, calibration, wrapper or revision-wide scientific acceptance.
"""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from segd_imager.io.segd.reader import Limits, inspect_file, read_preview
from segd_imager.io.segd.registry import capabilities, profile_selections
from tests.fixture_factory import REV3_CODEC_WORDS, record, rev3_codec_record


PROFILES = {
    '2.0': 'experimental-2.0-8058-raw',
    '2.1': 'experimental-2.1-8058-raw',
    '3.0': 'experimental-3.0-8058-raw',
    '3.1': 'experimental-3.1-ieee32-raw',
}


class RevisionInfrastructureTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.path = Path(self.tmp.name)/'revisions.segd'

    def tearDown(self):
        self.tmp.cleanup()

    def inspect(self, raw, **kwargs):
        self.path.write_bytes(raw)
        return inspect_file(self.path, **kwargs)

    def test_registry_lists_exact_profiles_and_synthetic_evidence(self):
        selections = profile_selections()
        keys = [key for label, key in selections]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertEqual(set(keys), {'auto', 'rev1-duration-8058', *PROFILES.values()})
        self.assertTrue(all(isinstance(label, str) and label for label, key in selections))
        entries = {entry['revision']: entry for entry in capabilities()}
        for revision, profile in PROFILES.items():
            with self.subTest(revision=revision):
                entry = entries[revision]
                self.assertEqual(entry['profile_id'], profile)
                codes = [code for code in REV3_CODEC_WORDS if revision == '3.1' or code.startswith('8')]
                self.assertEqual(entry['sample_codes'], codes if revision.startswith('3.') else ['8058'])
                self.assertIn('status', entry)
                self.assertIn('evidence', entry)
                self.assertNotEqual(entry['status'], 'verified')

    def test_explicit_profile_matches_and_mismatches(self):
        for revision, expected_profile in PROFILES.items():
            raw = record(revision, channels=1)
            for profile in (*PROFILES.values(), 'rev1-duration-8058'):
                with self.subTest(revision=revision, profile=profile):
                    result = self.inspect(raw, reader_profile=profile)
                    if profile == expected_profile:
                        self.assertEqual(result.errors, [])
                        self.assertEqual(result.records[0].metadata['profile'], expected_profile)
                    else:
                        self.assertEqual(result.records, [])
                        self.assertEqual(result.errors[0]['code'], 'ProfileMismatch')

    def test_auto_mixed_revisions_variable_lengths_and_duplicate_ffid(self):
        plans = [('2.0', '8058', (1., -2., 3.5)),
                 ('2.1', '8058', (0., 1., -2., 3.5, -1., 0.)),
                 ('3.0', '8058', (-1., 0.)),
                 ('3.1', '8058', (3.5, -2., 1., 0.)),
                 ('3.1', '9058', (0., -1., 2., -3., 4.))]
        chunks = [record(revision, codec, ffid=42, channels=2, values=values)
                  for revision, codec, values in plans]
        raw = b''.join(chunks)
        digest = hashlib.sha256(raw).hexdigest()
        result = self.inspect(raw)
        self.assertEqual(result.errors, [])
        self.assertEqual([r.revision for r in result.records], [p[0] for p in plans])
        self.assertEqual([r.ordinal for r in result.records], [1, 2, 3, 4, 5])
        self.assertEqual(len({r.uid for r in result.records}), 5)
        start = 0
        for r, chunk, (revision, codec, values) in zip(result.records, chunks, plans):
            self.assertEqual((r.offset, r.end), (start, start+len(chunk)))
            preview = read_preview(r)
            self.assertEqual(r.metadata['profile'], PROFILES[revision])
            for array in preview.samples:
                np.testing.assert_array_equal(array, values)
                self.assertEqual(array.dtype, np.dtype('float64'))
                self.assertFalse(array.flags.writeable)
            start += len(chunk)
        self.assertEqual(hashlib.sha256(self.path.read_bytes()).hexdigest(), digest)

    def test_little_endian_samples_are_revision_specific(self):
        for revision in PROFILES:
            with self.subTest(revision=revision):
                result = self.inspect(record(revision, '9058', channels=1))
                if revision == '3.1':
                    self.assertEqual(result.errors, [])
                    np.testing.assert_array_equal(read_preview(result.records[0]).samples[0],
                                                  [0., 1., -2., 3.5, -1., 0.])
                else:
                    self.assertFalse(result.records)
                    self.assertEqual(result.errors[0]['code'], 'UnsupportedCodec')

    def test_unsupported_codec_rejected_before_reading_samples(self):
        for revision in PROFILES:
            for codec in (('0058', '0200') if revision.startswith('3.') else ('0058', '8015', '8036')):
                with self.subTest(revision=revision, codec=codec):
                    # The payload is intentionally IEEE: the codec gate must
                    # reject its declaration before any attempted sample read.
                    result = self.inspect(record(revision, codec, channels=1))
                    self.assertFalse(result.records)
                    self.assertEqual(result.errors[0]['code'], 'UnsupportedCodec')

    def test_standard_rev3_codecs_keep_exact_word_values_and_record_boundaries(self):
        for revision in ('3.0', '3.1'):
            codes = [code for code in REV3_CODEC_WORDS if revision == '3.1' or code.startswith('8')]
            chunks = [rev3_codec_record(revision, code) for code in codes]
            result = self.inspect(b''.join(chunks))
            self.assertEqual(result.errors, [])
            self.assertEqual([item.format_code for item in result.records], codes)
            for code, item, chunk in zip(codes, result.records, chunks, strict=True):
                with self.subTest(revision=revision, code=code):
                    self.assertEqual(item.end - item.offset, len(chunk))
                    preview = read_preview(item)
                    np.testing.assert_array_equal(preview.samples[0], REV3_CODEC_WORDS[code][1])
                    self.assertFalse(preview.samples[0].flags.writeable)
                    if code == '8015':
                        short = read_preview(item, limits=Limits(preview_samples=3))
                        np.testing.assert_array_equal(short.samples[0], [1., -2., 0.])

    def test_revision_20_reserved_bytes_are_not_record_sequence(self):
        raw = record('2.0', channels=1)
        self.assertEqual(raw[32+18], 2)
        self.assertEqual(raw[32+19:64], bytes(13))
        result = self.inspect(raw)
        self.assertEqual(result.errors, [])
        self.assertIsNone(result.records[0].sequence)
        self.assertEqual(result.records[0].metadata['sequence_state'], 'not_defined')

    def test_legacy_general_header_2_identifier_is_required(self):
        for revision in ('2.0', '2.1'):
            raw = bytearray(record(revision, channels=1))
            self.assertEqual(raw[32+18], 2)
            raw[32+18] = 0
            with self.subTest(revision=revision):
                result = self.inspect(raw)
                self.assertFalse(result.records)
                self.assertEqual(result.errors[0]['code'], 'InvalidHeader')

    def test_positive_sequence_and_21_invalid_zero_are_distinct(self):
        for revision in ('2.1', '3.0', '3.1'):
            raw = bytearray(record(revision, channels=1))
            raw[32+20:32+22] = (17).to_bytes(2, 'big')
            with self.subTest(revision=revision, sequence=17):
                result = self.inspect(raw)
                self.assertEqual(result.errors, [])
                self.assertEqual(result.records[0].sequence, 17)
                self.assertEqual(result.records[0].metadata['sequence_state'], 'valid')
        raw = bytearray(record('2.1', channels=1))
        raw[32+20:32+22] = b'\0\0'
        result = self.inspect(raw)
        self.assertEqual(result.errors, [])
        self.assertIsNone(result.records[0].sequence)
        self.assertEqual(result.records[0].metadata['sequence_state'], 'invalid_zero')

    def test_modern_zero_sequence_is_invalid_metadata(self):
        for revision in ('3.0', '3.1'):
            raw = bytearray(record(revision, channels=1))
            raw[32+20:32+22] = b'\0\0'
            with self.subTest(revision=revision):
                result = self.inspect(raw)
                self.assertEqual(result.errors, [])
                self.assertIsNone(result.records[0].sequence)
                self.assertEqual(result.records[0].metadata['sequence_state'], 'invalid_zero')

    def test_legacy_zero_samples_are_rejected_without_inventing_duration(self):
        for revision in ('2.0', '2.1'):
            with self.subTest(revision=revision):
                result = self.inspect(record(revision, channels=1, values=()))
                self.assertFalse(result.records)
                self.assertEqual(result.errors[0]['code'], 'InvalidSampleCount')

    def test_modern_zero_samples_remain_header_only(self):
        for revision in ('3.0', '3.1'):
            with self.subTest(revision=revision):
                result = self.inspect(record(revision, channels=1, values=()))
                self.assertEqual(result.errors, [])
                self.assertEqual(len(result.records), 1)
                preview = read_preview(result.records[0])
                self.assertEqual(preview.samples, [])
                self.assertEqual(preview.total_traces, 0)

    def test_unreviewed_general_header_extensions_are_controlled(self):
        for revision in PROFILES:
            modern = revision.startswith('3.')
            raw = bytearray(record(revision, channels=1))
            extra_at = 96 if modern else 64
            raw[11] = 0x30 if modern else 0x20
            raw[extra_at:extra_at] = bytes(32)
            if modern:
                raw[64+8:64+16] = len(raw).to_bytes(8, 'big')
                raw[64+16:64+24] = len(raw).to_bytes(8, 'big')
                raw[64+24:64+28] = (224).to_bytes(4, 'big')
            with self.subTest(revision=revision):
                result = self.inspect(raw)
                self.assertFalse(result.records)
                self.assertEqual(result.errors[0]['code'], 'UnsupportedHeaderExtension')

    def test_additional_trace_extension_follows_edition_policy(self):
        for revision in PROFILES:
            modern = revision.startswith('3.')
            header = 192 if modern else 96
            raw = bytearray(record(revision, channels=1))
            raw[(96+27) if modern else (64+28)] = 2
            raw[header+9] = 2
            raw[header+52:header+52] = b'UNKNOWN_EXTENSION'.ljust(32, b'\0')
            if modern:
                raw[64+8:64+16] = len(raw).to_bytes(8, 'big')
                raw[64+16:64+24] = len(raw).to_bytes(8, 'big')
            with self.subTest(revision=revision):
                result = self.inspect(raw)
                if revision == '2.1':
                    self.assertEqual(result.errors, [])
                    np.testing.assert_array_equal(read_preview(result.records[0]).samples[0],
                                                  [0., 1., -2., 3.5, -1., 0.])
                else:
                    self.assertFalse(result.records)
                    self.assertEqual(result.errors[0]['code'], 'UnsupportedExtension')

    def test_legacy_channel_set_rejects_nonuniform_sample_lengths(self):
        for revision in ('2.0', '2.1'):
            raw = bytearray(record(revision, channels=2))
            second_trace = 96+20+32+6*4
            raw[second_trace+20+7:second_trace+20+10] = (5).to_bytes(3, 'big')
            del raw[-4:]
            with self.subTest(revision=revision):
                result = self.inspect(raw)
                self.assertFalse(result.records)
                self.assertEqual(result.errors[0]['code'], 'SampleCountConflict')

    def test_every_truncation_is_reported_for_each_revision(self):
        for revision in PROFILES:
            raw = record(revision, channels=1)
            for length in range(len(raw)):
                result = self.inspect(raw[:length])
                self.assertTrue(result.errors, f'{revision}: unreported truncation {length}')
                self.assertFalse(result.records, f'{revision}: unsafe record at {length}')

    def test_safe_prefix_and_unread_tail_are_separately_reported(self):
        prefix = record('2.0', channels=1)
        bad = bytearray(record('3.1', channels=1))
        bad[2] = 0xfa
        raw = prefix+bytes(bad)+record('2.1', channels=1)
        result = self.inspect(raw)
        self.assertEqual(len(result.records), 1)
        self.assertEqual(result.errors[0]['code'], 'InvalidBCD')
        report = result.report()
        self.assertEqual(report['summary']['safe_records'], 1)
        self.assertEqual(report['summary']['quarantined_regions'], 1)
        self.assertEqual(len(report['quarantine']), 1)
        tail = report['quarantine'][0]
        self.assertEqual(tail['start_offset'], len(prefix))
        self.assertEqual(tail['end_offset'], len(raw))
        # The valid-looking later bytes must not be recovered by heuristic
        # skipping or reinterpreted as an independently safe third record.
        self.assertEqual([r.revision for r in result.records], ['2.0'])

    def test_header_and_index_budgets_apply_to_every_revision(self):
        for revision in PROFILES:
            raw = record(revision, channels=3)
            for limits in (Limits(traces=2), Limits(header_bytes=63),
                           Limits(descriptors=0), Limits(indexed_traces=2)):
                with self.subTest(revision=revision, limits=limits):
                    result = self.inspect(raw, limits=limits)
                    self.assertFalse(result.records)
                    self.assertEqual(result.errors[0]['code'], 'ResourceLimit')

    def test_huge_sample_declarations_in_tiny_files_do_not_allocate(self):
        for revision in PROFILES:
            modern = revision.startswith('3.')
            raw = bytearray(record(revision, channels=1))
            if modern:
                n = 1_000_000
                raw[96+12:96+16] = n.to_bytes(4, 'big')
                raw[96+8:96+12] = (n*2000).to_bytes(4, 'big', signed=True)
                raw[192+20+24:192+20+28] = n.to_bytes(4, 'big')
                # Consistent declared boundaries, with a physically truncated
                # payload. Rev 3.0 checks GH3 against the CSD before trace I/O.
                declared_size = (192 + 20 + 32 + n * 4).to_bytes(8, 'big')
                raw[64+8:64+24] = declared_size * 2
            else:
                raw[96+20+7:96+20+10] = (0xffffff).to_bytes(3, 'big')
            with self.subTest(revision=revision):
                result = self.inspect(raw)
                self.assertFalse(result.records)
                self.assertEqual(result.errors[0]['code'], 'TruncatedSamples')


if __name__ == '__main__':
    unittest.main()
