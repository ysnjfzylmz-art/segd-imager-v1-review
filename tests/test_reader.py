import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest

import numpy as np
from segd_imager.io.segd.reader import inspect_file, read_preview, Limits, SegdError, natural_key, header_hex, SCHEMA
from tests.fixture_factory import record

ROOT = Path(__file__).resolve().parents[1]


class ReaderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.path = Path(self.tmp.name)/'input.segd'

    def tearDown(self):
        self.tmp.cleanup()

    def inspect(self, raw, **kwargs):
        self.path.write_bytes(raw)
        return inspect_file(self.path, **kwargs)

    def test_literal_samples_all_profiles(self):
        expected = [0., 1., -2., 3.5, -1., 0.]
        for revision, code in (('2.0', '8058'), ('2.1', '8058'), ('3.0', '8058'), ('3.1', '8058'), ('3.1', '9058')):
            with self.subTest(revision=revision, code=code):
                raw = record(revision, code, ffid=12)
                result = self.inspect(raw)
                self.assertEqual(result.errors, [])
                r = result.records[0]
                self.assertEqual((r.ffid, r.revision, r.format_code), (12, revision, code))
                self.assertEqual(len(r.traces), 3)
                p = read_preview(r)
                for a in p.samples:
                    np.testing.assert_array_equal(a, expected)
                    self.assertFalse(a.flags.writeable)
                    self.assertEqual(a.dtype, np.dtype('float64'))
                self.assertEqual(r.traces[0].dt, .002)
                self.assertEqual(r.traces[0].t0, 0.)
                self.assertEqual(self.path.read_bytes(), raw)

    def test_manifest_fixtures(self):
        manifest = json.loads((ROOT/'fixtures/manifest.json').read_text(encoding='utf-8'))
        ids = {f['fixture_id'] for f in manifest['fixtures']}
        self.assertEqual(len(ids), len(manifest['fixtures']))
        self.assertIn('SYN-30-OPTIONAL', ids)
        for profile in SCHEMA['profiles'].values():
            self.assertTrue(set(profile['fixture_ids']) <= ids)
            self.assertTrue(set(profile.get('optional_header_layout', {}).get('fixture_ids', ())) <= ids)
        for f in manifest['fixtures']:
            with self.subTest(fixture=f['fixture_id']):
                path = ROOT/f['local_source']
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), f['sha256'])
                result = inspect_file(path, reader_profile='rev1-duration-8058' if f['profile_id']=='rev1-duration-8058' else 'auto')
                self.assertEqual(result.errors, [])
                expected = f['expected']
                self.assertEqual(len(result.records), expected['records'])
                self.assertEqual([r.ffid for r in result.records], expected['ffids'])
                self.assertTrue(all(len(r.traces) == expected['traces_per_record'] for r in result.records))
                self.assertTrue(all(t.nsamples == expected['samples_per_trace']
                                    and t.dt == expected['dt_seconds']
                                    for r in result.records for t in r.traces))
                if 'trace_data_offsets' in expected:
                    item, = result.records
                    self.assertEqual(item.metadata['header_bytes'], expected['header_bytes'])
                    self.assertEqual([t.data_offset for t in item.traces], expected['trace_data_offsets'])
                    self.assertEqual([t.t0 for t in item.traces], expected['trace_t0_seconds'])

    def test_multirecord_duplicate_ffid_uid_and_offsets(self):
        one = record(ffid=42)
        r = self.inspect(one+one)
        self.assertEqual(r.errors, [])
        self.assertEqual([s.offset for s in r.records], [0, len(one)])
        self.assertNotEqual(r.records[0].uid, r.records[1].uid)
        self.assertEqual(r.records[0].uid, inspect_file(self.path).records[0].uid)

    def test_multiscan(self):
        r = self.inspect(record('2.1', scans=2))
        self.assertEqual(r.errors, [])
        self.assertEqual(len(r.records[0].traces), 6)

    def test_partial_file_preserves_only_safe_records(self):
        r = self.inspect(record()+record()[:-1])
        self.assertEqual(len(r.records), 1)
        self.assertEqual(r.errors[0]['code'], 'TruncatedSamples')

    def test_bad_bcd(self):
        data = bytearray(record())
        data[2] = 0xfa
        r = self.inspect(data)
        self.assertEqual(r.errors[0]['code'], 'InvalidBCD')
        self.assertEqual(r.records, [])

    def test_unsupported_revision_and_codec(self):
        for index, value, expected in ((42, 4, 'UnsupportedRevision'), (3, 0x99, 'UnsupportedCodec')):
            data = bytearray(record())
            data[index] = value
            self.assertEqual(self.inspect(data).errors[0]['code'], expected)

    def test_empty_and_every_truncation(self):
        raw = record(channels=1)
        for n in range(len(raw)):
            result = self.inspect(raw[:n])
            self.assertTrue(result.errors, f'Unreported truncation: {n}')
            self.assertFalse(result.records)

    def test_size_conflict(self):
        raw = bytearray(record())
        raw[79] ^= 1
        self.assertEqual(self.inspect(raw).errors[0]['code'], 'LengthConflict')

    def test_resource_limits(self):
        raw = record(channels=3)
        self.assertEqual(self.inspect(raw, limits=Limits(traces=2)).errors[0]['code'], 'ResourceLimit')
        self.assertEqual(self.inspect(raw, limits=Limits(header_bytes=100)).errors[0]['code'], 'ResourceLimit')
        self.assertEqual(self.inspect(raw+raw, limits=Limits(records=1)).errors[0]['code'], 'ResourceLimit')
        self.assertEqual(self.inspect(raw+raw, limits=Limits(indexed_traces=3)).errors[0]['code'], 'ResourceLimit')
        self.assertEqual(self.inspect(raw, limits=Limits(descriptors=0)).errors[0]['code'], 'ResourceLimit')

    def test_end_time_conflict(self):
        raw = bytearray(record())
        raw[96+11] ^= 1
        self.assertEqual(self.inspect(raw).errors[0]['code'], 'TimingConflict')

    def test_preview_budget_and_nonfinite(self):
        r = self.inspect(record(values=(0., float('nan'), float('inf'), -4., 0., 1.)))
        p = read_preview(r.records[0], Limits(preview_traces=2, preview_samples=4, preview_bytes=32))
        self.assertEqual(len(p.samples), 1)
        self.assertTrue(p.truncated_samples)
        self.assertEqual(p.total_traces, 3)
        self.assertTrue(np.isnan(p.samples[0][1]))

    def test_source_changed(self):
        r = self.inspect(record()).records[0]
        self.path.write_bytes(self.path.read_bytes()+b'0')
        with self.assertRaisesRegex(SegdError, 'Kaynak değişti'):
            read_preview(r)
        with self.assertRaises(SegdError):
            header_hex(r)

    def test_cancel(self):
        cancel = Event()
        cancel.set()
        r = self.inspect(record(), cancel=cancel)
        self.assertTrue(r.cancelled)
        self.assertEqual(r.records, [])

    def test_timing_skew_extensions_and_descriptor_type(self):
        raw = record()
        for offset, value, code in ((192+10, 1, 'UnsupportedTiming'), (192+9, 2, 'InvalidHeader'),
                                    (96+31, 0, 'InvalidHeader')):
            data = bytearray(raw)
            data[offset] = value
            self.assertEqual(self.inspect(data).errors[0]['code'], code)

    def test_negative_start_time(self):
        r = self.inspect(record(t0_us=-16000)).records[0]
        self.assertEqual(r.traces[0].t0, -.016)
        self.assertEqual(read_preview(r).traces[0].dt, .002)

    def test_flags_trailer_are_not_exclusions(self):
        raw = bytearray(record(trailer=1))
        raw[192+11] = 2
        r = self.inspect(raw).records[0]
        self.assertEqual(len(read_preview(r).samples), 3)
        self.assertEqual(len(r.warnings), 3)
        self.assertEqual(r.traces[0].edit_code, 2)

    def test_natural_order(self):
        self.assertEqual(sorted(['s10', 's2', 's1'], key=natural_key), ['s1', 's2', 's10'])


if __name__ == '__main__':
    unittest.main()
