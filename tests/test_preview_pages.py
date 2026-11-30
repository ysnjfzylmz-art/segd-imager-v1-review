"""Bounded contiguous decoded pages; this is not a SEG-D revision fixture.

The indexed Record and its guard-separated sample blocks are constructed here
independently of the SEG-D parser, so page order and byte addressing have known
answers. Existing standard fixtures continue to test header interpretation.
"""
from dataclasses import replace
import hashlib
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

import numpy as np

from segd_imager.io.segd import reader
from segd_imager.io.segd.reader import Limits, Record, SegdError, Trace, read_preview


class PreviewPageTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.path = Path(self.tmp.name)/'independent-sample-blocks.bin'

    def tearDown(self):
        self.tmp.cleanup()

    def indexed_fixture(self, count=1000, nsamples=64, code='8058'):
        payload = bytearray(b'PAGE_FIXTURE_NOT_A_SEGD_HEADER\0')
        traces, expected = [], []
        endian = '<' if code == '9058' else '>'
        for ordinal in range(count):
            payload.extend(f'guard-{ordinal:04d}'.encode('ascii')+b'\xde\xad')
            offset = len(payload)
            values = [ordinal*.125+k*.002 for k in range(nsamples)]
            if ordinal == 1 and nsamples > 17:
                values[17] = -1_000_000.
            payload.extend(struct.pack(endian+str(nsamples)+'f', *values))
            payload.extend(b'\xbe\xef')
            expected.append(np.asarray(values, dtype=np.float32).astype(np.float64))
            traces.append(Trace(number=11+ordinal*3, channel_set=2, channel_type=0x10,
                                data_offset=offset, nsamples=nsamples, dt=.001,
                                t0=.00054296875, edit_code=0))
        self.path.write_bytes(payload)
        record = Record(str(self.path), 0, len(payload), 1, 4557, '3.1', code,
                        1, 'independent-page-record', reader.fingerprint(self.path), traces)
        return record, expected, hashlib.sha256(payload).hexdigest()

    def assert_source_unchanged(self, digest):
        self.assertEqual(hashlib.sha256(self.path.read_bytes()).hexdigest(), digest)

    def test_all_1000_traces_have_contiguous_coverage_and_known_bad_trace(self):
        record, expected, digest = self.indexed_fixture()
        numbers, page_lengths, bad_trace_hits = [], [], []
        start = 0
        while start < len(expected):
            preview = read_preview(record, trace_start=start)
            self.assertEqual(preview.trace_start, start)
            self.assertEqual(preview.total_traces, 1000)
            self.assertFalse(preview.truncated_samples)
            self.assertEqual(preview.record_uid, record.uid)
            self.assertGreater(len(preview.samples), 0)
            page_lengths.append(len(preview.samples))
            for position, (trace, values) in enumerate(zip(preview.traces, preview.samples)):
                ordinal = start+position
                self.assertIs(trace, record.traces[ordinal])
                np.testing.assert_array_equal(values, expected[ordinal])
                self.assertEqual(values.dtype, np.dtype('float64'))
                self.assertFalse(values.flags.writeable)
                with self.assertRaises(ValueError):
                    values[0] = 0.
                if np.min(values) < -999_999.:
                    bad_trace_hits.append(ordinal)
                numbers.append(trace.number)
            self.assertLessEqual(sum(a.nbytes for a in preview.samples), 32*1024*1024)
            start = preview.trace_start+len(preview.samples)
        self.assertEqual(page_lengths, [96]*10+[40])
        self.assertEqual(numbers, [trace.number for trace in record.traces])
        self.assertEqual(len(set(numbers)), 1000)
        self.assertEqual(bad_trace_hits, [1])
        self.assert_source_unchanged(digest)

    def test_byte_budget_shortens_pages_without_gaps_or_duplicate_traces(self):
        record, expected, digest = self.indexed_fixture(count=13)
        limits = Limits(preview_traces=96, preview_bytes=64*8*2+31)
        collected, starts = [], []
        start = 0
        while start < len(expected):
            preview = read_preview(record, limits, trace_start=start)
            starts.append(preview.trace_start)
            self.assertGreater(len(preview.samples), 0)
            self.assertLessEqual(len(preview.samples), 2)
            self.assertLessEqual(sum(a.nbytes for a in preview.samples), limits.preview_bytes)
            collected.extend(preview.samples)
            start = preview.trace_start+len(preview.samples)
        self.assertEqual(starts, [0, 2, 4, 6, 8, 10, 12])
        self.assertEqual(len(collected), len(expected))
        for actual, answer in zip(collected, expected):
            np.testing.assert_array_equal(actual, answer)
        self.assert_source_unchanged(digest)

    def test_endianness_offsets_and_sample_prefix_limit_are_preserved(self):
        for code in ('8058', '9058'):
            with self.subTest(code=code):
                record, expected, digest = self.indexed_fixture(count=9, code=code)
                preview = read_preview(record, Limits(preview_traces=3, preview_samples=19),
                                       trace_start=1)
                self.assertEqual(preview.trace_start, 1)
                self.assertEqual(preview.total_traces, 9)
                self.assertTrue(preview.truncated_samples)
                self.assertEqual(preview.traces, record.traces[1:4])
                for actual, answer in zip(preview.samples, expected[1:4]):
                    np.testing.assert_array_equal(actual, answer[:19])
                self.assertEqual(preview.samples[0][17], -1_000_000.)
                self.assert_source_unchanged(digest)

    def test_default_long_trace_still_reports_only_first_20000_samples(self):
        record, expected, digest = self.indexed_fixture(count=1, nsamples=20003)
        preview = read_preview(record)
        self.assertTrue(preview.truncated_samples)
        self.assertEqual(preview.traces[0].nsamples, 20003)
        self.assertEqual(len(preview.samples[0]), 20000)
        np.testing.assert_array_equal(preview.samples[0], expected[0][:20000])
        self.assertFalse(preview.samples[0].flags.writeable)
        self.assert_source_unchanged(digest)

    def test_page_start_is_in_eligible_order_and_auxiliary_fallback_stays_explicit(self):
        record, expected, digest = self.indexed_fixture(count=18)
        record.traces = [replace(trace, channel_type=0x20 if i % 3 == 0 else 0x10)
                         for i, trace in enumerate(record.traces)]
        eligible = [i for i in range(18) if i % 3]
        preview = read_preview(record, Limits(preview_traces=4), trace_start=3)
        self.assertEqual(preview.total_traces, 12)
        self.assertEqual(preview.trace_start, 3)
        for trace, actual, ordinal in zip(preview.traces, preview.samples, eligible[3:7]):
            self.assertIs(trace, record.traces[ordinal])
            np.testing.assert_array_equal(actual, expected[ordinal])
        record.traces = [replace(trace, channel_type=0x20) for trace in record.traces]
        fallback = read_preview(record, Limits(preview_traces=2), trace_start=7)
        self.assertEqual(fallback.total_traces, 18)
        self.assertEqual(fallback.traces, record.traces[7:9])
        self.assertTrue(all(trace.channel_type == 0x20 for trace in fallback.traces))
        self.assert_source_unchanged(digest)

    def test_invalid_start_is_controlled_and_numpy_integer_is_accepted(self):
        record, _, digest = self.indexed_fixture(count=4)
        for start in (-1, 4, 1000, 1.5, 0., True, False, '0', None, np.nan):
            with self.subTest(start=start):
                with self.assertRaises(ValueError):
                    read_preview(record, trace_start=start)
        self.assertEqual(read_preview(record, trace_start=np.int64(3)).trace_start, 3)
        self.assert_source_unchanged(digest)

    def test_empty_eligible_record_has_only_zero_start(self):
        record, _, digest = self.indexed_fixture(count=2)
        record.traces = [replace(trace, nsamples=0) for trace in record.traces]
        preview = read_preview(record)
        self.assertEqual((preview.trace_start, preview.total_traces), (0, 0))
        self.assertEqual(preview.samples, [])
        self.assertEqual(preview.traces, [])
        with self.assertRaises(ValueError):
            read_preview(record, trace_start=1)
        self.assert_source_unchanged(digest)

    def test_budget_cannot_return_an_empty_page_that_stalls_navigation(self):
        record, _, digest = self.indexed_fixture(count=2)
        for limits in (Limits(preview_bytes=7), Limits(preview_bytes=64*8-1),
                       Limits(preview_traces=0), Limits(preview_samples=0)):
            with self.subTest(limits=limits):
                with self.assertRaises(SegdError) as caught:
                    read_preview(record, limits)
                self.assertEqual(caught.exception.code, 'ResourceLimit')
        self.assert_source_unchanged(digest)

    def test_cancellation_before_and_during_page_is_controlled(self):
        record, _, digest = self.indexed_fixture(count=5)
        cancel = Event()
        cancel.set()
        with self.assertRaises(SegdError) as caught:
            read_preview(record, cancel=cancel, trace_start=1)
        self.assertEqual(caught.exception.code, 'Cancelled')
        cancel.clear()
        original = reader._read

        def cancel_after_read(*args):
            answer = original(*args)
            cancel.set()
            return answer

        with patch.object(reader, '_read', side_effect=cancel_after_read) as reading:
            with self.assertRaises(SegdError) as caught:
                read_preview(record, cancel=cancel)
        self.assertEqual(caught.exception.code, 'Cancelled')
        self.assertEqual(reading.call_count, 1)
        self.assert_source_unchanged(digest)

    def test_source_change_before_and_during_page_is_rejected(self):
        record, _, _ = self.indexed_fixture(count=5)
        with self.path.open('ab') as source:
            source.write(b'changed')
        with self.assertRaises(SegdError) as caught:
            read_preview(record, trace_start=2)
        self.assertEqual(caught.exception.code, 'SourceChanged')
        record, _, _ = self.indexed_fixture(count=5)
        original = reader._read

        def append_during_read(*args):
            answer = original(*args)
            with self.path.open('ab') as source:
                source.write(b'changed')
            return answer

        with patch.object(reader, '_read', side_effect=append_during_read):
            with self.assertRaises(SegdError) as caught:
                read_preview(record, Limits(preview_traces=2), trace_start=2)
        self.assertEqual(caught.exception.code, 'SourceChanged')


if __name__ == '__main__':
    unittest.main()
