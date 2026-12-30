"""SYN-30-OPTIONAL: independent SEG-D 3.0 extension and boundary fixtures."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from segd_imager.io.segd.reader import Limits, inspect_file, read_preview
from tests.fixture_factory import REV3_OPTIONAL_SAMPLES as SAMPLES
from tests.fixture_factory import REV3_OPTIONAL_TIME_ZERO as TIME_ZERO
from tests.fixture_factory import record, rev3_optional_record, rev3_wide_mixed_record


class Rev3ExtensionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'extended.segd'

    def inspect(self, raw, **kwargs):
        self.path.write_bytes(raw)
        return inspect_file(self.path, **kwargs)

    def test_timestamped_extensions_with_direct_and_expanded_general_counts(self):
        for expanded, header_bytes in ((False, 288), (True, 960)):
            with self.subTest(expanded=expanded):
                raw = rev3_optional_record(expanded=expanded)
                result = self.inspect(raw)
                self.assertEqual(result.errors, [])
                item, = result.records
                self.assertEqual((item.revision, item.format_code, item.ffid), ('3.0', '8058', 120_345))
                self.assertEqual(item.end, len(raw))
                self.assertEqual(item.metadata['header_bytes'], header_bytes)
                self.assertEqual([t.number for t in item.traces], [1, 2])
                self.assertEqual([t.data_offset for t in item.traces], [header_bytes + 148, header_bytes + 320])
                self.assertEqual([t.dt for t in item.traces], [.002, .002])
                np.testing.assert_allclose([t.t0 for t in item.traces], [-.000375, .001125], rtol=0., atol=1e-12)
                self.assertTrue(all(t.timing_known for t in item.traces))
                np.testing.assert_array_equal(read_preview(item).samples, [SAMPLES, np.asarray(SAMPLES) * 2])
                self.assertEqual(self.path.read_bytes(), raw)

    def test_opaque_extensions_preserve_channel_set_timing(self):
        raw = bytearray(rev3_optional_record(timestamp=False, t0_us=-16_000))
        # Sensor Info is a standard optional block and contains no trace clock.
        raw[288 + 20 + 95] = 0x41
        result = self.inspect(raw)
        self.assertEqual(result.errors, [])
        item, = result.records
        self.assertEqual([t.t0 for t in item.traces], [-.016, -.016])
        np.testing.assert_array_equal(read_preview(item).samples[1], np.asarray(SAMPLES) * 2)

    def test_receiver_identifiers_decode_signed_and_fractional_fields(self):
        for revision in ('3.0', '3.1'):
            with self.subTest(revision=revision):
                raw = bytearray(record(revision))
                first = 192 + 20
                second = first + 20 + 32 + 6 * 4
                raw[first:first+3] = (-12).to_bytes(3, 'big', signed=True)
                raw[first+3:first+6] = (1001).to_bytes(3, 'big', signed=True)
                raw[first+10:first+20] = b'\xff' * 10  # Unused without either sentinel.
                raw[second:second+6] = b'\xff' * 6
                raw[second+10:second+15] = (-49152).to_bytes(5, 'big', signed=True)
                raw[second+15:second+20] = (204816384).to_bytes(5, 'big', signed=True)
                result = self.inspect(raw)
                self.assertEqual(result.errors, [])
                item, = result.records
                identifiers = [(t.receiver_line, t.receiver_station) for t in item.traces]
                expected = [(-12., 1001.), (-.75, 3125.25), (None, None)]
                self.assertEqual(identifiers, expected)

    def test_revision_31_timestamp_and_optional_headers_are_automatic(self):
        raw = rev3_optional_record(revision='3.1', expanded=True)
        result = self.inspect(raw)
        self.assertEqual(result.errors, [])
        item, = result.records
        self.assertEqual((item.revision, item.end), ('3.1', len(raw)))
        np.testing.assert_allclose([t.t0 for t in item.traces], [-.000375, .001125], atol=1e-12)
        np.testing.assert_array_equal(read_preview(item).samples, [SAMPLES, np.asarray(SAMPLES) * 2])

    def test_wide_mixed_channel_sets_page_all_seismic_traces(self):
        raw = rev3_wide_mixed_record()
        result = self.inspect(raw)
        self.assertEqual(result.errors, [])
        self.assertEqual(result.quarantine, [])
        item, = result.records
        self.assertEqual((item.revision, item.format_code, item.ffid), ('3.0', '8058', 701))
        self.assertEqual(item.end, len(raw))
        self.assertEqual(item.end, 2_880 + 723 * 8_596)
        self.assertEqual(item.metadata['header_bytes'], 2880)
        self.assertEqual(item.metadata['general_header_blocks'], 80)
        self.assertEqual(item.metadata['channel_sets_per_scan'], 2)
        self.assertEqual(len(item.traces), 723)
        self.assertEqual([(t.channel_set, t.channel_type, t.number) for t in item.traces[:3]],
                         [(1, 0x70, number) for number in range(1, 4)])
        self.assertEqual([t.data_offset for t in item.traces], [3284 + 8_596 * i for i in range(723)])
        self.assertEqual({(t.nsamples, t.dt, t.t0, t.timing_known) for t in item.traces},
                         {(2048, .002, 0., True)})
        self.assertEqual({t.receiver_line for t in item.traces[3:]}, {901.})
        self.assertEqual([t.receiver_station for t in item.traces[3:]],
                         [*range(1001, 1341), *range(1343, 1723)])
        self.assertEqual([(t.receiver_line, t.receiver_station) for t in item.traces[:3]],
                         [(None, None)] * 3)

        numbers, page_lengths, edited_numbers = [], [], []
        for start in range(0, 720, 96):
            preview = read_preview(item, trace_start=start)
            self.assertEqual((preview.trace_start, preview.total_traces), (start, 720))
            self.assertFalse(preview.truncated_samples)
            page_lengths.append(len(preview.samples))
            for trace, values in zip(preview.traces, preview.samples, strict=True):
                number = trace.number
                numbers.append(number)
                self.assertEqual((trace.channel_set, trace.channel_type), (2, 0x10))
                self.assertFalse(values.flags.writeable)
                expected = np.zeros(2048)
                if 80 <= number < 210:
                    self.assertEqual(trace.edit_code, 3)
                    edited_numbers.append(number)
                else:
                    self.assertEqual(trace.edit_code, 0)
                    expected[[0, 1, -1]] = [number, -number, number * .25]
                np.testing.assert_array_equal(values, expected)
        self.assertEqual(numbers, list(range(1, 721)))
        self.assertEqual(edited_numbers, list(range(80, 210)))
        self.assertEqual(page_lengths, [96] * 7 + [48])
        self.assertEqual(self.path.read_bytes(), raw)

    def test_wide_mixed_channel_sets_quarantine_a_damaged_tail(self):
        raw = rev3_wide_mixed_record()
        wrong_extension_count = bytearray(raw)
        wrong_extension_count[2656 + 27] = 11  # Second CSD alone cannot fit GH3's byte count.
        for data, code in ((raw[:-1], 'TruncatedSamples'), (wrong_extension_count, 'LengthConflict')):
            with self.subTest(code=code):
                result = self.inspect(data)
                self.assertEqual(result.records, [])
                self.assertEqual([error['code'] for error in result.errors], [code])
                self.assertEqual(result.quarantine[0]['end_offset'], len(data))

    def test_zero_is_a_valid_relative_trace_timestamp(self):
        result = self.inspect(rev3_optional_record(time_zero=0, timestamps=(0, -375)))
        self.assertEqual(result.errors, [])
        item, = result.records
        self.assertEqual([t.t0 for t in item.traces], [0., -.000375])
        self.assertTrue(all(t.timing_known for t in item.traces))

    def test_maximum_trace_extension_count(self):
        result = self.inspect(rev3_optional_record(extra_trace_blocks=251))
        self.assertEqual(result.errors, [])
        item, = result.records
        self.assertEqual(item.traces[0].data_offset, 288 + 20 + 255 * 32)
        np.testing.assert_array_equal(read_preview(item).samples[0], SAMPLES)

    def test_signed_first_word_is_added_to_timestamp_once(self):
        result = self.inspect(rev3_optional_record(first_word=-128))  # -0.5 ms.
        self.assertEqual(result.errors, [])
        item, = result.records
        np.testing.assert_allclose([t.t0 for t in item.traces], [-.000875, .000625], rtol=0., atol=1e-12)

    def test_absolute_timestamps_support_signed_values_across_gps_epoch(self):
        result = self.inspect(rev3_optional_record(time_zero=-100, timestamps=(-475, 1025)))
        self.assertEqual(result.errors, [])
        item, = result.records
        self.assertEqual([t.t0 for t in item.traces], [-.000375, .001125])

    def test_edited_absolute_zero_timestamp_preserves_unverified_trace(self):
        result = self.inspect(rev3_optional_record(timestamps=(TIME_ZERO + 1125, 0), trace_edits=(0, 3)))
        self.assertEqual(result.errors, [])
        item, = result.records
        self.assertEqual([(t.number, t.edit_code, t.timing_known) for t in item.traces], [(1, 0, True), (2, 3, False)])
        self.assertEqual([t.t0 for t in item.traces], [.001125, 0.])
        np.testing.assert_array_equal(read_preview(item).samples[1], np.zeros(6))

    def test_inconsistent_boundaries_are_quarantined_after_safe_record(self):
        valid = record('3.0', channels=1)
        original = rev3_optional_record()
        for offset, value, code in (
            (88, 1, 'LengthConflict'),                 # GH3 declared header length.
            (160 + 27, 3, 'LengthConflict'),           # CSD count would change data size.
            (288 + 9, 3, 'InvalidHeader'),             # CSD/THE count mismatch.
            (288 + 20 + 31, 0xb7, 'InvalidHeader'),    # Mandatory first THE is missing.
            (96 + 31, 0x90, 'UnsupportedHeaderExtension'),        # Reserved general block.
            (288 + 20 + 63, 0x90, 'UnsupportedExtension'),        # Reserved trace block.
        ):
            with self.subTest(offset=offset):
                malformed = bytearray(original)
                malformed[offset] = value
                result = self.inspect(valid + malformed)
                self.assertEqual([r.end for r in result.records], [len(valid)])
                self.assertEqual([error['code'] for error in result.errors], [code])
                self.assertEqual(result.quarantine[0]['start_offset'], len(valid))
                self.assertEqual(result.quarantine[0]['end_offset'], len(valid) + len(malformed))

    def test_inconsistent_timestamp_sources_are_quarantined(self):
        raw = rev3_optional_record()
        for offset, value, code in (
            (288 + 20 + 95, 0xb7, 'TimingConflict'),   # Timestamp mode missing 0x42.
            (288 + 20 + 63, 0x42, 'InvalidHeader'),    # Timestamp mode duplicate 0x42.
            (288 + 20 + 63, 0x40, 'UnsupportedExtension'),  # Repeated mandatory THE #1.
            (160 + 11, 1, 'TimingConflict'),          # Nonzero CSD TE together with 0x42.
            (93, 1, 'InvalidHeader'),                # Relative mode requires zero GH3 time zero.
            (93, 2, 'InvalidHeader'),                # Reserved relative-time-mode value.
        ):
            with self.subTest(offset=offset, value=value):
                malformed = bytearray(raw)
                malformed[offset] = value
                result = self.inspect(malformed)
                self.assertEqual(result.records, [])
                self.assertEqual([error['code'] for error in result.errors], [code])
                self.assertEqual(result.quarantine[0]['end_offset'], len(raw))

    def test_truncation_and_header_budget_are_enforced(self):
        raw = rev3_optional_record(expanded=True)
        for size in (831, 959, 1107, len(raw) - 1):
            with self.subTest(size=size):
                result = self.inspect(raw[:size])
                self.assertEqual(result.records, [])
                self.assertEqual(len(result.errors), 1)
                self.assertEqual(result.quarantine[0]['end_offset'], size)
        for cap in (831, 959):
            result = self.inspect(raw, limits=Limits(header_bytes=cap))
            self.assertEqual(result.records, [])
            self.assertEqual(result.errors[0]['code'], 'ResourceLimit')


if __name__ == '__main__':
    unittest.main()
