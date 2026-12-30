"""Independent layout fixtures for documented Sercel land shot exports."""
from hashlib import sha256
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from segd_imager.io.segd.reader import inspect_file, read_preview
from tests.fixture_factory import record


VALUES = (3.25, -4., 0.5, 1.)


def legacy_shot(revision=1, *, ffid=b'\0\x41', wide=False, values=VALUES, base_interval=32,
                project_header=b'', padded_sets=False):
    """428XL Vol. 2 pp. 11–16 and 24–26, or SEG-D 2.1 §§7.1–7.6."""
    g1, g2, g3 = bytearray(32), bytearray(32), bytearray(32)
    g1[:4] = ffid + b'\x80\x58'
    g1[11], g1[16], g1[22] = 0x20, 0x13, base_interval
    external_blocks = max(1, (len(project_header) + 31) // 32)
    g1[25:32] = b'\x8f\xff\x01\x02\0\x16' + bytes.fromhex(f'{external_blocks:02d}')
    duration_ms = (len(values) - 1) * base_interval // 16
    g2[10:12] = bytes((revision, int(revision == 2)))
    g2[14:17] = duration_ms.to_bytes(3, 'big')
    g2[18], g3[18] = 2, 3
    header = bytearray(g1 + g2 + g3)
    for group, kind, count in ((1, 9, 1), (2, 1, 2)):
        cs = bytearray(32)
        cs[0:2] = bytes((1, group))
        cs[4:6] = (duration_ms // 2).to_bytes(2, 'big')
        cs[8:11] = bytes((0, count, kind << 4))
        cs[28] = 7
        header.extend(cs)
    if padded_sets:
        header[28] = 0x16
        header.extend(bytes(14 * 32))
    header.extend(bytes(16 * 32) + project_header.ljust(external_blocks * 32, b' '))

    data = bytearray(header)
    for group, line, station, trace_id in ((1, 0, 0, 1), (2, 101, 250, 2), (2, 102, 251, 3)):
        th, extensions = bytearray(20), bytearray(7 * 32)
        th[:6] = ffid + bytes((1, group, 0, trace_id))
        th[9] = 7
        if wide and trace_id == 3:
            th[4:6] = b'\xff\xff'
            extensions[60:64] = (12000).to_bytes(4, 'big')
        extensions[0:3] = line.to_bytes(3, 'big', signed=True)
        extensions[3:6] = station.to_bytes(3, 'big', signed=True)
        extensions[6] = 1
        extensions[7:10] = len(values).to_bytes(3, 'big')
        if revision == 2 and trace_id == 3:
            extensions[3:6] = b'\xff\xff\xff'
            extensions[15:20] = int(251.5 * 65536).to_bytes(5, 'big', signed=True)
        data.extend(th + extensions + struct.pack(f'>{len(values)}f', *values))
    return data


def storage_label(*, revision=b'SD2.1', mode=b'RECORD', maximum=0):
    label = bytearray(b' ' * 128)
    label[4:15] = revision + mode
    label[15:19] = b'B2  ' if revision.startswith(b'SD3') else b'B1  '
    label[19:29] = f'{maximum:10d}'.encode()
    return label


def modern_shot(revision, land, system_type, *, values=VALUES, channels=2, dt_us=2000,
                project_header=b''):
    raw = bytearray(record(revision, channels=channels, values=values, dt_us=dt_us))
    raw[11], raw[16] = (raw[11] & 15) | 0x40, 0x13
    b0, d2 = bytearray(32), bytearray(32)
    b0[:20] = b'land'.ljust(20)
    b0[20:23] = bytes(land)
    b0[31] = 0xb0
    d2[:4] = struct.pack('>HH', 1, system_type)
    d2[31] = 0xd2
    raw[96:96] = b0 + d2
    external_blocks = (len(project_header) + 31) // 32
    raw[31] = bytes.fromhex(f'{external_blocks:02d}')[0]
    header_end = 256
    raw[header_end:header_end] = project_header.ljust(external_blocks * 32, b' ')
    for start, length in ((72, 8), (80, 8), (88, 4)):
        declared = int.from_bytes(raw[start:start+length], 'big')
        raw[start:start+length] = (declared + 64 + 32 * external_blocks).to_bytes(length, 'big')
    return raw


class SercelLandTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'recorder_export'

    def inspect(self, data, **kwargs):
        self.path.write_bytes(data)
        return inspect_file(self.path, **kwargs)

    def test_428xl_rev1_opens_automatically_with_receiver_lines(self):
        raw = legacy_shot(wide=True)
        result = self.inspect(raw)
        self.assertEqual(result.errors, [])
        shot, = result.records
        self.assertEqual((shot.revision, shot.format_code, shot.ffid), ('1.0', '8058', 41))
        self.assertEqual(shot.metadata['profile'], 'sercel-legacy-1.0-8058')
        self.assertEqual([(t.receiver_line, t.receiver_station, t.number) for t in shot.traces[1:]],
                         [(101., 250., 2), (102., 251., 12000)])
        self.assertEqual((shot.traces[1].dt, shot.traces[1].t0, shot.end), (.002, 0., len(raw)))
        preview = read_preview(shot, receiver_lines=(102.,))
        self.assertEqual(preview.total_traces, 1)
        np.testing.assert_array_equal(preview.samples[0], VALUES)
        self.assertEqual(sha256(self.path.read_bytes()).digest(), sha256(raw).digest())

    def test_428xl_zero_filled_tail_keeps_the_declared_header_and_trace_offsets(self):
        plain = legacy_shot()
        shot, = self.inspect(legacy_shot(padded_sets=True)).records
        self.assertEqual(shot.metadata['unused_channel_set_slots'], 14)
        self.assertEqual(shot.metadata['channel_sets_per_scan'], 16)
        self.assertEqual(shot.metadata['header_bytes'], 96 + 16 * 32 + 17 * 32)
        self.assertEqual(shot.traces[0].header_offset, shot.metadata['header_bytes'])
        self.assertEqual(shot.end, len(plain) + 14 * 32)
        self.assertEqual([trace.channel_set for trace in shot.traces], [1, 2, 2])
        np.testing.assert_array_equal(read_preview(shot).samples, [VALUES, VALUES])

    def test_zero_filled_tail_does_not_mask_nonpadding_descriptors_or_other_profiles(self):
        nonzero = legacy_shot(padded_sets=True)
        nonzero[191] = 1
        nontrailing = legacy_shot(padded_sets=True)
        nontrailing[192:194] = b'\x01\x04'
        other_revision = legacy_shot(2, padded_sets=True)
        for raw, offset in ((nonzero, 160), (nontrailing, 192), (other_revision, 160)):
            with self.subTest(offset=offset):
                result = self.inspect(raw)
                self.assertEqual(result.records, [])
                self.assertEqual([(error['code'], error['offset']) for error in result.errors],
                                 [('InvalidHeader', offset)])

    def test_rev21_storage_label_and_multiple_records(self):
        first = legacy_shot(2)
        second = legacy_shot(2, ffid=b'\0\x42')
        label = storage_label(mode=b'FIXREC', maximum=len(first))
        result = self.inspect(label + first + second)
        self.assertEqual(result.errors, [])
        self.assertEqual([r.offset for r in result.records], [128, 128 + len(first)])
        self.assertEqual([r.ffid for r in result.records], [41, 42])
        self.assertEqual(result.records[0].metadata['storage_unit_label']['structure'], 'FIXREC')
        self.assertEqual(result.records[1].traces[2].receiver_station, 251.5)
        np.testing.assert_array_equal(read_preview(result.records[1]).samples[0], VALUES)

    def test_container_and_recorder_errors_are_explicit(self):
        invalid_label = storage_label()
        invalid_label[9:15] = b'RODE  '
        mismatched = storage_label(revision=b'SD2.0') + legacy_shot(2)
        short_record = legacy_shot()[:-4]
        broken = legacy_shot()
        broken[19] = 0x10
        future = modern_shot('3.1', (2, 1, 0), 13)
        future[42] = 4
        for raw, code in ((invalid_label, 'InvalidStorageLabel'), (mismatched, 'StorageRevisionConflict'),
                          (short_record, 'TruncatedSamples'), (broken, 'UnsupportedProfile'),
                          (future, 'UnsupportedRevision')):
            with self.subTest(code=code):
                result = self.inspect(raw)
                self.assertEqual(result.records, [])
                self.assertEqual(result.errors[0]['code'], code)
                self.assertTrue(result.quarantine)

    def test_rev31_disk_stream_label_is_not_a_one_byte_record_limit(self):
        raw = modern_shot('3.1', (2, 1, 0), 13)
        result = self.inspect(storage_label(revision=b'SD3.1', maximum=1) + raw)
        self.assertEqual(result.errors, [])
        shot, = result.records
        self.assertEqual((shot.offset, shot.end), (128, 128 + len(raw)))
        self.assertTrue(shot.metadata['storage_unit_label']['byte_stream'])
        np.testing.assert_array_equal(read_preview(shot).samples[0], VALUES)

    def test_rev3_says_what_the_standard_and_sercel_headers_say(self):
        cases = (('3.0', (1, 1, 0), 10, '508XT'), ('3.1', (2, 1, 0), 13, '528'),
                 ('3.0', (2, 1, 0), 13, '528'))
        for revision, land, system, name in cases:
            with self.subTest(revision=revision, land=land):
                result = self.inspect(modern_shot(revision, land, system))
                self.assertEqual(result.errors, [])
                shot, = result.records
                self.assertEqual(shot.revision, revision)
                self.assertEqual(shot.metadata['sercel_writer_model'], name)
                self.assertEqual(shot.metadata['sercel_profile'], f'Land {land[0]}.1.0')
                self.assertEqual(any('GH2 Rev 3.0 bulundu' in w for w in shot.warnings),
                                 name == '528' and revision == '3.0')
                np.testing.assert_array_equal(read_preview(shot).samples[0], VALUES)
