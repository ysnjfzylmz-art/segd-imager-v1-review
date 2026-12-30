"""Source/header identities and independent metre geometry fixtures."""
from dataclasses import replace
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from segd_imager.io.segd.reader import inspect_file, read_preview
from segd_imager.qc.fk_filter import analyze_fk
from segd_imager.qc.receiver_geometry import verified_line_geometry
from segd_imager.render.region_spectrum import analyze_region, RegionSelection
from tests.fixture_factory import record
from tests.test_comparison_ui import MainViewFixtureCase


def positioned_record(*, dx=5., revision='3.1', invalid=False, unit='metre', bending=False,
                      duplicate_crs=False, measurement_position=False, position_type=2):
    """SEG 3.x §§8.12–13, Appendix D. Literal big-endian IEEE position words."""
    t = np.arange(256) * .002
    signal = tuple(np.sin(2 * np.pi * 31.25 * t))
    raw = record(revision, channels=32, values=signal)
    general = bytearray(raw[:96])
    cs = bytearray(raw[96:192])
    stanza = (
        '((SEG: Location Data ver 3.0))\nLocation Data Stanza ID = 7\n'
        'CRS type = projected\nCRS name = Test metric frame\nProjection name = Test map\n'
        'Coordinate System axis 1 name = Easting\nCS axis 1 orientation = east\n'
        f'CS axis 1 unit name = {unit}\nCoordinate System axis 2 name = Northing\n'
        f'CS axis 2 orientation = north\nCS axis 2 unit name = {unit}\n'
    ).encode()
    if duplicate_crs:
        stanza += stanza.replace(b'Test metric frame', b'Conflicting coordinate frame')
    chunks = [stanza[i:i+31].ljust(31, b' ') + b'\x55' for i in range(0, len(stanza), 31)]
    total_general = 2 + len(chunks)
    general[11] = 0xf0
    general[54:56] = total_general.to_bytes(2, 'big')
    extra_count = 4 if measurement_position else 3
    cs[27] = 1 + extra_count
    headers = general + b''.join(chunks) + cs
    data = bytearray()
    old_length = 52 + len(signal) * 4
    for i in range(32):
        old = raw[192+i*old_length:192+(i+1)*old_length]
        head = bytearray(old[:52])
        line = 100 + i // 16
        head[20:23] = line.to_bytes(3, 'big')
        head[23:26] = (200 + i % 16).to_bytes(3, 'big')
        head[9] = 1 + extra_count
        position, coordinates, second = bytearray(32), bytearray(32), bytearray(32)
        position[30:32] = bytes((position_type, 0x50))
        x = 500000. + dx * (i % 16)
        y = 4000000. + (300 * (i // 16)) + (2 if bending and i == 9 else 0)
        coordinates[:24] = struct.pack('>ddd', x, y, 0.)
        coordinates[24:28] = struct.pack('>HBB', 7, 1, 3 if invalid else 1)
        coordinates[31], second[31] = 0x51, 0x52
        if measurement_position:
            data += head + bytes(31) + b'\x61'
        else:
            data += head
        data += position + coordinates + second + old[52:]
    header_size = len(headers)
    length = header_size + len(data)
    headers[72:80] = length.to_bytes(8, 'big')
    headers[80:88] = length.to_bytes(8, 'big')
    headers[88:92] = header_size.to_bytes(4, 'big')
    return bytes(headers + data)


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'shot.segd'

    def preview(self, **kwargs):
        self.path.write_bytes(positioned_record(**kwargs))
        result = inspect_file(self.path)
        self.assertEqual(result.errors, [])
        record, = result.records
        return record, read_preview(record, receiver_lines=(101.,))

    def test_metric_fk_uses_current_source_grid_and_preserves_original_trace_identity(self):
        for revision in ('3.0', '3.1'):
            record, preview = self.preview(revision=revision)
            region = RegionSelection(.064, .448, 0, 16)
            fk = analyze_fk(preview, region, spacing='geometry')
            self.assertAlmostEqual(fk.dx, 5.)
            self.assertEqual(fk.metadata['spacing_source'], 'segd_receiver_geometry')
            source = fk.metadata['trace_identities'][0]
            self.assertEqual(source['record_trace_index'], 16)
            self.assertEqual(source['source_header_offset'], record.traces[16].header_offset)
            self.assertEqual(source['source_sample_start'], 32)
            psd = analyze_region(preview, preview.samples, region)
            identity = psd.metadata['trace_slices'][0]
            self.assertEqual(identity['record_trace_index'], 16)
            self.assertEqual(identity['source_header_offset'], record.traces[16].header_offset)
            self.assertEqual(identity['source_sample_start'], 32)
            self.assertEqual(identity['source_sample_stop'], 224)
            record, other = self.preview(dx=10., revision=revision)
            self.assertNotEqual(other.record_uid, preview.record_uid)
            self.assertAlmostEqual(analyze_fk(other, region, spacing='geometry').dx, 10.)
            with self.assertRaisesRegex(ValueError, 'Δx'):
                analyze_fk(other, region, spacing=5.)

    def test_undefined_bad_or_conflicting_geometry_cannot_create_metres(self):
        for kwargs in (dict(invalid=True), dict(unit='degree'), dict(duplicate_crs=True),
                       dict(measurement_position=True)):
            with self.subTest(kwargs=kwargs):
                _, preview = self.preview(**kwargs)
                self.assertTrue(all(t.receiver_position is None for t in preview.traces))
                region = RegionSelection(0., .512, 0, 16)
                with self.assertRaisesRegex(ValueError, 'geometrisi eksik'):
                    analyze_fk(preview, region, spacing='geometry')
                ordinal = analyze_fk(preview, region)
                self.assertEqual(ordinal.metadata['k_unit'], 'cyc/trace')
        _, preview = self.preview(bending=True)
        # Bend occurs in line 100, so inspect the unfiltered source.
        record, = inspect_file(self.path).records
        with self.assertRaisesRegex(ValueError, 'ızgaraya'):
            verified_line_geometry(record.traces[:16])

    def test_grid_tolerance_direction_and_position_type_are_explicit(self):
        _, preview = self.preview()
        traces = list(preview.traces)
        point = traces[8].receiver_position
        traces[8] = replace(traces[8], receiver_position=replace(point, northing_m=point.northing_m + .04))
        accepted = verified_line_geometry(traces)
        self.assertLessEqual(accepted['max_position_error_m'], accepted['position_tolerance_m'])
        self.assertLessEqual(accepted['nyquist_coordinate_phase_error_degrees'], 1.8)
        reverse = verified_line_geometry(preview.traces[::-1])
        self.assertAlmostEqual(reverse['direction_easting'], -1.)
        traces[8] = replace(traces[8], receiver_position=replace(point, position_type=1))
        with self.assertRaisesRegex(ValueError, 'konum türleri'):
            verified_line_geometry(traces)

    def test_different_scan_types_require_independent_spectra(self):
        _, preview = self.preview()
        trace = preview.traces[0]
        n = len(preview.samples[0])
        t = np.arange(n) * trace.dt
        raw = [np.sin(2*np.pi*15.625*t), np.sin(2*np.pi*78.125*t)]
        mixed = replace(preview, samples=raw,
                        traces=[replace(trace, scan_type=1), replace(preview.traces[1], scan_type=2)])
        region = RegionSelection(0., n * trace.dt, 0, 2)
        with self.assertRaisesRegex(ValueError, 'bir grup seçin'):
            analyze_region(mixed, raw, region)
        for scan, expected in ((1, 15.625), (2, 78.125)):
            spectrum = analyze_region(mixed, raw, region, group=(scan, trace.channel_set, trace.channel_type))
            self.assertEqual(spectrum.metadata['used_trace_count'], 1)
            self.assertAlmostEqual(float(spectrum.frequencies[spectrum.raw_psd.argmax()]), expected)
            self.assertEqual(spectrum.metadata['scan_type'], scan)
            self.assertEqual(spectrum.metadata['skipped_traces'][0]['reason'], 'different_acquisition_group')


class GeometryUITests(MainViewFixtureCase):
    def test_fk_recomputes_scale_across_projects_and_clears_unverified_geometry(self):
        files = [self.root/'project-a.segd', self.root/'project-b.segd', self.root/'project-c.segd']
        for path, parameters in zip(files, (dict(dx=5.), dict(dx=10., position_type=1), dict(invalid=True)), strict=True):
            path.write_bytes(positioned_record(**parameters))
        self.window.add_paths(files)
        self.wait_idle()
        self.window.open_fk_filter()
        fk = self.window.fk_window
        for index, spacing in enumerate((5., 10., None)):
            self.window.table.setCurrentCell(index, 0)
            self.wait_idle()
            self.assertIsNone(fk.spectrum)
            self.assertEqual(fk.spacing.text(), 'Δx doğrulanmadı')
            fk._analyze_region(RegionSelection(0., .512, 0, 16))
            self.wait_idle()
            self.assertIsNotNone(fk.spectrum, fk.status.text())
            self.assertEqual(fk.spectrum.metadata['record_uid'], self.window.selected.uid)
            if spacing is not None:
                self.assertAlmostEqual(fk.spectrum.dx, spacing)
                self.assertIn(f'{spacing:.3f} m', fk.spacing.text())
                self.assertEqual(fk.spectrum.metadata['k_unit'], 'cyc/m')
                if index == 1:
                    fk.clear_result()
                    self.assertIn('Preplot (planlanan geometri)', fk.scope.text())
            else:
                self.assertEqual(fk.spectrum.metadata['k_unit'], 'cyc/trace')
                self.assertEqual(fk.spacing.text(), 'Δx doğrulanmadı')
                self.assertIn('geometrisi eksik', fk.status.text())
