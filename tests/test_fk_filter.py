import unittest
from dataclasses import replace

import numpy as np
from scipy.signal.windows import tukey
from segd_imager.io.segd.position import ReceiverPosition

from segd_imager.qc.fk_filter import analyze_fk, candidate_fk_regions, reject_fk
from tests.test_region_spectrum import full_region, preview_of


class FKFilterTests(unittest.TestCase):
    def setUp(self):
        x = 5 * np.arange(85)[:, None]
        t = .002 * np.arange(575)[None, :]
        self.target = np.cos(2 * np.pi * (40 * t - .048 * x))
        self.opposite = np.cos(2 * np.pi * (40 * t + .048 * x))
        self.raw = self.target + .7 * self.opposite
        self.preview = preview_of(list(self.raw), dt=.002)
        self.preview.traces = [replace(trace, receiver_line=10., receiver_station=float(100 + i),
                                      receiver_position=ReceiverPosition(500000.+5*i, 4000000., 1, 'test-grid', 0, 2))
                               for i, trace in enumerate(self.preview.traces)]
        self.region = full_region(self.preview)
        self.polygon = ((.036, 32), (.063, 32), (.063, 48), (.036, 48))

    def test_signed_branch_preserves_other_direction_and_input(self):
        spectrum = analyze_fk(self.preview, self.region, 5)
        self.assertEqual(spectrum.metadata['k_unit'], 'cyc/m')
        self.assertAlmostEqual(spectrum.metadata['spatial_nyquist'], .1)
        row, col = np.unravel_index(np.argmax(np.abs(spectrum.transformed)), spectrum.transformed.shape)
        self.assertAlmostEqual(spectrum.wavenumber[row], .048, places=3)
        self.assertAlmostEqual(spectrum.frequency[col], 40, delta=.5)
        result = reject_fk(spectrum, self.polygon, 40, 3)
        core = np.s_[12:-12, 75:-75]
        residual = np.asarray(result.preview.samples)
        target = self.target[core]
        opposite = self.opposite[core]
        self.assertLess(abs(np.mean(residual[core] * target) / np.mean(target ** 2)), .035)
        self.assertAlmostEqual(np.mean(residual[core] * opposite) / np.mean(opposite ** 2), .7, delta=.035)
        np.testing.assert_array_equal(residual[[0, -1]], self.raw[[0, -1]])
        np.testing.assert_array_equal(self.preview.samples, self.raw)
        self.assertTrue(all(not values.flags.writeable for values in result.preview.samples))

    def test_matches_independent_full_complex_inverse(self):
        s = analyze_fk(self.preview, self.region, 5)
        nx, nt = s.fft_shape
        k, f = np.meshgrid(-np.fft.fftfreq(nx, 5), np.fft.fftfreq(nt, .002), indexing='ij')
        selected = ((.036 <= k) & (k <= .063) & (32 <= f) & (f <= 48))
        selected |= ((-.063 <= k) & (k <= -.036) & (-48 <= f) & (f <= -32))
        taper = tukey(self.raw.shape[0], .1)[:, None] * tukey(self.raw.shape[1], .1)
        residual = np.fft.ifft2(np.fft.fft2(self.raw * taper, s=s.fft_shape, axes=(0, 1)) * selected)
        self.assertLess(np.max(np.abs(residual.imag)), 1e-12)
        expected = self.raw - taper * residual.real[:self.raw.shape[0], :self.raw.shape[1]] * .9
        np.testing.assert_allclose(reject_fk(s, self.polygon, 20, 0).preview.samples, expected, atol=2e-14)
        np.testing.assert_array_equal(reject_fk(s, self.polygon, 0, 3).preview.samples, self.raw)

    def test_rejects_incompatible_geometry_and_missing_support(self):
        ordinal = analyze_fk(self.preview, self.region)
        self.assertEqual(ordinal.metadata['k_unit'], 'cyc/trace')
        self.assertAlmostEqual(ordinal.metadata['spatial_nyquist'], .5)
        with self.assertRaisesRegex(ValueError, 'alan'):
            reject_fk(ordinal, ((0, 10), (0, 20), (0, 30)), 30, 3)
        for kwargs, error in (({'receiver_line': 11.}, 'Tek alıcı hattı'),
                              ({'receiver_station': 9.}, 'İstasyon sırası'),
                              ({'dt': .004}, 'örnekleme aralığı')):
            with self.subTest(kwargs=kwargs):
                traces = self.preview.traces.copy()
                traces[9] = replace(traces[9], **kwargs)
                with self.assertRaisesRegex(ValueError, error):
                    analyze_fk(replace(self.preview, traces=traces), self.region, 5)
        arrays = list(self.preview.samples)
        arrays[9] = np.zeros_like(arrays[9])
        with self.assertRaisesRegex(ValueError, 'tamamen sıfır'):
            analyze_fk(replace(self.preview, samples=arrays), self.region, 5)

    def test_candidate_blocks_split_station_gap_and_muted_trace_without_joining(self):
        traces = [replace(t, receiver_station=t.receiver_station + (2 if i >= 30 else 0))
                  for i, t in enumerate(self.preview.traces)]
        samples = list(self.preview.samples)
        samples[54] = np.zeros_like(samples[54])
        preview = replace(self.preview, traces=traces, samples=samples)
        with self.assertRaisesRegex(ValueError, '129 → 132'):
            analyze_fk(preview, self.region, spacing=5)
        candidates = candidate_fk_regions(preview, self.region, spacing=5)
        self.assertEqual([(r.trace_start, r.trace_stop) for r in candidates], [(0, 30), (55, 85), (30, 54)])
        for region in candidates:
            result = analyze_fk(preview, region, spacing=5)
            self.assertEqual(result.metadata['start_sample'], 0)
            self.assertEqual(result.metadata['trace_count'], region.trace_stop - region.trace_start)

    def test_inclusive_end_reaches_32_samples_in_analysis_and_candidate_search(self):
        trace = self.preview.traces[0]
        region = replace(self.region, time_start=trace.t0 + 14 * trace.dt,
                         time_end=trace.t0 + 45 * trace.dt, include_time_end=True)
        self.assertEqual(candidate_fk_regions(self.preview, region), [region])
        spectrum = analyze_fk(self.preview, region)
        np.testing.assert_array_equal(spectrum.matrix, self.raw[:, 14:46])
        self.assertEqual(spectrum.metadata['trace_identities'][0]['source_sample_stop'], 46)
        exclusive = replace(region, include_time_end=False)
        self.assertEqual(candidate_fk_regions(self.preview, exclusive), [])
        with self.assertRaisesRegex(ValueError, '32'):
            analyze_fk(self.preview, exclusive)
