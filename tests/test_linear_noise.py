"""Known signal and independent full-complex DFT oracles for dip detection."""
from dataclasses import replace
from threading import Event
import unittest
from unittest.mock import patch

import numpy as np
from scipy.signal.windows import tukey

from segd_imager.qc.linear_noise import LinearNoiseParameters as Params, isolate_near_zero
from segd_imager.qc.local_semblance import SemblanceParameters, local_semblance
from segd_imager.qc.frequency_slope_amplitude import SelectionParameters, select_frequency_slope_amplitude
from segd_imager.qc.fk_filter import analyze_fk
from segd_imager.render.region_spectrum import RegionSelection, analyze_region
from tests.test_region_spectrum import full_region, preview_of


class LinearNoiseTests(unittest.TestCase):
    def analyze(self, values, parameters=None):
        p = preview_of(values, dt=.001)
        return isolate_near_zero(p, full_region(p), parameters or Params())

    def test_horizontal_impulse_time_polarity_and_source_unchanged(self):
        x = np.zeros(513)
        x[256] = 1
        p = preview_of([x]*33, dt=.001)
        snapshot = [v.copy() for v in p.samples]
        out = isolate_near_zero(p, full_region(p), Params(0, 50, 5, 150))
        data = np.array(out.isolated.samples)
        self.assertEqual(int(np.argmax(data[16])), 256)
        self.assertGreater(data[16, 256], 0)
        np.testing.assert_allclose(data, np.broadcast_to(data[0], data.shape), atol=1e-15)
        opposite = self.analyze([-x]*33, Params(0, 50, 5, 150))
        np.testing.assert_allclose(opposite.isolated.samples, -data, atol=1e-15)
        for old, new in zip(snapshot, p.samples):
            np.testing.assert_array_equal(old, new)
            self.assertFalse(new.flags.writeable)
        self.assertTrue(all(not v.flags.writeable for v in out.isolated.samples))
        self.assertEqual(out.isolated.traces[0].t0, p.traces[0].t0)
        self.assertEqual(len(out.metadata['input_sha256']), 64)

    def test_matches_independent_full_complex_fft_reference_with_odd_sizes(self):
        rng = np.random.default_rng(47)
        raw = rng.normal(size=(17, 135))
        params = Params(.4, 70, 13, 170)
        out = self.analyze(raw, params)
        shape = out.metadata['fft_shape']
        work = raw-raw.mean(axis=1, keepdims=True)
        work *= tukey(17, .1)[:, None]*tukey(135, .1)[None, :]
        spectrum = np.fft.fft2(work, s=shape)
        for i, k in enumerate(np.fft.fftfreq(shape[0])):
            for j, f in enumerate(np.fft.fftfreq(shape[1], .001)):
                if not params.frequency_min_hz <= abs(f) <= params.frequency_max_hz:
                    spectrum[i, j] = 0
                    continue
                slope = abs(k/f)
                low, high = .0004, .0004*1.7
                slope_weight = 1 if slope <= low else 0 if slope >= high else (.5+.5*np.cos(np.pi*(slope-low)/(high-low)))
                ramp = min(1, (abs(f)-13)/15.7, (170-abs(f))/15.7)
                spectrum[i, j] *= slope_weight*(.5-.5*np.cos(np.pi*ramp))
        expected = np.fft.ifft2(spectrum).real[:17, :135]
        np.testing.assert_allclose(out.isolated.samples, expected, rtol=1e-11, atol=1e-13)

    def test_faint_horizontal_component_survives_strong_steep_plane_wave(self):
        t = np.arange(1600)*.001
        x = np.arange(96)[:, None]
        flat = np.sin(2*np.pi*50*t)[None, :]
        steep = np.sin(2*np.pi*50*(t[None, :]-x*.004))
        out_flat = np.array(self.analyze(np.repeat(flat, 96, axis=0)).isolated.samples)
        out_steep = np.array(self.analyze(steep).isolated.samples)
        out_mix = np.array(self.analyze(.01*flat+steep).isolated.samples)
        inner = np.s_[20:76, 300:1300]
        # Compare signed projection at the known frequency, not display contrast.
        flat_amp = np.mean(out_flat[inner]*flat[:, 300:1300])*2
        steep_amp = abs(np.mean(out_steep[inner]*flat[:, 300:1300])*2)
        mixed_amp = np.mean(out_mix[inner]*flat[:, 300:1300])*2
        self.assertGreater(flat_amp, .9)
        self.assertLess(steep_amp, .001)
        self.assertLess(abs(mixed_amp-.01*flat_amp), .001)

    def test_demeaned_constant_and_zero_are_zero_without_invented_energy(self):
        for value in (0., 17.):
            out = self.analyze(np.full((8, 64), value))
            np.testing.assert_array_equal(out.isolated.samples, np.zeros((8, 64)))
            self.assertIsNone(out.metadata['selected_component_energy_ratio_to_tapered_input'])

    def test_both_signs_of_small_slope_pass_and_large_slopes_rejected(self):
        t = np.arange(1600)*.001
        x = np.arange(96)[:, None]-48
        for sign in (-1, 1):
            for slope, should_pass in ((.0001, True), (.004, False)):
                raw = np.sin(2*np.pi*50*(t[None, :]-sign*x*slope))
                out = np.array(self.analyze(raw).isolated.samples)
                inner = np.s_[20:76, 300:1300]
                projection = np.mean(out[inner]*raw[inner])*2
                with self.subTest(sign=sign, slope=slope):
                    if should_pass:
                        self.assertGreater(projection, .85)
                    else:
                        self.assertLess(abs(projection), .005)

    def test_invalid_and_masked_samples_rejected_no_channel_compression(self):
        p = preview_of(np.ones((8, 100)))
        p.samples[3] = np.full(100, np.nan)
        with self.assertRaisesRegex(ValueError, 'eksik/maskeli'):
            isolate_near_zero(p, full_region(p), Params())
        p.samples[3] = np.ma.array(np.ones(100), mask=np.arange(100) == 50)
        with self.assertRaisesRegex(ValueError, 'eksik/maskeli'):
            isolate_near_zero(p, full_region(p), Params())

    def test_zero_cells_kept_and_geometry_discontinuity_reported(self):
        raw = np.sin(np.arange(100)*.4)
        p = preview_of([raw]*8)
        p.samples[2] = np.zeros(100)
        p.traces = [replace(t, receiver_station=float(j+(j >= 4)), receiver_line=901) for j, t in enumerate(p.traces)]
        out = isolate_near_zero(p, full_region(p), Params())
        self.assertEqual(len(out.isolated.samples), 8)
        self.assertEqual(out.metadata['zero_trace_count'], 1)
        self.assertTrue(any('düzensiz' in w for w in out.metadata['warnings']))
        self.assertFalse(out.metadata['automatic_flags'])

    def test_sampling_and_channel_groups_do_not_silently_mix(self):
        for update in ({'dt': .002}, {'t0': .01}, {'timing_known': False}, {'channel_set': 4}, {'receiver_line': 3}):
            with self.subTest(update=update):
                p = preview_of(np.ones((8, 100)), dt=.001)
                p.traces[2] = replace(p.traces[2], **update)
                with self.assertRaises(ValueError):
                    isolate_near_zero(p, full_region(p), Params())

    def test_invalid_parameters_and_tiny_scope_fail(self):
        for params in (Params(-1), Params(float('nan')), Params(slope_taper_percent=101),
                       Params(frequency_min_hz=0), Params(frequency_max_hz=501), Params(frequency_min_hz=120)):
            with self.subTest(params=params), self.assertRaises(ValueError):
                self.analyze(np.ones((8, 100)), params)
        with self.assertRaisesRegex(ValueError, 'en az 8'):
            self.analyze(np.ones((7, 100)))

    def test_bounded_before_fft_and_cancel_before_work(self):
        p = preview_of(np.ones((8, 64)), dt=.001)
        with patch('segd_imager.qc.linear_noise.MAX_INPUT_CELLS', 10), patch('segd_imager.qc.linear_noise.rfft2') as fft:
            with self.assertRaisesRegex(ValueError, 'bütçesi'):
                isolate_near_zero(p, full_region(p), Params())
            fft.assert_not_called()
        cancel = Event()
        cancel.set()
        with self.assertRaisesRegex(ValueError, 'iptal'):
            isolate_near_zero(p, full_region(p), Params(), cancel)

    def test_roi_time_and_trace_identity_and_explicit_preview_scope(self):
        p = preview_of(np.ones((16, 300)), dt=.001, t0=.1375)
        p.total_traces = 680
        region = replace(full_region(p), trace_start=3, trace_stop=13, time_start=.1775, time_end=.2775)
        out = isolate_near_zero(p, region, Params())
        self.assertEqual(out.isolated.trace_start, 15)
        self.assertEqual(out.metadata['trace_numbers'], [t.number for t in p.traces[3:13]])
        self.assertEqual(out.metadata['samples_per_trace'], 100)
        self.assertAlmostEqual(out.isolated.traces[0].t0, .1775)
        self.assertTrue(any('önizleme' in w for w in out.metadata['warnings']))


class SharedDiagnosticWindowTests(unittest.TestCase):
    def setUp(self):
        self.preview = preview_of([np.sin(.4 * np.arange(256))] * 16, t0=0.)
        self.preview.traces = [
            replace(t, scan_type=1, receiver_line=7., receiver_station=100. + i,
                    record_trace_index=12 + 4 * i, source_sample_start=10)
            for i, t in enumerate(self.preview.traces)]
        self.region = RegionSelection(.050, .255, 1, 16, include_time_end=True)

    def analyses(self):
        return ((isolate_near_zero, (Params(),)),
                (select_frequency_slope_amplitude, (SelectionParameters(amplitude_mode='off'),)),
                (local_semblance, (SemblanceParameters(),)), (analyze_fk, ()))

    def test_mixed_scan_types_cannot_enter_a_single_transform(self):
        traces = self.preview.traces
        traces[8] = replace(traces[8], scan_type=2)
        for analyze, args in self.analyses():
            with self.subTest(analyze=analyze.__name__), self.assertRaisesRegex(ValueError, 'scan'):
                analyze(self.preview, self.region, *args)

    def test_visible_window_matches_psd_and_retains_noncontiguous_source_indices(self):
        p, region = self.preview, self.region
        psd = analyze_region(p, p.samples, region)
        self.assertEqual(psd.metadata['samples_per_trace'], 206)
        for analyze, args in self.analyses():
            with self.subTest(analyze=analyze.__name__):
                result = analyze(p, region, *args)
                metadata = result.metadata
                np.testing.assert_array_equal(result.original.samples[0], p.samples[1][50:256])
                self.assertEqual(metadata['preview_trace_start'], 13)
                self.assertEqual(metadata['source_trace_start'], 16)
                self.assertEqual(metadata['start_sample'], 50)
                self.assertEqual(metadata['source_sample_start'], 60)
                for identity, expected, trace in zip(metadata['trace_identities'],
                        psd.metadata['trace_slices'], result.original.traces, strict=True):
                    self.assertEqual(trace.source_sample_start, 60)
                    for key in ('scan_type', 'record_trace_index', 'source_sample_start', 'source_sample_stop'):
                        self.assertEqual(identity[key], expected[key])
                exclusive = analyze(p, replace(region, include_time_end=False), *args)
                self.assertEqual(len(exclusive.original.samples[0]), 205)
        self.assertEqual(p.traces[1].source_sample_start, 10)

    def test_missing_source_index_and_different_sample_offsets_remain_explicit(self):
        traces = self.preview.traces
        traces[1] = replace(traces[1], record_trace_index=None, source_sample_start=7)
        result = isolate_near_zero(self.preview, self.region, Params())
        self.assertIsNone(result.metadata['source_trace_start'])
        self.assertIsNone(result.metadata['source_sample_start'])
        self.assertEqual(result.metadata['trace_identities'][0]['source_sample_start'], 57)
        self.assertEqual(result.metadata['trace_identities'][1]['source_sample_start'], 60)


if __name__ == '__main__':
    unittest.main()
