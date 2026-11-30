"""Analytic pass masks, signed plane waves and independent RMS-gate oracle."""
from dataclasses import replace
from threading import Event
import unittest
from unittest.mock import patch

import numpy as np

from segd_imager.qc.frequency_slope_amplitude import (
    SelectionParameters as P, frequency_response, slope_response, rms_weights,
    select_frequency_slope_amplitude as select,
)
from tests.test_region_spectrum import preview_of, full_region


class FrequencySlopeAmplitudeTests(unittest.TestCase):
    def analyze(self, raw, p=None):
        preview = preview_of(raw, dt=.001)
        return select(preview, full_region(preview), p or P())

    def test_frequency_modes_pass_stop_and_half_cosine_transition(self):
        f = np.array([0, 5, 7.5, 10, 100, 102.5, 105, 120, 122.5, 125, 250])
        for mode, expected in (
            ('off', [0,1,1,1,1,1,1,1,1,1,0]),
            ('lowpass', [0,1,1,1,1,1,1,1,.5,0,0]),
            ('highpass', [0,0,.5,1,1,1,1,1,1,1,0]),
            ('bandpass', [0,0,.5,1,1,.5,0,0,0,0,0]),
        ):
            p = P(frequency_mode=mode, frequency_low_hz=10, frequency_high_hz=100 if mode == 'bandpass' else 120)
            np.testing.assert_allclose(frequency_response(p, f, .002), expected, atol=1e-14)

    def test_signed_slope_response_matches_time_increasing_convention(self):
        p = P(slope_min_ms_per_trace=.8, slope_max_ms_per_trace=1.2, slope_taper_ms_per_trace=0)
        f = np.array([0., 10, 100])
        np.testing.assert_array_equal(slope_response(p, f, -.1), [0,0,1])
        np.testing.assert_array_equal(slope_response(p, f, .1), [0,0,0])
        np.testing.assert_array_equal(slope_response(p, f, -.5), [0,0,0])

    def test_positive_plane_wave_passes_positive_slope_negative_does_not(self):
        t = np.arange(1200)*.001
        rows = np.arange(96)[:, None]
        p = P(slope_min_ms_per_trace=.8, slope_max_ms_per_trace=1.2,
              slope_taper_ms_per_trace=.1, amplitude_mode='off')
        amplitudes = []
        for sign in (1, -1):
            raw = np.sin(2*np.pi*50*(t[None, :]-sign*rows*.001))
            result = self.analyze(raw, p)
            shown = np.array(result.component.samples)
            amplitudes.append(float(2*np.mean(shown[20:76,300:900]*raw[20:76,300:900])))
        self.assertGreater(amplitudes[0], .9)
        self.assertLess(abs(amplitudes[1]), .03)

    def test_range_taper_edges_and_hard_gate(self):
        a = np.array([0, 2, 4, 6, 8, 9, 10, 12, np.nan], dtype=float)
        np.testing.assert_allclose(rms_weights(a, 0, 10, 20), [1,1,1,1,1,.5,0,0,np.nan], atol=1e-14)
        np.testing.assert_allclose(rms_weights(a, 2, 10, 0), [0,1,1,1,1,1,0,0,np.nan])
        np.testing.assert_allclose(rms_weights(np.array([2,2.8,3.6]), 2, 10, 20), [0,.5,1], atol=1e-14)

    def test_rms_matches_direct_native_sample_oracle_and_not_display_input(self):
        rng = np.random.default_rng(17)
        raw = rng.normal(size=(16, 200))
        p = P(amplitude_reference='decode', rms_max=10, rms_window_ms=11)
        result = self.analyze(raw, p)
        component = np.array(result.component.samples)
        for row in (3, 8, 12):
            for k in (20, 90, 150):
                expected = np.sqrt(np.mean(component[row, k-5:k+6]**2))
                self.assertAlmostEqual(result.local_rms[row,k], expected, places=14)
        np.testing.assert_allclose(result.isolated.samples, component*result.amplitude_weights)
        self.assertTrue(np.isnan(result.local_rms[:, :5]).all())
        self.assertTrue(np.isnan(result.local_rms[:, -5:]).all())
        self.assertTrue(all(not v.flags.writeable for v in result.isolated.samples))
        self.assertFalse(result.local_rms.flags.writeable)

    def test_weak_window_passes_strong_window_rejected_without_clipping_wave_peaks(self):
        t = np.arange(1800)*.001
        x = np.zeros_like(t)
        x[100:600] = .1*np.sin(2*np.pi*60*t[100:600])
        x[900:1500] = 5*np.sin(2*np.pi*60*t[900:1500])
        p = P(amplitude_reference='decode', rms_min=0, rms_max=.5, rms_window_ms=21)
        result = self.analyze([x]*48, p)
        self.assertAlmostEqual(result.amplitude_weights[24,300], 1.)
        self.assertAlmostEqual(result.amplitude_weights[24,1200], 0.)
        np.testing.assert_allclose(result.isolated.samples[24][200:500], result.component.samples[24][200:500])
        np.testing.assert_array_equal(result.isolated.samples[24][1100:1400], 0)
        negative = self.analyze([-x]*48, p)
        np.testing.assert_allclose(negative.isolated.samples, -np.array(result.isolated.samples), atol=1e-13)

    def test_relative_reference_is_fixed_before_selection_and_uniform_scale_invariant(self):
        rng = np.random.default_rng(83)
        raw = rng.normal(size=(24, 400))
        p = P(rms_max=50)
        a, b = self.analyze(raw, p), self.analyze(raw*10, p)
        ref = np.percentile(np.abs(np.array(a.component.samples)), 98)
        self.assertAlmostEqual(a.metadata['component_reference_p98_decode'], ref)
        self.assertAlmostEqual(a.metadata['rms_max_decode'], ref*.5)
        np.testing.assert_allclose(a.amplitude_weights, b.amplitude_weights, atol=1e-13)
        np.testing.assert_allclose(np.array(a.isolated.samples)*10, b.isolated.samples, atol=1e-13)

    def test_source_immutable_wholly_zero_positions_not_filled_as_candidates(self):
        x = np.sin(np.arange(240)*.31)
        preview = preview_of([x]*16, dt=.001)
        preview.samples[4] = np.zeros(240)
        before = [v.copy() for v in preview.samples]
        result = select(preview, full_region(preview), P())
        self.assertTrue(np.isnan(result.isolated.samples[4]).all())
        np.testing.assert_array_equal(result.original.samples[4], 0)
        for old, new in zip(before, preview.samples):
            np.testing.assert_array_equal(old, new)
        self.assertFalse(result.metadata['source_modified'])
        self.assertFalse(result.metadata['automatic_flags'])

    def test_amplitude_off_is_exact_component_without_rms_edge_mask(self):
        result = self.analyze(np.ones((8, 64)), P(amplitude_mode='off'))
        self.assertIs(result.isolated, result.component)
        self.assertIsNone(result.local_rms)
        self.assertIsNone(result.amplitude_weights)
        np.testing.assert_array_equal(result.isolated.samples, 0)

    def test_controlled_invalid_nyquist_rms_reference_and_resource_errors(self):
        raw = np.tile(np.sin(np.arange(100)*.4), (8,1))
        for p in (P(slope_min_ms_per_trace=2, slope_max_ms_per_trace=1), P(rms_min=20, rms_max=10),
                  P(frequency_mode='bandpass', frequency_low_hz=2, frequency_taper_hz=5),
                  P(frequency_mode='lowpass', frequency_high_hz=499, frequency_taper_hz=5),
                  P(rms_window_ms=1000), P(rms_max=float('nan')), P(rms_min='bad')):
            with self.subTest(p=p), self.assertRaises(ValueError):
                self.analyze(raw, p)
        with self.assertRaisesRegex(ValueError, 'referansı sıfır'):
            self.analyze(np.zeros((8,64)))
        with patch('segd_imager.qc.frequency_slope_amplitude.MAX_RMS_EVALUATIONS', 1):
            with self.assertRaisesRegex(ValueError, 'bütçesi'):
                self.analyze(raw)
        cancel = Event()
        cancel.set()
        preview = preview_of(raw, dt=.001)
        with self.assertRaisesRegex(ValueError, 'iptal'):
            select(preview, full_region(preview), P(), cancel)


if __name__ == '__main__':
    unittest.main()
