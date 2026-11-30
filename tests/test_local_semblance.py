"""Analytic identities and an independent literal-gate semblance oracle."""
from dataclasses import replace
from threading import Event
import unittest
from unittest.mock import patch

import numpy as np

from segd_imager.qc.local_semblance import SemblanceParameters as P, local_semblance
from tests.test_region_spectrum import full_region, preview_of


class LocalSemblanceTests(unittest.TestCase):
    def analyze(self, values, p=None):
        preview = preview_of(values, dt=.001)
        return local_semblance(preview, full_region(preview), p or P(5, 21, 0, .000001, 1))

    def test_identical_waveforms_one_dc_invariant_and_source_readonly(self):
        x = np.sin(np.arange(300)*.31)
        preview = preview_of([x+100*j for j in range(9)], dt=.001)
        before = [v.copy() for v in preview.samples]
        out = local_semblance(preview, full_region(preview), P(5, 21, 0, .000001, 1))
        np.testing.assert_allclose(out.semblance[2:7, 10:-10], 1, atol=2e-14)
        for new, old in zip(preview.samples, before):
            np.testing.assert_array_equal(new, old)
            self.assertFalse(new.flags.writeable)
        self.assertTrue(all(not v.flags.writeable for v in (out.semblance, out.local_rms, out.best_slope, out.reason)))

    def test_uniform_scaling_invariance_but_amplitude_and_polarity_matters(self):
        x = np.sin(np.arange(100)*.6)
        raw = np.array([x, 2*x, 3*x])
        p = P(3, 11, 0, .000001, 1)
        a, b = self.analyze(raw, p), self.analyze(raw*1e-9, p)
        np.testing.assert_allclose(a.semblance[1, 5:-5], 36/42, atol=1e-14)
        np.testing.assert_allclose(a.semblance, b.semblance, atol=1e-14)
        opposite = self.analyze([x, x, -x], p)
        np.testing.assert_allclose(opposite.semblance[1, 5:-5], 1/9, atol=1e-14)

    def test_matches_literal_window_formula_including_fractional_delays(self):
        rng = np.random.default_rng(938)
        raw = rng.normal(size=(9, 110))
        params = P(5, 15, .6, .000001, 3)
        out = self.analyze(raw, params)
        for i in (2, 4, 6):
            for column in (10, 20, 27):
                k = int(out.sample_indices[column])
                expected = []
                for slope in (0, -.3, .3, -.6, .6):
                    waves = []
                    for offset in range(-2, 3):
                        positions = np.arange(k-7, k+8)+slope*offset
                        y = np.interp(positions, np.arange(110), raw[i+offset])
                        waves.append(y-y.mean())
                    waves = np.array(waves)
                    expected.append(np.sum(waves.sum(axis=0)**2)/(5*np.sum(waves**2)))
                self.assertAlmostEqual(out.semblance[i, column], max(expected), places=13)

    def test_independent_random_noise_near_one_over_aperture(self):
        rng = np.random.default_rng(902)
        out = self.analyze(rng.normal(size=(41, 1800)), P(9, 41, 0, .000001, 10))
        self.assertLess(abs(np.nanmean(out.semblance)-1/9), .015)

    def test_weak_local_event_visible_despite_strong_distant_arrival(self):
        rng = np.random.default_rng(19)
        raw = rng.normal(0, .0002, size=(25, 800))
        raw[:, :100] += 1000*np.sin(np.arange(100)*.4)
        pulse = np.exp(-((np.arange(800)-500)/10)**2)*np.cos((np.arange(800)-500)*.5)
        raw[8:17] += .003*pulse
        out = self.analyze(raw, P(5, 21, 0, .000001, 1))
        self.assertGreater(out.semblance[12, 500], .9)
        self.assertLess(np.nanmean(out.semblance[2:6, 480:521]), .3)
        self.assertLess(out.local_rms[12, 500], .003)

    def test_small_slope_found_and_strong_slope_not_classified_horizontal(self):
        t = np.arange(500)*.001
        rows = np.arange(17)[:, None]-8
        raw = np.cos(2*np.pi*110*(t[None, :]-rows*.0005))
        horizontal = self.analyze(raw, P(9, 31, 0, .000001, 5))
        scanned = self.analyze(raw, P(9, 31, .5, .000001, 5))
        k = 50
        self.assertGreater(scanned.semblance[8, k], .99)
        self.assertGreater(scanned.semblance[8, k], horizontal.semblance[8, k]+.3)
        self.assertAlmostEqual(scanned.best_slope[8, k], .5)

    def test_dead_invalid_and_edges_gray_never_zero_probability(self):
        raw = np.tile(np.sin(np.arange(160)*.31), (15, 1))
        raw[7] = 0
        raw[1, 80] = np.nan
        out = self.analyze(raw)
        self.assertEqual(out.metadata['zero_trace_count'], 1)
        self.assertTrue(np.isnan(out.semblance[5:10]).all())
        self.assertTrue(np.isnan(out.semblance[:2]).all())
        self.assertEqual(out.reason[3, 80], 2)
        self.assertEqual(out.reason[0, 80], 1)
        self.assertEqual(len(out.original.samples), 15)
        np.testing.assert_array_equal(out.original.samples[7], 0)

    def test_constant_nonzero_and_local_floor_have_no_fake_coherence(self):
        out = self.analyze(np.ones((9, 160)))
        self.assertTrue(np.isnan(out.semblance).all())
        self.assertEqual(out.reason[4, 80], 3)
        varied_dc = np.repeat((np.arange(9)+1.)[:, None], 160, axis=1)
        constant = self.analyze(varied_dc)
        self.assertFalse(np.isfinite(constant.semblance).any())
        self.assertEqual(constant.reason[4, 80], 3)
        raw = np.tile(np.sin(np.arange(160)*.3), (9, 1))
        raw[:, 60:100] *= 1e-7
        out = self.analyze(raw, P(5, 11, 0, 1, 1))
        self.assertEqual(out.reason[4, 80], 3)

    def test_missing_mask_and_grid_rejection(self):
        p = preview_of(np.tile(np.sin(np.arange(100)*.3), (9, 1)), dt=.001)
        p.samples[4] = np.ma.array(p.samples[4], mask=np.arange(100) == 50)
        out = local_semblance(p, full_region(p), P(5, 11, 0, .000001, 1))
        self.assertTrue(np.isnan(out.semblance[2:7, 50]).all())
        self.assertTrue(np.isnan(out.original.samples[4][50]))
        p.traces[2] = replace(p.traces[2], dt=.002)
        with self.assertRaisesRegex(ValueError, 'ızgara'):
            local_semblance(p, full_region(p), P())

    def test_limits_cancel_invalid_parameters_and_explicit_map_timing(self):
        raw = np.tile(np.sin(np.arange(100)*.3), (9, 1))
        for params in (P(channel_aperture=4), P(time_step_ms=0), P(time_window_ms=float('nan'))):
            with self.subTest(params=params), self.assertRaises(ValueError):
                self.analyze(raw, params)
        with patch('segd_imager.qc.local_semblance.MAX_OPERATIONS', 1):
            with self.assertRaisesRegex(ValueError, 'bütçesi'):
                self.analyze(raw)
        with patch('segd_imager.qc.local_semblance.MAX_INPUT_CELLS', 1), patch('segd_imager.qc.local_semblance.np.arange') as allocate:
            with self.assertRaisesRegex(ValueError, 'bütçesi'):
                self.analyze(raw)
            allocate.assert_not_called()
        cancel = Event()
        cancel.set()
        p = preview_of(raw, dt=.001)
        with self.assertRaisesRegex(ValueError, 'iptal'):
            local_semblance(p, full_region(p), P(), cancel)
        out = self.analyze(raw, P(5, 10, 0, .000001, 2.5))
        self.assertEqual(out.metadata['time_window_samples'], 11)
        self.assertEqual(out.metadata['map_time_step_samples'], 3)
        np.testing.assert_array_equal(out.sample_indices[:3], [0, 3, 6])


if __name__ == '__main__':
    unittest.main()
