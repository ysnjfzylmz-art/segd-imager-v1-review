import unittest
from dataclasses import replace

import numpy as np

from segd_imager.render.gain import AGC_TARGET, GainParameters, compute_display_gain
from segd_imager.render.trace_identity import acquisition_group
from tests.test_region_spectrum import preview_of


class AGCTests(unittest.TestCase):
    def test_agc_requires_separate_references_across_acquisition_groups(self):
        samples = [np.ones(128), np.ones(128) * 100.]
        first, second = preview_of(samples).traces
        for method in ('rms', 'mean_abs'):
            params = GainParameters(agc_mode=method)
            for key in ('scan_type', 'channel_set', 'channel_type'):
                with self.subTest(method=method, field=key):
                    traces = [first, replace(second, **{key: 99})]
                    with self.assertRaisesRegex(ValueError, 'ayrı Gain referansları'):
                        compute_display_gain(samples, traces, [0., 0.], 100., params)
                    refs = {acquisition_group(t): float(a[0]) for t, a in zip(traces, samples)}
                    result = compute_display_gain(samples, traces, [0., 0.], None, params, group_references=refs)
                    for multipliers in result.multipliers:
                        np.testing.assert_allclose(multipliers, AGC_TARGET)

    def test_centered_rms_and_mean_absolute_match_direct_windows(self):
        raw = np.array([.01, -.02, 0., .03, 1e10, 0., -.01, .04, -.02, np.nan,
                        1., -4., 0., 2., 1., .01, 2., 3., 8.])
        explicit = np.ones(raw.shape, dtype=bool)
        explicit[-3] = False
        reference = 2.
        traces = preview_of([raw], dt=.002).traces
        valid = np.isfinite(raw) & explicit
        for method in ('rms', 'mean_abs'):
            with self.subTest(method=method):
                p = GainParameters(agc_mode=method, agc_window_ms=8, agc_max_gain=7)
                result = compute_display_gain([raw], traces, [0.], reference, p, masks=[explicit])
                got = result.multipliers[0]
                expected = np.ones_like(raw)
                for j in np.flatnonzero(valid):
                    left, right = j, j + 1
                    while left > max(0, j - 2) and valid[left - 1]:
                        left -= 1
                    while right < min(len(raw), j + 3) and valid[right]:
                        right += 1
                    local = raw[left:right]
                    if local.size < 3:
                        continue
                    level = np.sqrt(np.mean(local ** 2)) if method == 'rms' else np.mean(abs(local))
                    if level:
                        expected[j] = np.clip(AGC_TARGET * reference / max(level, 2e-6), .001, 7)
                np.testing.assert_allclose(got, expected, atol=1e-14)
                np.testing.assert_array_equal(got[~valid], 1.)
                self.assertFalse(got.flags.writeable)
                self.assertEqual(result.report['per_trace'][0]['agc']['window_max_samples'], 5)

    def test_zeros_unavailable_reference_and_exclusive_gain(self):
        raw = np.zeros(12)
        traces = preview_of([raw], dt=.002).traces
        params = GainParameters(agc_mode='rms')
        for reference in (None, 1.):
            result = compute_display_gain([raw], traces, [0.], reference, params)
            np.testing.assert_array_equal(result.multipliers[0], 1.)
            self.assertEqual(result.report['agc']['neutral_valid_samples'], len(raw))
        with self.assertRaisesRegex(ValueError, 'birlikte'):
            compute_display_gain([raw], traces, [0.], 1., replace(params, balance_mode='rms'))
        with self.assertRaisesRegex(ValueError, '1×'):
            compute_display_gain([raw], traces, [0.], 1., params, fixed_factor=2.)
