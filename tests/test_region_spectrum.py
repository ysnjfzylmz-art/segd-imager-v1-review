"""Independent signal identities and boundary contracts for ROI inspection."""
from dataclasses import replace
import hashlib
import json
import unittest
from unittest.mock import patch

import numpy as np

from segd_imager.io.segd.reader import Preview, Trace
from segd_imager.render.field_filter import EDGE, UNFILTERED
from segd_imager.render.region_spectrum import (
    RegionSelection, analyze_region, trace_amplitude_spectra, MAX_FFT_SAMPLES, MAX_TRACES,
)


def preview_of(values, dt=.001, t0=.1375):
    arrays = [np.array(a, dtype=np.float64, copy=True) for a in values]
    for a in arrays:
        a.setflags(write=False)
    traces = [Trace(31+19*j, 2, 1, 0, len(a), dt, t0, 0, record_trace_index=12+j)
              for j, a in enumerate(arrays)]
    return Preview('roi-test-record', traces, arrays, len(arrays), False, 12)


def full_region(preview):
    trace = preview.traces[0]
    return RegionSelection(trace.t0, trace.t0+len(preview.samples[0])*trace.dt, 0, len(preview.samples))


class RegionSpectrumTests(unittest.TestCase):
    def test_even_and_odd_parseval_and_bin_centered_peak(self):
        for n in (1000, 1001):
            with self.subTest(n=n):
                dt = .002
                x = 3*np.sin(2*np.pi*40*np.arange(n)/n)+1.25
                preview = preview_of([x], dt=dt)
                result = analyze_region(preview, preview.samples, full_region(preview))
                self.assertAlmostEqual(result.frequencies[np.argmax(result.raw_psd)], 40/(n*dt))
                window = np.hanning(n)
                expected_power = np.sum(((x-x.mean())*window)**2)/np.sum(window**2)
                actual_power = result.raw_psd.sum()/(n*dt)
                self.assertAlmostEqual(actual_power, expected_power, places=12)
                self.assertEqual(result.metadata['samples_per_trace'], n)
                self.assertAlmostEqual(result.raw_db.max(), 0.)
                self.assertAlmostEqual(result.metadata['nyquist_hz'], 250.)

    def test_inclusive_visible_end_adds_only_the_boundary_sample(self):
        preview = preview_of([np.arange(64.)])
        dt, t0 = preview.traces[0].dt, preview.traces[0].t0
        gate = RegionSelection(t0, t0 + 63 * dt, 0, 1)
        ordinary = analyze_region(preview, None, gate)
        visible = analyze_region(preview, None, replace(gate, include_time_end=True))
        self.assertEqual(ordinary.metadata['samples_per_trace'], 63)
        self.assertEqual(visible.metadata['samples_per_trace'], 64)
        self.assertEqual(visible.metadata['trace_slices'][0]['sample_stop'], 64)
        self.assertFalse(visible.metadata['trace_slices'][0]['clipped_to_loaded'])

    def test_comparison_uses_longest_common_valid_run_with_same_source_traces(self):
        x = np.sin(np.arange(64.) * .4)
        preview = preview_of([x, x * 2])
        shown = [a * .5 for a in preview.samples]
        flags = [np.zeros(len(x), np.uint8), np.zeros(len(x), np.uint8)]
        flags[0][:4] = flags[0][-6:] = EDGE
        flags[1][:6] = flags[1][-4:] = EDGE
        flags[1][28:31] = UNFILTERED
        result = analyze_region(preview, shown, full_region(preview), display_flags=flags)
        metadata = result.metadata
        self.assertEqual(metadata['used_trace_count'], 2)
        self.assertEqual(metadata['samples_per_trace'], 27)
        self.assertEqual(metadata['filter_comparison']['trimmed_head_samples_per_trace'], 31)
        self.assertEqual(metadata['filter_comparison']['edge_trace_samples'], 20)
        self.assertEqual(metadata['filter_comparison']['unfiltered_trace_samples'], 3)
        self.assertTrue(all(s['sample_start'] == 31 and s['sample_stop'] == 58 for s in metadata['trace_slices']))
        dt, t0 = preview.traces[0].dt, preview.traces[0].t0
        expected = analyze_region(preview, None, RegionSelection(t0 + 31 * dt, t0 + 58 * dt, 0, 2))
        np.testing.assert_allclose(result.raw_psd, expected.raw_psd)
        np.testing.assert_allclose(result.shown_psd, expected.raw_psd * .25)

    def test_short_common_run_omits_filtered_curve_and_keeps_full_raw_gate(self):
        preview = preview_of([np.sin(np.arange(64.) * .4)])
        flags = np.full(64, EDGE, dtype=np.uint8)
        flags[23:35] = 0
        result = analyze_region(preview, preview.samples, full_region(preview), display_flags=[flags])
        self.assertIsNone(result.shown_psd)
        self.assertEqual(result.metadata['samples_per_trace'], 64)
        self.assertEqual(result.metadata['filter_comparison']['edge_trace_samples'], 52)

    def test_coherent_peak_amplitude_doubles_only_interior_fft_bins(self):
        for signal, bin_index in ((3 * np.sin(2 * np.pi * 26 * np.arange(512) / 512), 26),
                                  (3 * (-1.) ** np.arange(512), 256)):
            preview = preview_of([signal])
            result = analyze_region(preview, None, full_region(preview))
            amplitude, _ = trace_amplitude_spectra(result)
            self.assertAlmostEqual(amplitude[bin_index], 3., delta=1e-5)

    def test_opposite_phase_traces_average_power_not_waveforms(self):
        x = np.sin(2*np.pi*50*np.arange(1000)*.001)
        single, paired = preview_of([x]), preview_of([x, -x])
        a = analyze_region(single, single.samples, full_region(single))
        b = analyze_region(paired, paired.samples, full_region(paired))
        np.testing.assert_allclose(a.raw_psd, b.raw_psd, atol=0, rtol=0)
        self.assertEqual(b.metadata['used_trace_count'], 2)
        self.assertFalse(b.metadata['waveform_averaging'])

    def test_full_680_trace_overview_can_contribute_to_roi_spectrum(self):
        x = np.sin(2 * np.pi * 5 * np.arange(64) / 64)
        single, wide = preview_of([x]), preview_of([x] * 680)
        reference = analyze_region(single, single.samples, full_region(single))
        result = analyze_region(wide, wide.samples, full_region(wide))
        self.assertEqual(result.metadata['used_trace_count'], 680)
        np.testing.assert_allclose(result.raw_psd, reference.raw_psd, rtol=1e-13)

    def test_shared_raw_reference_no_gain_or_clip_and_immutable_buffers(self):
        x = np.sin(2*np.pi*60*np.arange(1000)*.001)
        preview = preview_of([x, 2*x])
        shown = [a*.5 for a in preview.samples]
        before = [hashlib.sha256(a.tobytes()).hexdigest() for a in preview.samples+shown]
        result = analyze_region(preview, shown, full_region(preview))
        np.testing.assert_allclose(result.shown_psd, result.raw_psd*.25, rtol=1e-14)
        peak = np.argmax(result.raw_psd)
        self.assertAlmostEqual(result.shown_db[peak], 10*np.log10(.25))
        self.assertEqual(before, [hashlib.sha256(a.tobytes()).hexdigest() for a in preview.samples+shown])
        self.assertTrue(all(not a.flags.writeable for a in preview.samples))
        self.assertTrue(all(not a.flags.writeable for a in
                            (result.frequencies, result.raw_psd, result.shown_psd, result.raw_db, result.shown_db)))
        json.dumps(result.metadata, allow_nan=False)

    def test_tilted_gate_averages_matching_native_psds_on_one_frequency_grid(self):
        from scipy.signal import periodogram

        dt = .001
        native_t0 = (0., 0., .0004, 0.)
        starts = (.020675, .021425, .022175, .022925)
        arrays, gates = [], []
        for t0, start in zip(native_t0, starts, strict=True):
            clock = t0 + np.arange(130) * dt
            indices = np.flatnonzero((clock >= start) & (clock < start + .0645))
            values = np.full(clock.size, np.nan)
            values[indices] = np.sin(2 * np.pi * 125 * indices * dt)
            arrays.append(values)
            gates.append(indices)
        preview = preview_of(arrays, dt=dt, t0=0.)
        preview.traces[:] = [replace(trace, t0=t0) for trace, t0 in zip(preview.traces, native_t0, strict=True)]
        region = RegionSelection(.0203, .0848, 0, 4, right_time_shift_s=.003)
        raw_hashes = [hashlib.sha256(values.tobytes()).digest() for values in preview.samples]

        result = analyze_region(preview, [values * .5 for values in preview.samples], region)
        count = min(map(len, gates))
        self.assertEqual(count, 64)
        self.assertGreater(max(map(len, gates)), count)
        oracle = [periodogram(values[index[:count]], fs=1 / dt, window=np.hanning(count))
                  for values, index in zip(arrays, gates, strict=True)]
        np.testing.assert_array_equal(result.frequencies, oracle[0][0])
        np.testing.assert_allclose(result.raw_psd, np.mean([psd for _, psd in oracle], axis=0), atol=1e-15)
        np.testing.assert_allclose(result.shown_psd, .25 * result.raw_psd, atol=1e-15)
        self.assertEqual(result.frequencies[np.argmax(result.raw_psd)], 125.)
        metadata = result.metadata
        self.assertEqual(metadata['selection_shape'], 'tilted_gate')
        self.assertEqual(metadata['actual_time_scope'], 'contributor_envelope')
        self.assertEqual(metadata['samples_per_trace'], count)
        for j, (item, index) in enumerate(zip(metadata['trace_slices'], gates, strict=True)):
            self.assertEqual(item['record_trace_index'], 12 + j)
            self.assertEqual(item['sample_start'], index[0])
            self.assertEqual(item['sample_stop'], index[0] + count)
            self.assertEqual(item['trimmed_tail_samples'], len(index) - count)
            self.assertAlmostEqual(item['requested_gate_start_s'], starts[j])
        self.assertEqual([hashlib.sha256(values.tobytes()).digest() for values in preview.samples], raw_hashes)
        json.dumps(metadata, allow_nan=False)

    def test_tilted_gate_reports_incomplete_traces_and_other_tools_require_rectangles(self):
        from segd_imager.qc.fk_filter import analyze_fk
        from segd_imager.qc.linear_noise import LinearNoiseParameters, isolate_near_zero
        from segd_imager.qc.local_semblance import SemblanceParameters, local_semblance

        preview = preview_of([np.cos(np.arange(128))] * 3, t0=0.)
        region = RegionSelection(.02, .07, 0, 3, right_time_shift_s=.15)
        result = analyze_region(preview, preview.samples, region)
        self.assertEqual(result.metadata['used_trace_count'], 1)
        self.assertEqual(result.metadata['samples_per_trace'], 50)
        self.assertEqual([entry['reason'] for entry in result.metadata['skipped_traces']],
                         ['tilted_gate_outside_loaded_samples'] * 2)
        self.assertAlmostEqual(result.metadata['actual_time_start_s'], .045)
        self.assertAlmostEqual(result.metadata['actual_time_end_exclusive_s'], .095)
        for calculate, extra in ((analyze_fk, ()), (isolate_near_zero, (LinearNoiseParameters(),)),
                                 (local_semblance, (SemblanceParameters(),))):
            with self.subTest(tool=calculate.__name__), self.assertRaisesRegex(ValueError, 'dikdörtgen alan'):
                calculate(preview, region, *extra)

    def test_nonzero_t0_half_open_boundaries_exact_slices(self):
        preview = preview_of([np.arange(2000.), np.arange(2000.)])
        t0, dt = preview.traces[0].t0, preview.traces[0].dt
        region = RegionSelection(t0+100*dt, t0+400*dt, 0, 2)
        result = analyze_region(preview, preview.samples, region)
        for item in result.metadata['trace_slices']:
            self.assertEqual((item['sample_start'], item['sample_stop']), (100, 400))
        self.assertAlmostEqual(result.metadata['actual_time_start_s'], t0+.1)
        self.assertAlmostEqual(result.metadata['actual_last_sample_time_s'], t0+.399)
        self.assertAlmostEqual(result.metadata['frequency_bin_spacing_hz'], 1/.3)
        self.assertEqual(result.metadata['trace_slices'][0]['record_trace_index'], 12)

    def test_non_grid_requested_time_and_loaded_clipping_report(self):
        preview = preview_of([np.arange(2000.)])
        preview.truncated_samples = True
        preview.traces[0] = replace(preview.traces[0], nsamples=9000)
        t0 = preview.traces[0].t0
        result = analyze_region(preview, preview.samples, RegionSelection(t0+.1002, t0+.4002, 0, 1))
        self.assertEqual((result.metadata['trace_slices'][0]['sample_start'],
                          result.metadata['trace_slices'][0]['sample_stop']), (101, 401))
        clipped = analyze_region(preview, None, RegionSelection(t0-2, t0+8, 0, 1))
        self.assertTrue(clipped.metadata['preview_truncated_samples'])
        self.assertTrue(clipped.metadata['trace_slices'][0]['clipped_to_loaded'])
        self.assertEqual(clipped.metadata['samples_per_trace'], 2000)

    def test_roi_gaps_skip_whole_trace_no_zero_fill(self):
        x = np.sin(2*np.pi*40*np.arange(1000)*.001)
        preview = preview_of([x, x])
        preview.samples[1] = preview.samples[1].copy()
        preview.samples[1][400] = np.nan
        result = analyze_region(preview, preview.samples, full_region(preview))
        self.assertEqual(result.metadata['used_trace_count'], 1)
        self.assertEqual(result.metadata['skipped_traces'][0]['invalid_samples'], 1)
        self.assertEqual(result.metadata['skipped_traces'][0]['reason'], 'nonfinite_samples')
        single = preview_of([x])
        expected = analyze_region(single, single.samples, full_region(single))
        np.testing.assert_array_equal(result.raw_psd, expected.raw_psd)
        # A gap outside the selected ROI does not invalidate its finite segment.
        local = analyze_region(preview, preview.samples,
                               RegionSelection(preview.traces[0].t0, preview.traces[0].t0+.2, 0, 2))
        self.assertEqual(local.metadata['used_trace_count'], 2)

    def test_masked_samples_are_skipped_without_changing_masks(self):
        preview = preview_of([np.arange(100.), np.arange(100.)])
        masked = np.ma.array(preview.samples[1], mask=False)
        masked.mask[35] = True
        preview.samples[1] = masked
        result = analyze_region(preview, preview.samples, full_region(preview))
        self.assertEqual(result.metadata['skipped_traces'][0]['reason'], 'masked_samples')
        self.assertEqual(result.metadata['skipped_traces'][0]['masked_samples'], 1)
        self.assertTrue(masked.mask[35])

    def test_unknown_trace_start_is_skipped_without_using_the_placeholder_grid(self):
        known = np.arange(100.)
        preview = preview_of([known*100, known])
        preview.traces[0] = replace(preview.traces[0], t0=0., timing_known=False)
        trace = preview.traces[1]
        result = analyze_region(preview, preview.samples, RegionSelection(trace.t0, trace.t0+.1, 0, 2))
        self.assertEqual(result.metadata['used_trace_count'], 1)
        self.assertEqual(result.metadata['skipped_traces'], [{'page_trace_index': 0, 'reason': 'unknown_trace_start'}])
        self.assertNotIn('time_start_s', result.metadata['trace_slices'][0])
        expected = preview_of([known])
        np.testing.assert_array_equal(result.raw_psd, analyze_region(expected, expected.samples, full_region(expected)).raw_psd)

    def test_no_finite_contributors_is_controlled_error(self):
        preview = preview_of([np.full(100, np.nan)])
        with self.assertRaisesRegex(ValueError, 'kesintisiz'):
            analyze_region(preview, preview.samples, full_region(preview))

    def test_invalid_display_preserves_raw_result_and_same_contributors(self):
        preview = preview_of([np.arange(100.), np.arange(100.)])
        for shown, error in ((preview.samples, 'Geçersiz Nyquist bandı'), (None, None),
                             ([np.arange(100.)], None),
                             ([np.arange(100.), np.full(100, np.nan)], None),
                             ([np.arange(99.), np.arange(100.)], None)):
            with self.subTest(error=error, shown=shown is None):
                result = analyze_region(preview, shown, full_region(preview), display_error=error)
                self.assertIsNone(result.shown_psd)
                self.assertIsNone(result.shown_db)
                self.assertIsNotNone(result.raw_db)
                self.assertTrue(result.metadata['shown_omission_reason'])

    def test_all_zero_and_constant_have_no_invented_db_reference(self):
        for values in (np.zeros(100), np.full(100, 5.)):
            preview = preview_of([values])
            result = analyze_region(preview, preview.samples, full_region(preview))
            np.testing.assert_array_equal(result.raw_psd, 0.)
            self.assertIsNone(result.raw_db)
            self.assertIsNone(result.shown_db)
            self.assertIsNone(result.metadata['relative_reference_raw_psd_peak'])
            self.assertEqual(result.metadata['reference_status'], 'no_positive_raw_psd_reference')
            json.dumps(result.metadata, allow_nan=False)

    def test_invalid_short_or_empty_selection_is_controlled(self):
        preview = preview_of([np.arange(100.)])
        t0 = preview.traces[0].t0
        for region in (RegionSelection(t0, t0+.01, 0, 1), RegionSelection(t0+2, t0+3, 0, 1),
                       RegionSelection(1, 1, 0, 1), RegionSelection(float('nan'), 1, 0, 1),
                       RegionSelection(0, 1, -1, 1), RegionSelection(0, 1, 0, 2),
                       RegionSelection(0, 1, 0, 0), RegionSelection(0, 1, 0., 1)):
            with self.subTest(region=region), self.assertRaises(ValueError):
                analyze_region(preview, preview.samples, region)

    def test_mixed_channel_metadata_and_timing_grids_rejected(self):
        for field, value in (('dt', .002), ('dt', float('nan')), ('channel_type', 2),
                             ('channel_set', 3), ('t0', .13775), ('t0', float('nan'))):
            preview = preview_of([np.arange(1000.), np.arange(1000.)])
            preview.traces[1] = replace(preview.traces[1], **{field: value})
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                analyze_region(preview, preview.samples, full_region(preview))

    def test_unequal_clipped_lengths_rejected_instead_of_interpolated(self):
        preview = preview_of([np.arange(1000.), np.arange(700.)])
        with self.assertRaisesRegex(ValueError, 'uyuşmuyor'):
            analyze_region(preview, preview.samples, full_region(preview))

    def test_resource_budgets_rejected_before_fft(self):
        oversized = preview_of([np.zeros(MAX_FFT_SAMPLES+1)])
        many = preview_of([np.zeros(16)]*(MAX_TRACES+1))
        with patch('numpy.fft.rfft', side_effect=AssertionError('FFT must not run')):
            for preview in (oversized, many):
                with self.subTest(traces=len(preview.samples)), self.assertRaisesRegex(ValueError, 'bütçe'):
                    analyze_region(preview, None, full_region(preview))
            preview = preview_of([np.zeros(100)])
            with patch('segd_imager.render.region_spectrum.MAX_SOURCE_BYTES', 32):
                with self.assertRaisesRegex(ValueError, 'bütçe'):
                    analyze_region(preview, None, full_region(preview))

    def test_overflow_does_not_return_nonfinite_psd(self):
        preview = preview_of([np.array([1e308, -1e308]*50)])
        with self.assertRaisesRegex(ValueError, 'float64'):
            analyze_region(preview, preview.samples, full_region(preview))

    def test_unresolvable_or_overflowing_sample_clock_is_controlled(self):
        for dt, t0 in ((1e-320, 0.), (1e307, 0.), (.001, 1e20)):
            preview = preview_of([np.arange(100.)], dt=dt, t0=t0)
            # Valid requested finite bounds must not yield inf/nan frequencies.
            with self.subTest(dt=dt, t0=t0), self.assertRaises(ValueError):
                analyze_region(preview, preview.samples, RegionSelection(0., 1., 0, 1))


if __name__ == '__main__':
    unittest.main()
