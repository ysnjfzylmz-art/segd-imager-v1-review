"""Field QC filters on known signals and the desktop inspection path."""
from dataclasses import replace
from pathlib import Path
import hashlib
import unittest

import numpy as np
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtTest import QTest

from segd_imager.io.segd.reader import Preview, Trace
from segd_imager.render.field_filter import (
    EDGE, UNFILTERED, FieldFilter, FilterRecipe, design_filter, filter_preview, filter_trace,
    response_amplitude, validate_recipe,
)
from segd_imager.render.display import bandpass_display
from segd_imager.render.region_spectrum import RegionSelection, analyze_region
from tests.test_comparison_ui import MainViewFixtureCase


class FieldFilterTests(unittest.TestCase):
    def test_masked_impulse_cannot_leak_across_gap_or_create_a_filtered_event(self):
        values = np.zeros(3001, dtype=np.int32)
        values[1500] = 1_000_000
        masked = np.ma.array(values, mask=values != 0)
        masked.setflags(write=False)
        trace = Trace(1, 1, 1, 0, len(values), .001, 0., 0)
        preview = Preview('masked', [trace], [masked], 1, False)
        cosine = FieldFilter('cosine', (10., 15., 180., 240.))
        sos = FieldFilter('bandpass', (10., 120.), order=4)
        notch = FieldFilter('notch', (50.,), q=30.)
        for settings in (sos, cosine, (cosine, notch), (notch, sos)):
            with self.subTest(settings=settings):
                result = filter_preview(preview, settings)
                filtered = result.traces[0]
                self.assertEqual(filtered.applied_segments, 2)
                self.assertEqual((filtered.missing_samples, filtered.failed_samples, filtered.short_samples), (1, 0, 0))
                self.assertTrue(np.isnan(filtered.values[1500]))
                self.assertTrue((filtered.values[~masked.mask] == 0.).all())
                self.assertEqual(filtered.flags[1499], EDGE)
                self.assertEqual(filtered.flags[1501], EDGE)
                self.assertFalse(filtered.values.flags.writeable)
        self.assertEqual(masked.data[1500], 1_000_000)
        np.testing.assert_array_equal(np.flatnonzero(masked.mask), [1500])

    def test_legacy_cosine_spectrum_guards_both_sides_of_a_masked_run(self):
        values = np.sin(2 * np.pi * 60 * np.arange(3001) * .001)
        masked = np.ma.array(values, mask=False)
        masked.mask[[999, 2000]] = True
        trace = Trace(1, 1, 1, 0, len(values), .001, 0., 0)
        preview = Preview('masked-edges', [trace], [masked], 1, False)
        corners = (10., 15., 180., 240.)
        band = bandpass_display(masked, trace.dt, corners)
        result = analyze_region(preview, [band.values], RegionSelection(1., 2., 0, 1),
                                legacy_band_corners=corners)
        self.assertEqual(band.edge_samples, 200)
        self.assertEqual(result.metadata['samples_per_trace'], 600)
        limits = result.metadata['trace_slices'][0]
        self.assertEqual((limits['sample_start'], limits['sample_stop']), (1200, 1800))

    def test_cosine_then_notch_keeps_gaps_native_order_and_both_edge_margins(self):
        dt = .002
        time = np.arange(6000) * dt
        tone = np.sin(2 * np.pi * 50 * time) + np.sin(2 * np.pi * 80 * time)
        tone[3300:3330] = np.nan
        tone[5994:] = np.inf
        trace = Trace(number=1, channel_set=1, channel_type=1, data_offset=0,
                      nsamples=len(time), dt=dt, t0=.11, edit_code=0)
        tone.setflags(write=False)
        cosine = FieldFilter('cosine', (10., 15., 120., 180.))
        notch = FieldFilter('notch', (50.,), q=30.)
        validate_recipe(FilterRecipe(cosine, notch))
        original = Preview('cascade', [trace], [tone], 1, False)
        result = filter_preview(original, (cosine, notch))
        independent = filter_trace(bandpass_display(tone, dt, cosine.frequencies_hz).values, design_filter(notch, dt))
        np.testing.assert_array_equal(result.traces[0].values, independent.values)
        self.assertTrue(np.isnan(result.traces[0].values[3300:3330]).all())
        pad = result.status['sampling_groups'][0]['pad_samples']
        self.assertEqual(pad, 109)
        self.assertTrue((result.traces[0].flags[:pad] == EDGE).all())
        interior = slice(1300, 2800)
        for hz, expected in ((50, 0.), (80, 1.)):
            sinusoid = np.sin(2 * np.pi * hz * time[interior])
            amplitude = np.dot(sinusoid, result.traces[0].values[interior]) / np.dot(sinusoid, sinusoid)
            self.assertAlmostEqual(amplitude, expected, delta=.01)
        self.assertTrue(np.isnan(tone[3300:3330]).all() and np.isinf(tone[5994:]).all())

    def test_compatibility_checks_ordered_cutoffs_dc_and_notch_centers(self):
        high = FieldFilter('highpass', (15.,), order=4)
        low = FieldFilter('lowpass', (120.,), order=4)
        notch = FieldFilter('notch', (50.,), q=30.)
        for recipe in (FilterRecipe(high, low), FilterRecipe(low, high), FilterRecipe(low),
                       FilterRecipe(notch, FieldFilter('notch', (100.,), q=30.))):
            validate_recipe(recipe)
        for recipe in (FilterRecipe(low, low), FilterRecipe(notch, notch),
                       FilterRecipe(FieldFilter('dc', ()), low),
                       FilterRecipe(high, FieldFilter('lowpass', (10.,), order=4))):
            with self.subTest(recipe=recipe), self.assertRaises(ValueError):
                validate_recipe(recipe)

    def test_each_mode_passes_and_rejects_known_tones_at_native_rates(self):
        cases = (
            (FieldFilter('lowpass', (30.,), order=4), 10., 90.),
            (FieldFilter('highpass', (30.,), order=4), 90., 10.),
            (FieldFilter('bandpass', (30., 80.), order=4), 50., 10.),
            (FieldFilter('narrowband', (50., 4.), order=4), 50., 90.),
            (FieldFilter('notch', (50.,), q=30.), 90., 50.),
        )
        for dt in (.001, .002):
            for settings, passing, rejecting in cases:
                with self.subTest(dt=dt, mode=settings.mode):
                    time = np.arange(round(20 / dt)) * dt
                    pass_tone = np.sin(2 * np.pi * passing * time)
                    stop_tone = np.sin(2 * np.pi * rejecting * time)
                    source = pass_tone + stop_tone
                    source.setflags(write=False)
                    design = design_filter(settings, dt)
                    result = filter_trace(source, design)
                    interior = slice(round(4 / dt), round(16 / dt))
                    amplitude = lambda tone: np.dot(result.values[interior], tone[interior]) / np.dot(tone[interior], tone[interior])
                    self.assertGreater(amplitude(pass_tone), .97)
                    self.assertLess(abs(amplitude(stop_tone)), .005)
                    np.testing.assert_array_equal(source, pass_tone + stop_tone)
                    self.assertFalse(result.values.flags.writeable)
                    if settings.mode == 'lowpass':
                        self.assertAlmostEqual(response_amplitude(design, [30.])[0], .5, places=10)

    def test_mixed_nyquist_gaps_short_segments_and_no_gap_bridging(self):
        settings = FieldFilter('lowpass', (70.,), order=4)
        trace = Trace(number=1, channel_set=1, channel_type=1, data_offset=0,
                      nsamples=620, dt=.001, t0=.25, edit_code=0)
        values = np.sin(2 * np.pi * 25 * np.arange(620) * .001)
        values[300:320] = np.nan
        values[600:610] = np.inf
        preview = Preview('mixed', [trace, replace(trace, number=2, dt=.01)], [values, values], 2, False)
        filtered = filter_preview(preview, settings)
        self.assertEqual(filtered.status['invalid_rate_traces'], 1)
        self.assertIn('50 Hz', filtered.status['design_errors'][0])
        self.assertIsNone(filtered.status['error'])
        first, second = filtered.traces
        self.assertEqual(first.applied_segments, 2)
        self.assertEqual(first.short_samples, 10)
        self.assertTrue(np.isnan(first.values[300:320]).all())
        self.assertTrue(np.isnan(first.values[600:]).all())
        self.assertTrue((first.flags[610:] == UNFILTERED).all())
        self.assertTrue((first.flags[320:335] == EDGE).all())
        self.assertTrue(np.isnan(second.values).all())
        np.testing.assert_allclose(first.values[320:600], filter_trace(values[320:600], filtered.designs[.001]).values)
        for invalid in (FieldFilter('bandpass', (80., 30.), order=4), FieldFilter('notch', (50.,), q=0.),
                        FieldFilter('notch', (50.,), q=np.inf), FieldFilter('lowpass', (500.,), order=4)):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                design_filter(invalid, .001)

    def test_local_impulse_common_impulse_and_hyperbolic_moveout(self):
        dt = .002
        time = np.arange(1601) * dt
        offsets = np.arange(12) * 80.
        arrivals = np.sqrt(.65 ** 2 + (offsets / 1900.) ** 2)
        traces = [Trace(number=j + 1, channel_set=1, channel_type=1, data_offset=0,
                        nsamples=len(time), dt=dt, t0=0., edit_code=0) for j in range(len(offsets))]
        clean = [(1 - 2 * z ** 2) * np.exp(-z ** 2) for z in (np.pi * 36 * (time - t) for t in arrivals)]
        local = [a.copy() for a in clean]
        local[3][170] += 5.
        common = [a.copy() for a in local]
        for values in common:
            values[1000] -= 4.
        settings = FieldFilter('bandpass', (14., 96.), order=4)

        def result(samples):
            filtered = filter_preview(Preview('moveout', traces, samples, len(traces), False), settings)
            return np.array([t.values for t in filtered.traces])

        baseline, local_shot, common_shot = map(result, (clean, local, common))
        np.testing.assert_array_equal(local_shot[np.arange(12) != 3], baseline[np.arange(12) != 3])
        local_response = local_shot[3] - baseline[3]
        self.assertEqual(np.argmax(np.abs(local_response)), 170)
        self.assertGreater(local_response[170], 0.)
        self.assertAlmostEqual(local_response[160], local_response[180], places=10)
        common_response = common_shot - local_shot
        np.testing.assert_array_equal(np.argmax(np.abs(common_response), axis=1), 1000)
        self.assertTrue((common_response[:, 1000] < 0.).all())
        measured = time[np.argmax(common_shot[:, 290:455], axis=1) + 290]
        np.testing.assert_allclose(measured, arrivals, rtol=0, atol=dt)


class FieldFilterUITests(MainViewFixtureCase):
    def test_presets_response_shared_scale_cursor_region_and_off(self):
        window = self.window
        window.set_display_preset('field')
        paths = self.add_records(channels=12)
        wave = window.waveform
        raw = wave.preview.samples
        self.assertFalse(wave.filter_active)
        self.assertTrue(all(a is b for a, b in zip(raw, wave.display_samples)))
        self.apply_fixed_gain(.75)
        window.open_context('filtre')
        dialog = window.filter_controls
        self.assertTrue(dialog.tabs.isVisible())
        dialog.raw_spectrum_button.click()
        raw_spectrum = window.spectrum.plot.curves[1].copy()
        self.assertIsNone(window.spectrum.plot.curves[2])
        dialog.preset.setCurrentIndex(1)
        dialog.preset.activated.emit(1)
        self.assertFalse(wave.filter_active)
        dialog.apply_button.click()
        self.assertEqual(wave.field_filter.mode, 'narrowband')
        dialog.response_toggle.setChecked(True)
        self.assertIn('1000', dialog.rate.currentText())
        self.assertIsNotNone(dialog.plot.curves)
        narrow = wave.display_samples[0]
        chain = FilterRecipe(FieldFilter('bandpass', (8., 110.), order=4), FieldFilter('notch', (50.,), q=30.))
        dialog.set_draft(chain)
        self.assertEqual(wave.field_filter.mode, 'narrowband')
        dialog.apply_button.click()
        self.assertEqual(wave.filter_chain, chain.spectral)
        self.assertEqual([stage['mode'] for stage in wave.display_status['field_filter']['stages']], ['bandpass', 'notch'])
        self.assertFalse(np.array_equal(wave.display_samples[0], narrow))
        f, _, db = dialog.plot.curves
        self.assertLess(db[np.searchsorted(f, 50.)], -90.)
        np.testing.assert_array_equal(window.spectrum.plot.curves[1], raw_spectrum)
        dialog.compare_button.click()
        left = window.raw_waveform
        self.assertTrue(window.comparison.enabled)
        QTest.keyClick(wave, Qt.Key.Key_Tab)
        self.app.processEvents()
        self.assertTrue(left.isVisible())
        self.assertFalse(wave.isVisible())
        self.assertEqual(left.center_dc, wave.center_dc)
        QTest.keyClick(left, Qt.Key.Key_Tab)
        self.app.processEvents()
        self.assertTrue(wave.isVisible())
        self.assertFalse(left.isVisible())
        self.assertEqual(wave.scale, left.scale)
        self.assertEqual(wave.gain, left.gain)
        self.assertEqual(wave.gain, .75)
        self.assertIs(wave.preview, left.preview)
        wave.set_view((.5, .95), (1., 11.))
        self.assertEqual((wave.window, wave.trace_window), (left.window, left.trace_window))
        position = wave.plot_rect().center()
        hit = wave.sample_at(position)
        move = QMouseEvent(QEvent.Type.MouseMove, position, position, Qt.MouseButton.NoButton,
                           Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier)
        self.app.sendEvent(wave, move)
        self.assertIn('ms', window.comparison.raw_cursor.text())
        QTest.mouseClick(wave, Qt.MouseButton.LeftButton, pos=position.toPoint())
        self.assertIsNotNone(hit)
        self.assertEqual(wave.inspection_sample, left.inspection_sample)
        self.assertIsNotNone(left.inspection_sample)
        wave.set_region(RegionSelection(.55, .85, 2, 8))
        self.assertEqual(wave.region, left.region)
        self.assertFalse(wave.grab().isNull())
        self.assertFalse(left.grab().isNull())

        filtered = wave.display_samples[0]
        dialog.set_draft(FilterRecipe(chain.first, FieldFilter('notch', (500.,), q=30.)))
        dialog.apply_button.click()
        self.assertIn('2. filtre', dialog.feedback.text())
        self.assertIn('Nyquist', dialog.feedback.text())
        self.assertIs(wave.display_samples[0], filtered)
        self.assertEqual(dialog.applied, chain)
        self.assertIs(left.display_samples[0], raw[0])
        dialog.off_button.click()
        self.assertFalse(wave.filter_active)
        self.assertTrue(all(a is b for a, b in zip(raw, wave.display_samples)))
        # With the spectral filter off only the original PSD is plotted.
        result = window.spectrum.region_result
        self.assertIsNone(result.shown_psd)
        self.assertFalse(result.metadata['shown_branch_available'])
        self.assertIn('filtre kapalı', result.metadata['shown_omission_reason'])
        self.assertIsNone(window.spectrum.plot.curves[2])
        np.testing.assert_array_equal(result.raw_db, window.spectrum.plot.curves[1])
        for path in paths:
            self.assertEqual(hashlib.sha256(Path(path).read_bytes()).hexdigest(), self.source_digests[path])
        self.assertFalse(self.qt_errors)
