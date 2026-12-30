"""Display gain interaction and immutable raw/band/spectrum acceptance."""
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
import math
from unittest.mock import patch

import numpy as np
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QGroupBox, QLabel, QTableWidgetItem

from segd_imager.render.gain import GainParameters
from segd_imager.render.display import density_column
from segd_imager.render.region_spectrum import RegionSelection
from segd_imager.render.traceplot import trace_segments
from tests.test_comparison_ui import MainViewFixtureCase


class GainUITests(MainViewFixtureCase):
    def settle(self):
        for _ in range(4):
            self.app.processEvents()
            QTest.qWait(2)

    def choose(self, combo, value):
        index = combo.findData(value)
        self.assertGreaterEqual(index, 0, value)
        combo.setCurrentIndex(index)
        self.settle()

    def assert_buffers_unchanged(self, raw, copies, band):
        wave = self.window.waveform
        for actual, original, values in zip(wave.preview.samples, raw, copies):
            self.assertIs(actual, original)
            self.assertFalse(actual.flags.writeable)
            np.testing.assert_array_equal(actual, values)
        self.assertEqual([id(a) for a in wave.display_samples], [id(a) for a in band])

    def test_original_gain_method_and_parameter_names_keep_their_runtime_keys(self):
        window = self.window
        controls = window.gain_controls
        page = window.context_pages['kazanc']
        titles = {group.title() for group in page.findChildren(QGroupBox)}
        self.assertTrue({'Fixed / Static Gain', 'Trace Balancing', 'Time-Variant Gain'} <= titles)
        choices = {controls.method_selector.itemData(i): controls.method_selector.itemText(i)
                   for i in range(controls.method_selector.count())}
        self.assertTrue({'off', 'fixed', 'rms', 'mean_abs', 'absolute_peak',
                         'absolute_quantile', 'power', 'exponential_db', 'knots_db',
                         'legacy_trace', 'agc_rms', 'agc_mean_abs'} <= choices.keys())
        for key, technical_name in (('fixed', 'Fixed / Static Gain'), ('rms', 'RMS'),
                                    ('mean_abs', 'Mean Absolute'), ('absolute_peak', 'Absolute Peak'),
                                    ('absolute_quantile', 'Absolute Quantile'), ('power', 'Power Law'),
                                    ('exponential_db', 'Exponential'), ('knots_db', 'User-Defined Curve')):
            self.assertIn(technical_name, choices[key])
        self.assertEqual([controls.gate_mode.itemText(i) for i in range(controls.gate_mode.count())],
                         ['Loaded Samples', 'Time Gate'])
        labels = {label.text() for label in page.findChildren(QLabel)}
        expected = {'Gain Factor', 'Gain (dB)', 'Method', 'Target Level', 'Quantile',
                    'Estimation Gate', 'Gate Start', 'Gate End · excl.', 'Time Exponent (p)',
                    'Time Floor', 'Reference Time', 'Rate', 'Reference', 'Clip',
                    'Min. Valid Samples', 'Min. Valid Fraction', 'Absolute Floor', 'Relative Floor'}
        self.assertTrue(expected <= labels, sorted(expected-labels))
        self.assertEqual(controls.knots_table.horizontalHeaderItem(0).text(), 'Time (s)')
        self.assertEqual(controls.knots_table.horizontalHeaderItem(1).text(), 'Gain (dB)')
        filters = window.filter_controls.first.mode
        self.assertEqual(filters.itemText(filters.findData('cosine')), 'Cosine Bandpass')
        self.assertEqual(filters.itemText(filters.findData('dc')), 'DC Removal (Mean)')
        filter_labels = {label.text() for label in window.filter_toolbar.findChildren(QLabel)}
        self.assertTrue({'f1 · Low Stop (Hz)', 'f2 · Passband Start (Hz)',
                         'f3 · Passband End (Hz)', 'f4 · High Stop (Hz)'} <= filter_labels)

    def test_waiting_and_inactive_gain_parameters_use_native_json_scalars(self):
        window, wave = self.window, self.window.waveform
        parameters = replace(GainParameters(), target_level=np.float64(1.),
                             minimum_valid_samples=np.int64(32))
        self.assertIsNone(wave.preview)
        self.assertTrue(window.apply_gain_settings(parameters))
        self.assertEqual(wave.gain_status['status'], 'waiting')
        waiting = wave.gain_status['parameters']
        self.assertIs(type(waiting['target_level']), float)
        self.assertIs(type(waiting['minimum_valid_samples']), int)
        json.dumps(wave.gain_status, allow_nan=False)
        self.add_records()
        self.assertFalse(wave.gain_active)
        json.dumps(wave.gain_status, allow_nan=False)
        path = self.root/'inactive-numpy-gain-report.json'
        window.write_report(path)
        report = json.loads(path.read_text(encoding='utf-8'))
        self.assertEqual(report['display']['gain_settings']['parameters']['minimum_valid_samples'], 32)
        self.assertFalse(report['samples_included'])

    def test_gain_families_live_in_a_closable_floating_window(self):
        self.add_records(channels=48)
        window, wave = self.window, self.window.waveform
        self.choose(window.single_trace_pitch, None)
        window.close_context()
        self.settle()
        size = wave.width(), wave.height()
        viewport = wave.window, wave.trace_window
        window.open_context('kazanc')
        self.settle()
        controls = window.gain_controls
        self.assertTrue(window.context_sidebar.isVisible())
        self.assertEqual((wave.width(), wave.height()), size)
        self.assertTrue(window.context_sidebar.isWindow())
        self.assertFalse(window.context_sidebar.isModal())
        self.assertLessEqual(window.navigation_toolbar.height(), 100)
        page = window.context_pages['kazanc']
        for control in (window.gain, controls.gain_db, controls.method_selector,
                        controls.apply_button, controls.reset_button):
            self.assertTrue(page.isAncestorOf(control))
        self.assertTrue(controls.method_selector.isEnabled())
        self.assertTrue(controls.apply_button.isEnabled())
        self.assertTrue(controls.reset_button.isEnabled())
        self.assertEqual(controls.method_selector.currentData(), 'off')
        self.assertFalse(controls.agc_group.isVisible())
        for mode in ('fixed',):
            self.choose(controls.method_selector, mode)
            for field in (window.gain, controls.gain_db):
                self.assertTrue(field.isEnabled())
                self.assertTrue(field.parentWidget().rect().contains(field.geometry()),
                                'Fixed gain fields must fit under their labels without clipping')
        window.close_context()
        self.settle()
        self.assertFalse(window.context_sidebar.isVisible())
        self.assertEqual((wave.width(), wave.height()), size)
        self.assertEqual((wave.window, wave.trace_window), viewport)

    def test_fixed_linear_and_db_are_one_draft_gain_and_reference_is_stable(self):
        self.add_records()
        window, wave = self.window, self.window.waveform
        controls = window.gain_controls
        self.choose(controls.method_selector, 'fixed')
        reference = wave.scale
        original = wave.render_amplitudes(0).copy()
        with patch('numpy.fft.rfft', side_effect=AssertionError('Fixed gain repeated FFT')), \
             patch('segd_imager.ui.waveform.bandpass_display', side_effect=AssertionError('Fixed gain repeated band')):
            window.gain.setValue(2.)
            self.settle()
            self.assertAlmostEqual(controls.gain_db.value(), 20.*math.log10(2.), places=3)
            self.assertEqual(wave.gain, 1., 'Fixed editing must remain a draft until Apply')
            np.testing.assert_array_equal(wave.render_amplitudes(0), original)
            controls.apply_button.click()
            self.settle()
            self.assertEqual(wave.gain, 2.)
            np.testing.assert_allclose(wave.render_amplitudes(0), original*2.)
            controls.gain_db.setValue(-6.0206)
            self.settle()
            self.assertAlmostEqual(window.gain.value(), .5, places=3)
            self.assertEqual(wave.gain, 2.)
            controls.apply_button.click()
            self.settle()
            self.assertAlmostEqual(wave.gain, .5, places=3)
            np.testing.assert_allclose(wave.render_amplitudes(0), original*.5, rtol=.001, atol=1e-12)
        self.assertEqual(wave.scale, reference)

    def test_each_balancing_choice_requires_apply_and_has_explicit_runtime_parameters(self):
        self.add_records()
        window, wave = self.window, self.window.waveform
        controls = window.gain_controls
        for mode in ('rms', 'mean_abs', 'absolute_peak', 'absolute_quantile'):
            before = wave.gain_parameters
            self.choose(controls.method_selector, mode)
            self.assertEqual(wave.gain_parameters, before, 'Editing must not apply a half-complete form')
            controls.target_level.setValue(.8)
            controls.quantile_percent.setValue(95.)
            controls.apply_button.click()
            self.settle()
            self.assertEqual(wave.gain_parameters.balance_mode, mode)
            self.assertEqual(wave.gain_parameters.target_level, .8)
            if mode == 'absolute_quantile':
                self.assertEqual(wave.gain_parameters.quantile_percent, 95.)
            self.assertFalse(wave.per_trace)
            self.assertFalse(wave.gain_status.get('processing_input', False))

    def test_explicit_time_curves_and_knots_apply_without_changing_native_sample_time(self):
        self.add_records()
        window, wave = self.window, self.window.waveform
        controls = window.gain_controls
        original_time = [(t.t0, t.dt, t.nsamples) for t in wave.preview.traces]
        self.choose(controls.method_selector, 'power')
        controls.power_exponent.setValue(1.5)
        controls.power_floor_ms.setValue(20.)
        controls.power_reference_s.setValue(1.)
        controls.apply_button.click()
        self.settle()
        self.assertEqual(wave.gain_parameters.curve_mode, 'power')
        self.assertEqual(wave.gain_parameters.power_floor_seconds, .02)
        self.choose(controls.method_selector, 'exponential_db')
        controls.rate_db_per_second.setValue(6.)
        controls.apply_button.click()
        self.settle()
        self.assertEqual(wave.gain_parameters.rate_db_per_second, 6.)
        self.choose(controls.method_selector, 'knots_db')
        for row, pair in enumerate(((0., -3.), (1., 6.))):
            for column, value in enumerate(pair):
                controls.knots_table.setItem(row, column, QTableWidgetItem(str(value)))
        controls.apply_button.click()
        self.settle()
        self.assertEqual(wave.gain_parameters.knots_db, ((0., -3.), (1., 6.)))
        self.assertEqual([(t.t0, t.dt, t.nsamples) for t in wave.preview.traces], original_time)

    def test_invalid_parameters_and_invalid_knot_edit_preserve_last_valid_gain(self):
        self.add_records()
        window, wave = self.window, self.window.waveform
        valid = replace(GainParameters(), curve_mode='exponential_db', rate_db_per_second=3.)
        self.assertTrue(window.apply_gain_settings(valid))
        original, report = wave.gain_parameters, deepcopy(wave.gain_status)
        rendered = wave.render_amplitudes(0).copy()
        for candidate in (replace(valid, gate_seconds=(1., .5)),
                          replace(valid, power_floor_seconds=0.),
                          replace(valid, knots_db=((0., 0.), (0., 6.))),
                          replace(valid, rate_db_per_second=float('nan'))):
            self.assertFalse(window.apply_gain_settings(candidate))
            self.assertEqual(wave.gain_parameters, original)
            self.assertEqual(wave.gain_status, report)
            np.testing.assert_array_equal(wave.render_amplitudes(0), rendered)
        controls = window.gain_controls
        self.choose(controls.method_selector, 'knots_db')
        controls.knots_table.setItem(1, 0, QTableWidgetItem('not a time'))
        controls.apply_button.click()
        self.settle()
        self.assertEqual(wave.gain_parameters, original)
        np.testing.assert_array_equal(wave.render_amplitudes(0), rendered)
        self.assertTrue(controls.status.text())

    def test_gain_and_reset_preserve_raw_band_roi_psd_view_and_record(self):
        paths = self.add_records()
        window, wave = self.window, self.window.waveform
        wave.set_view((.4, 1.2), (1., 10.))
        window.open_context('inceleme')
        window.region_mode_button.setChecked(True)
        wave.set_region(RegionSelection(.5, 1., 2, 8))
        self.settle()
        preview = wave.preview
        raw = tuple(preview.samples)
        copies = tuple(a.copy() for a in raw)
        band = tuple(wave.display_samples)
        view, roi = (wave.window, wave.trace_window), wave.region
        result, curves = window.spectrum.region_result, window.spectrum.plot.curves
        self.assertIsNotNone(result)
        filter_state = wave.band_enabled, wave.band_corners, wave.center_dc
        with patch('numpy.fft.rfft', side_effect=AssertionError('Gain repeated raw/band PSD')), \
             patch('segd_imager.ui.waveform.bandpass_display', side_effect=AssertionError('Gain repeated band')):
            candidate = replace(GainParameters(), balance_mode='rms')
            self.assertTrue(window.apply_gain_settings(candidate))
            self.assertTrue(window.apply_gain_settings(GainParameters(), fixed_factor=2., method='fixed'))
            window.reset_gain_settings()
            self.settle()
        self.assertEqual(wave.gain_parameters, GainParameters())
        self.assertEqual(window.gain.value(), 1.)
        self.assertIs(wave.preview, preview)
        self.assertEqual((wave.window, wave.trace_window), view)
        self.assertEqual(wave.region, roi)
        self.assertEqual((wave.band_enabled, wave.band_corners, wave.center_dc), filter_state)
        self.assertIs(window.spectrum.region_result, result)
        self.assertIs(window.spectrum.plot.curves, curves)
        self.assert_buffers_unchanged(raw, copies, band)
        self.assertEqual(hashlib.sha256(paths[0].read_bytes()).hexdigest(), self.source_digests[paths[0]])

    def test_legacy_trace_p98_is_an_explicit_exclusive_method(self):
        self.add_records()
        window, wave = self.window, self.window.waveform
        self.assertFalse(window.normalization.isEnabled())
        self.assertTrue(window.apply_gain_settings(GainParameters(), method='legacy_trace'))
        self.assertTrue(wave.per_trace)
        self.assertEqual(wave.gain, 1.)
        self.assertEqual(wave.gain_parameters, GainParameters())
        self.assertEqual(window._applied_gain_method, 'legacy_trace')
        self.assertTrue(window.apply_gain_settings(replace(GainParameters(), balance_mode='absolute_quantile')))
        self.assertFalse(wave.per_trace)
        self.assertEqual(wave.gain, 1.)
        self.assertEqual(window.normalization.currentData(), 'global')
        self.assertEqual(wave.gain_parameters.balance_mode, 'absolute_quantile')

    def test_shared_comparison_rejects_balance_and_time_without_disabling_them(self):
        self.add_records()
        window, wave = self.window, self.window.waveform
        window.open_field_comparison()
        self.settle()
        self.assertEqual(window.amplitude_mode.currentData(), 'shared')
        for candidate in (replace(GainParameters(), balance_mode='rms'),
                          replace(GainParameters(), curve_mode='power', power_exponent=1.)):
            self.assertFalse(window.apply_gain_settings(candidate))
            self.assertTrue(window.compare_button.isChecked())
            self.assertEqual(window.amplitude_mode.currentData(), 'shared')
            self.assertEqual(wave.gain_parameters, GainParameters())
        self.choose(window.amplitude_mode, 'independent')
        candidate = replace(GainParameters(), balance_mode='rms')
        self.assertTrue(window.apply_gain_settings(candidate))
        window.gain.setValue(2.)
        self.settle()
        self.assertEqual(wave.gain, 1.)
        self.assertEqual(window.raw_waveform.gain_parameters, GainParameters())
        self.assertEqual(window.raw_waveform.gain, 1.)
        self.choose(window.amplitude_mode, 'shared')
        self.assertEqual(window.amplitude_mode.currentData(), 'independent')
        self.assertEqual(wave.gain_parameters, candidate)
        self.assertTrue(window.compare_button.isChecked())
        window.compare_button.setChecked(False)
        self.settle()
        self.choose(window.amplitude_mode, 'shared')
        window.open_field_comparison()
        self.settle()
        self.assertFalse(window.compare_button.isChecked())
        self.assertEqual(wave.gain_parameters, candidate)

    def test_view_navigation_preserves_coefficients_and_shot_change_preserves_recipe(self):
        self.add_records(count=2)
        window, wave = self.window, self.window.waveform
        candidate = replace(GainParameters(), balance_mode='mean_abs')
        self.assertTrue(window.apply_gain_settings(candidate))
        rendered = wave.render_amplitudes(0).copy()
        state = deepcopy(wave.gain_status)
        with patch('numpy.fft.rfft', side_effect=AssertionError('Gain navigation repeated FFT')):
            wave.set_view((.4, 1.2), (1., 10.))
            window.open_context('kazanc')
            window.close_context()
            self.settle()
        self.assertEqual(wave.gain_status, state)
        np.testing.assert_array_equal(wave.render_amplitudes(0), rendered)
        uid = wave.preview.record_uid
        window.shot_next.click()
        self.wait_idle()
        self.settle()
        self.assertNotEqual(wave.preview.record_uid, uid)
        self.assertEqual(wave.gain_parameters, candidate)

    def test_diagnostic_report_includes_gain_recipe_and_no_seismic_sample_payload(self):
        self.add_records()
        window, wave = self.window, self.window.waveform
        candidate = replace(GainParameters(), curve_mode='knots_db', knots_db=((0., 0.), (1., 6.)))
        self.assertTrue(window.apply_gain_settings(candidate))
        path = self.root/'gain-report.json'
        window.write_report(path)
        report = json.loads(path.read_text(encoding='utf-8'))
        self.assertFalse(report['samples_included'])
        serialized = json.dumps(report['display'], ensure_ascii=False, allow_nan=False)
        self.assertIn('display-gain-1', serialized)
        self.assertIn('curve_mode', serialized)
        self.assertIn('knots_db', serialized)
        self.assertIn(wave.preview.record_uid, serialized)
        self.assertFalse(report['display']['processing_applied'])

    def test_time_gain_reaches_wiggle_and_density_at_full_resolution_before_lod(self):
        self.add_records(channels=2)
        window, wave = self.window, self.window.waveform
        window.resize(1000, 600)
        wave.set_view(wave.extent, (0., 2.))
        candidate = replace(GainParameters(), curve_mode='exponential_db', rate_db_per_second=6.)
        self.assertTrue(window.apply_gain_settings(candidate))
        self.settle()
        expected = [wave.render_amplitudes(j).copy() for j in range(2)]
        for mode, target, implementation in (
            ('wiggle', 'segd_imager.ui.waveform.trace_segments', trace_segments),
            ('density', 'segd_imager.ui.waveform.density_column', density_column),
        ):
            # Verify the cold calculation input. Compatible warm paths/columns
            # are now deliberately reused across display mode changes.
            wave._path_cache.clear()
            wave._density_cache.clear()
            wave._frame_cache.clear()
            wave._render_frame = None
            with patch(target, wraps=implementation) as reducer:
                wave.set_mode(mode)
                wave.grab()
            self.assertEqual(reducer.call_count, 2)
            for call, values in zip(reducer.call_args_list, expected):
                self.assertEqual(len(call.args[0]), len(wave.display_samples[0]))
                np.testing.assert_array_equal(call.args[0], values)

    def test_apply_and_reset_stay_accessible_while_long_gain_form_scrolls(self):
        self.add_records()
        window = self.window
        window.open_context('kazanc')
        controls = window.gain_controls
        self.choose(controls.method_selector, 'rms')
        self.choose(controls.method_selector, 'knots_db')
        controls.advanced_group.setChecked(True)
        self.settle()
        scroll = controls.page.verticalScrollBar()
        self.assertGreater(scroll.maximum(), 0)
        for position in (0, scroll.maximum()):
            scroll.setValue(position)
            self.settle()
            for button in (controls.apply_button, controls.reset_button):
                center = button.mapTo(controls.page, button.rect().center())
                self.assertTrue(controls.page.rect().contains(center))
                self.assertTrue(button.isVisible())
                self.assertTrue(button.isEnabled())

    def test_disclosure_does_not_enable_shared_comparison_owned_disabled_normalization(self):
        self.add_records()
        window = self.window
        window.compare_button.setChecked(True)
        self.settle()
        self.assertFalse(window.normalization.isEnabled())
        window.open_context('kazanc')
        reference = window.gain_controls.reference_group
        for expanded in (True, False, True):
            reference.setChecked(expanded)
            self.settle()
            self.assertEqual(reference.isChecked(), expanded)
            self.assertFalse(window.normalization.isEnabled(), 'Disclosure must not override comparison ownership')
        window.compare_button.setChecked(False)
        self.settle()
        self.assertFalse(window.normalization.isEnabled(), 'Reference mode is derived from the applied method')

    def test_single_gain_view_can_explicitly_choose_independent_comparison_before_opening_pair(self):
        self.add_records()
        window = self.window
        candidate = replace(GainParameters(), balance_mode='rms')
        self.assertTrue(window.apply_gain_settings(candidate))
        self.assertFalse(window.compare_button.isChecked())
        self.assertTrue(window.amplitude_mode.isEnabled(), 'The offered conflict resolution must be operable')
        self.choose(window.amplitude_mode, 'independent')
        window.compare_button.setChecked(True)
        self.settle()
        self.assertTrue(window.compare_button.isChecked())
        self.assertEqual(window.amplitude_mode.currentData(), 'independent')
        self.assertEqual(window.waveform.gain_parameters, candidate)
        self.assertEqual(window.raw_waveform.gain_parameters, GainParameters())

    def test_custom_knot_curve_survives_off_apply_and_explicit_reopening(self):
        self.add_records()
        window, wave = self.window, self.window.waveform
        controls = window.gain_controls
        self.choose(controls.method_selector, 'knots_db')
        points = ((0., -4.), (1.5, 8.))
        for row, pair in enumerate(points):
            for column, value in enumerate(pair):
                controls.knots_table.setItem(row, column, QTableWidgetItem(str(value)))
        controls.apply_button.click()
        self.settle()
        self.assertEqual(wave.gain_parameters.knots_db, points)
        self.choose(controls.method_selector, 'off')
        controls.apply_button.click()
        self.settle()
        self.assertEqual(wave.gain_parameters.curve_mode, 'off')
        self.choose(controls.method_selector, 'knots_db')
        controls.apply_button.click()
        self.settle()
        self.assertEqual(wave.gain_parameters.curve_mode, 'knots_db')
        self.assertEqual(wave.gain_parameters.knots_db, points)

    def test_hidden_invalid_power_fields_do_not_block_off_or_exponential_curve(self):
        self.add_records()
        window, wave = self.window, self.window.waveform
        controls = window.gain_controls
        self.choose(controls.method_selector, 'power')
        controls.power_floor_ms.setValue(20.)
        controls.power_reference_s.setValue(.001)
        controls.apply_button.click()
        self.settle()
        self.assertEqual(wave.gain_parameters, GainParameters())
        self.choose(controls.method_selector, 'off')
        controls.apply_button.click()
        self.settle()
        self.assertEqual(wave.gain_parameters.curve_mode, 'off')
        self.assertNotIn('uygulanmadı', controls.status.text().casefold())
        # A hidden control may contain a stale draft; only the selected curve
        # should decide whether that draft is an applicable input.
        controls.power_floor_ms.setValue(20.)
        controls.power_reference_s.setValue(.001)
        self.choose(controls.method_selector, 'exponential_db')
        controls.rate_db_per_second.setValue(3.)
        controls.apply_button.click()
        self.settle()
        self.assertEqual(wave.gain_parameters.curve_mode, 'exponential_db')
        self.assertEqual(wave.gain_parameters.rate_db_per_second, 3.)
        accepted = wave.gain_parameters
        self.choose(controls.method_selector, 'power')
        controls.power_floor_ms.setValue(20.)
        controls.power_reference_s.setValue(.001)
        controls.apply_button.click()
        self.settle()
        self.assertEqual(wave.gain_parameters, accepted)

