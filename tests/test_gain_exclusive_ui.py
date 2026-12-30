"""One applied display-gain method, atomic changes and separate saved drafts."""
from copy import deepcopy
from dataclasses import replace
from unittest.mock import patch

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QTableWidgetItem

from segd_imager.render.gain import GainParameters
from tests.test_comparison_ui import MainViewFixtureCase


class ExclusiveGainUITests(MainViewFixtureCase):
    def settle(self):
        for _ in range(4):
            self.app.processEvents()
            QTest.qWait(2)

    def select(self, key):
        combo = self.window.gain_controls.method_selector
        index = combo.findData(key)
        self.assertGreaterEqual(index, 0, key)
        combo.setCurrentIndex(index)
        self.settle()

    def assert_effective(self, method, balance='off', curve='off', fixed=1., per_trace=False):
        window, wave = self.window, self.window.waveform
        self.assertEqual(window._applied_gain_method, method)
        self.assertEqual(wave.gain_parameters.balance_mode, balance)
        self.assertEqual(wave.gain_parameters.curve_mode, curve)
        self.assertAlmostEqual(wave.gain, fixed)
        self.assertEqual(wave.per_trace, per_trace)
        active_families = int(fixed != 1.) + int(balance != 'off') + int(curve != 'off') + int(per_trace)
        self.assertLessEqual(active_families, 1)

    def test_only_selected_parameter_family_is_shown_including_agc(self):
        window = self.window
        window.open_context('kazanc')
        controls = window.gain_controls
        self.assertEqual(controls.method_selector.currentData(), 'off')
        for key, visible in (('off', None), ('fixed', controls.fixed_group),
                             ('rms', controls.balance_group), ('mean_abs', controls.balance_group),
                             ('power', controls.curve_group), ('knots_db', controls.curve_group),
                             ('agc_rms', controls.agc_group), ('agc_mean_abs', controls.agc_group)):
            self.select(key)
            for group in (controls.fixed_group, controls.balance_group, controls.curve_group, controls.agc_group):
                self.assertEqual(group.isVisible(), group is visible, (key, group.title()))
            self.assert_effective('off')
        combo = controls.method_selector
        for key in ('agc_rms', 'agc_mean_abs'):
            index = combo.findData(key)
            self.assertGreaterEqual(index, 0)
            self.assertTrue(combo.model().flags(combo.model().index(index, 0)) & Qt.ItemFlag.ItemIsEnabled)
        self.assertTrue(controls.apply_button.isEnabled())

    def test_fixed_balance_curve_off_transitions_replace_the_recipe_only_on_apply(self):
        self.add_records()
        window, wave = self.window, self.window.waveform
        controls = window.gain_controls
        window.open_context('kazanc')
        original = wave.render_amplitudes(0).copy()
        reference = wave.scale
        self.select('fixed')
        window.gain.setValue(2.5)
        self.assert_effective('off')
        np.testing.assert_array_equal(wave.render_amplitudes(0), original)
        controls.apply_button.click()
        self.settle()
        self.assert_effective('fixed', fixed=2.5)
        np.testing.assert_allclose(wave.render_amplitudes(0), original*2.5)

        self.select('rms')
        controls.target_level.setValue(.8)
        self.assert_effective('fixed', fixed=2.5)
        controls.apply_button.click()
        self.settle()
        self.assert_effective('rms', balance='rms')
        base = np.asarray(wave.display_samples[0])-wave.centers[0]
        valid = base[np.isfinite(base)]
        independent_factor = .8*reference/np.sqrt(np.mean(valid*valid))
        np.testing.assert_allclose(wave.render_amplitudes(0), original*independent_factor, rtol=1e-10, atol=1e-10)

        self.select('power')
        controls.power_exponent.setValue(1.)
        self.assert_effective('rms', balance='rms')
        controls.apply_button.click()
        self.settle()
        self.assert_effective('power', curve='power')
        self.select('off')
        self.assert_effective('power', curve='power')
        controls.apply_button.click()
        self.settle()
        self.assert_effective('off')
        np.testing.assert_allclose(wave.render_amplitudes(0), original, rtol=1e-12, atol=1e-12)
        self.assertEqual(wave.scale, reference)

    def test_combined_or_mismatched_application_requests_cannot_bypass_single_method_selection(self):
        self.add_records()
        window, wave = self.window, self.window.waveform
        self.assertTrue(window.apply_gain_settings(GainParameters(), fixed_factor=2., method='fixed'))
        expected = wave.render_amplitudes(0).copy()
        report = deepcopy(wave.gain_status)
        requests = (
            (replace(GainParameters(), balance_mode='rms', curve_mode='power'), {}),
            (replace(GainParameters(), balance_mode='rms'), {'fixed_factor': 2.}),
            (replace(GainParameters(), curve_mode='power'), {'method': 'fixed'}),
            (GainParameters(), {'method': 'legacy_trace', 'fixed_factor': 2.}),
            (GainParameters(), {'method': 'agc_rms'}),
            (GainParameters(), {'method': 'fixed', 'fixed_factor': float('nan')}),
        )
        for params, options in requests:
            with self.subTest(options=options, params=params):
                self.assertFalse(window.apply_gain_settings(params, **options))
                self.assert_effective('fixed', fixed=2.)
                self.assertEqual(wave.gain_status, report)
                np.testing.assert_array_equal(wave.render_amplitudes(0), expected)

    def test_failed_candidate_computation_preserves_complete_previous_state(self):
        self.add_records()
        window, wave = self.window, self.window.waveform
        self.assertTrue(window.apply_gain_settings(GainParameters(), fixed_factor=2., method='fixed'))
        rendered = wave.render_amplitudes(0).copy()
        before = deepcopy(wave.gain_status)
        with patch.object(wave, '_prepare_gain', side_effect=ValueError('controlled candidate failure')):
            self.assertFalse(window.apply_gain_settings(replace(GainParameters(), balance_mode='rms')))
        self.assert_effective('fixed', fixed=2.)
        self.assertEqual(wave.gain_status, before)
        np.testing.assert_array_equal(wave.render_amplitudes(0), rendered)

    def test_inactive_invalid_draft_is_retained_without_entering_another_method(self):
        self.add_records()
        window, wave = self.window, self.window.waveform
        controls = window.gain_controls
        self.select('knots_db')
        controls.knots_table.setItem(1, 0, QTableWidgetItem('invalid draft time'))
        self.select('rms')
        controls.target_level.setValue(.7)
        controls.apply_button.click()
        self.settle()
        self.assert_effective('rms', balance='rms')
        self.assertEqual(wave.gain_parameters.knots_db, GainParameters().knots_db)
        self.select('knots_db')
        self.assertEqual(controls.knots_table.item(1, 0).text(), 'invalid draft time')
        before = wave.render_amplitudes(0).copy()
        controls.apply_button.click()
        self.settle()
        self.assert_effective('rms', balance='rms')
        np.testing.assert_array_equal(wave.render_amplitudes(0), before)

    def test_presets_reference_controls_and_comparison_cannot_silently_replace_gain_method(self):
        self.add_records()
        window, wave = self.window, self.window.waveform
        self.assertFalse(window.normalization.isEnabled())
        self.assertTrue(window.apply_gain_settings(replace(GainParameters(), balance_mode='mean_abs')))
        window.set_display_preset('inspection')
        self.settle()
        self.assert_effective('mean_abs', balance='mean_abs')
        window.normalization.setCurrentIndex(window.normalization.findData('trace'))
        self.settle()
        self.assert_effective('mean_abs', balance='mean_abs')
        self.assertEqual(window.normalization.currentData(), 'global')
        self.assertTrue(window.apply_gain_settings(GainParameters(), method='legacy_trace'))
        self.assert_effective('legacy_trace', per_trace=True)
        window.open_field_comparison()
        self.settle()
        self.assertFalse(window.compare_button.isChecked())
        self.assert_effective('legacy_trace', per_trace=True)
        self.assertTrue(window.apply_gain_settings(GainParameters(), method='off'))
        window.open_field_comparison()
        self.settle()
        self.assertTrue(window.compare_button.isChecked())
        self.assertFalse(window.apply_gain_settings(GainParameters(), method='legacy_trace'))
        self.assert_effective('off')

    def test_reset_clears_hidden_invalid_gate_and_curve_drafts_before_reusing_rms(self):
        self.add_records()
        window, wave = self.window, self.window.waveform
        controls = window.gain_controls
        self.assertTrue(window.apply_gain_settings(GainParameters(), fixed_factor=2., method='fixed'))
        self.select('knots_db')
        controls.knots_table.setItem(1, 0, QTableWidgetItem('invalid hidden time'))
        self.select('rms')
        controls.gate_mode.setCurrentIndex(controls.gate_mode.findData('gate'))
        controls.gate_start_ms.setValue(1000.)
        controls.gate_stop_ms.setValue(500.)
        controls.target_level.setValue(1.7)
        controls.apply_button.click()
        self.settle()
        self.assert_effective('fixed', fixed=2.)
        self.select('off')
        self.assertEqual((controls.gate_start_ms.value(), controls.gate_stop_ms.value()), (1000., 500.))
        self.assertEqual(controls.target_level.value(), 1.7)
        self.assertEqual(controls.knots_table.item(1, 0).text(), 'invalid hidden time')

        controls.reset_button.click()
        self.settle()
        self.assert_effective('off')
        self.assertEqual(controls.method_selector.currentData(), 'off')
        self.assertEqual(window.gain.value(), 1.)
        self.assertEqual(controls.gain_db.value(), 0.)
        self.assertEqual(controls.gate_mode.currentData(), 'loaded')
        self.assertEqual((controls.gate_start_ms.value(), controls.gate_stop_ms.value()), (0., 1000.))
        self.assertEqual(controls.target_level.value(), 1.)
        points = tuple(tuple(float(controls.knots_table.item(row, column).text())
                             for column in range(2))
                       for row in range(controls.knots_table.rowCount()))
        self.assertEqual(points, GainParameters().knots_db)
        self.select('rms')
        controls.gate_mode.setCurrentIndex(controls.gate_mode.findData('gate'))
        controls.apply_button.click()
        self.settle()
        self.assert_effective('rms', balance='rms')
        self.assertEqual(wave.gain_parameters.gate_seconds, (0., 1.))
        self.assertEqual(wave.gain_parameters.target_level, 1.)
