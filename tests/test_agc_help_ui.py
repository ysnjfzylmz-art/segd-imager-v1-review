"""AGC guidance is accessible information, never an active gain operation."""
from copy import deepcopy
from dataclasses import replace
import hashlib
from unittest.mock import patch

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QLabel

from segd_imager.render.gain import GainParameters
from segd_imager.render.region_spectrum import RegionSelection
from tests.test_comparison_ui import MainViewFixtureCase
from tests.test_filter_help_ui import help_text


class AGCHelpUITests(MainViewFixtureCase):
    def settle(self):
        for _ in range(4):
            self.app.processEvents()
            QTest.qWait(2)

    def open_topic(self, key):
        self.window.open_context('kazanc')
        self.window.gain_info_button.click()
        dialog = self.window.gain_help.dialog
        index = dialog.topic_selector.findData('agc_'+key)
        self.assertGreaterEqual(index, 0)
        dialog.topic_selector.setCurrentIndex(index)
        self.settle()
        return dialog

    def assert_engine_inactive(self):
        self.assertEqual(self.window.waveform.gain_parameters.agc_mode, 'off')
        self.assertFalse(self.window.comparison.report()['agc'])

    def test_info_is_available_without_data_and_does_not_enable_agc(self):
        window, controls = self.window, self.window.gain_help
        self.assert_engine_inactive()
        window.open_context('kazanc')
        self.settle()
        button = window.gain_info_button
        self.assertEqual(button.text(), 'i Bilgi')
        self.assertTrue(button.isEnabled())
        self.assertTrue(button.focusPolicy() & Qt.FocusPolicy.TabFocus)
        self.assertTrue(button.accessibleName().strip())
        button.setFocus()
        QTest.keyClick(button, Qt.Key.Key_Space)
        self.settle()
        dialog = controls.dialog
        self.assertTrue(dialog.isVisible())
        self.assertFalse(dialog.isModal())
        self.assertIsNone(window.waveform.preview)
        index = dialog.topic_selector.findData('agc_overview')
        self.assertGreaterEqual(index, 0)
        dialog.topic_selector.setCurrentIndex(index)
        self.settle()
        self.assertIn('AGC', help_text(dialog))
        self.assertIn('geçerli', help_text(dialog).casefold())
        self.assert_engine_inactive()
        QTest.keyClick(dialog.close_button, Qt.Key.Key_Escape)
        self.settle()
        self.assertFalse(dialog.isVisible())
        window.focus_button.setChecked(True)
        self.settle()
        self.open_topic('rms')
        QTest.keyClick(dialog, Qt.Key.Key_Escape)
        self.settle()
        self.assertFalse(dialog.isVisible())
        self.assertTrue(window.isFullScreen(), 'Help Escape must not close viewer fullscreen')
        window.focus_button.setChecked(False)

    def test_topics_keep_original_names_explain_distinct_methods_and_reuse_one_dialog(self):
        self.add_records()
        dialog = self.open_topic('overview')
        texts = {}
        for key, expected in (('rms', 'RMS AGC'), ('mean_abs', 'Mean Absolute AGC'),
                              ('window', 'Window Length'), ('max_gain', 'Maximum Gain')):
            with self.subTest(topic=key):
                self.assertIs(self.open_topic(key), dialog)
                texts[key] = help_text(dialog)
                self.assertIn(expected, texts[key])
                self.assertTrue(self.window.gain_info_button.isEnabled())
        self.assertNotEqual(texts['rms'], texts['mean_abs'])
        self.assertTrue(any(word in texts['rms'].casefold() for word in ('kare', 'sqrt', '√')))
        self.assertIn('mutlak', texts['mean_abs'].casefold())
        labels = {label.text() for label in self.window.gain_controls.agc_group.findChildren(QLabel)}
        self.assertTrue({'Window Length (ms)', 'Maximum Gain (×)'} <= labels)
        method = self.window.gain_controls.method_selector
        methods = [method.itemText(i) for i in range(method.count())]
        self.assertTrue(any('RMS AGC' in value for value in methods))
        self.assertTrue(any('Mean Absolute AGC' in value for value in methods))
        self.assert_engine_inactive()

    def test_opening_help_runs_no_dsp_and_preserves_samples_gain_roi_psd_and_view(self):
        paths = self.add_records(channels=12)
        window, wave = self.window, self.window.waveform
        self.assertTrue(window.apply_gain_settings(replace(GainParameters(), balance_mode='rms')))
        window.open_context('inceleme')
        window.region_mode_button.setChecked(True)
        wave.set_region(RegionSelection(.5, 1., 2, 8))
        self.settle()
        window.region_mode_button.setChecked(False)
        window.details_button.setChecked(False)
        window.open_context('kazanc')
        self.settle()
        raw = tuple(wave.preview.samples)
        copies = tuple(a.copy() for a in raw)
        band = tuple(wave.display_samples)
        region, curves = window.spectrum.region_result, window.spectrum.plot.curves
        before = dict(view=(wave.window, wave.trace_window), roi=wave.region,
                      gain=deepcopy(wave.gain_status), parameters=wave.gain_parameters,
                      scale=wave.scale, filters=window.filter_controls.applied,
                      timing=[(t.t0, t.dt, t.nsamples) for t in wave.preview.traces],
                      agc=(window.gain_controls.method_selector.currentIndex(), window.agc_window.value(), window.agc_max_gain.value()))
        with patch('numpy.fft.rfft', side_effect=AssertionError('AGC information ran FFT')), \
             patch('numpy.fft.irfft', side_effect=AssertionError('AGC information ran inverse FFT')), \
             patch('segd_imager.ui.waveform.bandpass_display', side_effect=AssertionError('AGC help reran band')):
            for key in ('overview', 'rms', 'mean_abs', 'window', 'max_gain'):
                self.open_topic(key)
            window.gain_help.dialog.close()
            self.settle()
        self.assertEqual((wave.window, wave.trace_window), before['view'])
        self.assertEqual(wave.region, before['roi'])
        self.assertEqual(wave.gain_status, before['gain'])
        self.assertEqual(wave.gain_parameters, before['parameters'])
        self.assertEqual(wave.scale, before['scale'])
        self.assertEqual([(t.t0, t.dt, t.nsamples) for t in wave.preview.traces], before['timing'])
        self.assertEqual(window.filter_controls.applied, before['filters'])
        self.assertEqual((window.gain_controls.method_selector.currentIndex(), window.agc_window.value(), window.agc_max_gain.value()), before['agc'])
        self.assertIs(window.spectrum.region_result, region)
        self.assertIs(window.spectrum.plot.curves, curves)
        self.assertEqual(tuple(id(a) for a in wave.display_samples), tuple(id(a) for a in band))
        for actual, identity, expected in zip(wave.preview.samples, raw, copies):
            self.assertIs(actual, identity)
            self.assertFalse(actual.flags.writeable)
            np.testing.assert_array_equal(actual, expected)
        self.assertEqual(hashlib.sha256(paths[0].read_bytes()).hexdigest(), self.source_digests[paths[0]])
        self.assert_engine_inactive()

    def test_agc_help_distinguishes_default_draft_from_off(self):
        window = self.window
        before = window.gain_controls.method_selector.currentIndex(), window.agc_window.value(), window.agc_max_gain.value()
        for key, own_value, unrelated_value in (('window', '500 ms', '20×'), ('max_gain', '20×', '500 ms')):
            dialog = self.open_topic(key)
            context = dialog.context.text().casefold()
            self.assertIn(own_value, context)
            self.assertNotIn(unrelated_value, context)
            self.assertIn('uygulanmış agc · off', context)
            self.assertIn('AGC', help_text(dialog))
            self.assert_engine_inactive()
        self.assertEqual((window.gain_controls.method_selector.currentIndex(), window.agc_window.value(), window.agc_max_gain.value()), before)

    def test_help_uses_floating_gain_window_without_resizing_shot_or_opening_details(self):
        self.add_records(channels=48)
        window, wave = self.window, self.window.waveform
        window.resize(1000, 700)
        window.single_trace_pitch.setCurrentIndex(window.single_trace_pitch.findData(None))
        window.close_context()
        self.settle()
        full_size = wave.width(), wave.height()
        view = wave.window, wave.trace_window
        window.open_context('kazanc')
        self.settle()
        panel_size = wave.width(), wave.height()
        self.assertEqual(panel_size, full_size)
        for key in ('overview', 'rms', 'mean_abs', 'window', 'max_gain'):
            self.open_topic(key)
            self.assertEqual((wave.width(), wave.height()), panel_size)
            self.assertEqual((wave.window, wave.trace_window), view)
            self.assertFalse(window.details_button.isChecked())
        window.gain_help.dialog.close()
        window.close_context()
        self.settle()
        self.assertEqual((wave.width(), wave.height()), full_size)
        self.assertEqual((wave.window, wave.trace_window), view)
        self.assert_engine_inactive()
