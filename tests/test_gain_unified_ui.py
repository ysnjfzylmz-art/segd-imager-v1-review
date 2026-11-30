"""One gain navigation owner with persistent, read-only contextual guidance."""
from dataclasses import replace
from unittest.mock import patch

from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest

from segd_imager.render.gain import GainParameters
from tests.test_comparison_ui import MainViewFixtureCase
from tests.test_filter_help_ui import help_text


class UnifiedGainUITests(MainViewFixtureCase):
    def settle(self):
        for _ in range(4):
            self.app.processEvents()
            QTest.qWait(2)

    def test_one_gain_section_owns_agc_without_enabling_it_on_selection(self):
        window = self.window
        labels = [menu.title().replace('&','') for menu in window.application_menus.values()]
        self.assertEqual(labels.count('Gain'), 1)
        self.assertNotIn('AGC', labels)
        self.assertNotIn('agc', window.context_pages)
        with self.assertRaises(ValueError):
            window.open_context('agc')
        window.open_context('kazanc')
        controls = window.gain_controls
        for group in (controls.fixed_group, controls.balance_group, controls.curve_group,
                      controls.agc_group, controls.reference_group, controls.advanced_group):
            self.assertTrue(window.gain_toolbar.isAncestorOf(group))
        for method in ('agc_rms', 'agc_mean_abs'):
            controls.method_selector.setCurrentIndex(controls.method_selector.findData(method))
            self.settle()
            self.assertTrue(controls.agc_group.isVisible())
            for widget in (window.agc_window, window.agc_max_gain, controls.apply_button):
                self.assertTrue(window.gain_toolbar.isAncestorOf(widget))
                self.assertTrue(widget.isEnabled())
        self.assertFalse(window.comparison.report()['agc'])

    def test_information_button_stays_in_header_when_scroll_and_method_change(self):
        self.add_records(channels=48)
        window, wave = self.window, self.window.waveform
        window.resize(1000, 700)
        window.single_trace_pitch.setCurrentIndex(window.single_trace_pitch.findData(None))
        window.open_context('kazanc')
        window.context_sidebar.resize(330, 420)
        controls = window.gain_controls
        controls.method_selector.setCurrentIndex(controls.method_selector.findData('knots_db'))
        controls.advanced_group.setChecked(True)
        self.settle()
        button = window.gain_info_button
        self.assertEqual(button.text(), 'i Bilgi')
        self.assertTrue(button.isVisible())
        self.assertFalse(window.gain_toolbar.isAncestorOf(button), 'Info must remain outside the scrolling form')
        point = button.mapTo(window.context_sidebar, QPoint(0, 0))
        plot_size = wave.size()
        scroll = window.gain_toolbar.verticalScrollBar()
        self.assertGreater(scroll.maximum(), 0)
        for method, position in (('knots_db', scroll.maximum()), ('rms', 0), ('knots_db', scroll.maximum())):
            controls.method_selector.setCurrentIndex(controls.method_selector.findData(method))
            scroll.setValue(position)
            self.settle()
            self.assertEqual(button.mapTo(window.context_sidebar, QPoint(0, 0)), point)
            self.assertTrue(window.context_sidebar.rect().contains(button.mapTo(window.context_sidebar, button.rect().center())))
            self.assertTrue(button.isVisible())
            self.assertEqual(wave.size(), plot_size)
            for action in (controls.apply_button, controls.reset_button):
                self.assertTrue(action.isVisible())
                self.assertTrue(controls.page.rect().contains(action.mapTo(controls.page, action.rect().center())))
        window.open_context('filtre')
        self.settle()
        self.assertFalse(button.isVisible())
        window.open_context('liste')
        self.settle()
        self.assertFalse(button.isVisible())
        window.open_context('kazanc')
        self.settle()
        self.assertTrue(button.isVisible())
        self.assertEqual(button.mapTo(window.context_sidebar, QPoint(0, 0)), point)

    def test_contextual_guidance_and_topic_selection_do_not_apply_or_replace_gain_draft(self):
        self.add_records(channels=12)
        window, wave = self.window, self.window.waveform
        applied = replace(GainParameters(), balance_mode='mean_abs')
        self.assertTrue(window.apply_gain_settings(applied))
        window.open_context('kazanc')
        controls = window.gain_controls
        controls.method_selector.setCurrentIndex(controls.method_selector.findData('rms'))
        controls.target_level.setValue(1.7)
        self.settle()
        # Editing a form is still only a draft; opening guidance must not apply it.
        before = (controls.method_selector.currentData(), controls.target_level.value(),
                  controls.draft_hint.text(), wave.gain_parameters, window.gain.value())
        window.activateWindow()
        controls.method_selector.setFocus()
        self.settle()
        window.gain_info_button.click()
        self.settle()
        dialog = window.gain_help.dialog
        self.assertEqual(dialog.topic_selector.currentData(), 'rms')
        self.assertIn('Trace Balancing', help_text(dialog))
        with patch('numpy.fft.rfft', side_effect=AssertionError('Gain information ran FFT')), \
             patch('segd_imager.ui.waveform.bandpass_display', side_effect=AssertionError('Gain information reran band DSP')):
            for topic, expected in (('fixed', 'Fixed / Static Gain'), ('power', 'Power Law'),
                                    ('agc_rms', 'RMS AGC'), ('agc_mean_abs', 'Mean Absolute AGC'),
                                    ('reference', 'Reference'), ('validity', 'Valid')):
                index = dialog.topic_selector.findData(topic)
                self.assertGreaterEqual(index, 0)
                dialog.topic_selector.setCurrentIndex(index)
                self.settle()
                self.assertIn(expected, help_text(dialog))
            dialog.close_button.click()
            self.settle()
        self.assertEqual((controls.method_selector.currentData(), controls.target_level.value(),
                          controls.draft_hint.text(), wave.gain_parameters, window.gain.value()), before)
        self.assertEqual(wave.gain_parameters, applied)

    def test_every_gain_method_opens_its_own_information_card(self):
        window = self.window
        window.open_context('kazanc')
        methods = window.gain_controls.method_selector
        expected_terms = {
            'off': '1×', 'fixed': 'Gain Factor', 'rms': '√(Σx² / N)', 'mean_abs': 'Σ|x| / N',
            'absolute_peak': 'max(|x|)', 'absolute_quantile': 'Quantile', 'power': 'Reference Time',
            'exponential_db': 'Rate', 'knots_db': 'Time (s)', 'legacy_trace': '98. yüzdeliği',
            'agc_rms': '√(Σx² / N)', 'agc_mean_abs': 'Σ|x| / N',
        }
        self.assertEqual({methods.itemData(i) for i in range(methods.count())}, set(expected_terms))
        for key, term in expected_terms.items():
            with self.subTest(method=key):
                methods.setCurrentIndex(methods.findData(key))
                window.gain_info_button.click()
                dialog = window.gain_help.dialog
                self.assertEqual(dialog.topic_selector.currentData(), key)
                self.assertEqual(dialog.title.text(), methods.currentText())
                self.assertIn(term, help_text(dialog))
                if key != 'fixed':
                    self.assertNotIn('Gain Factor', help_text(dialog))
                self.assertEqual(window._applied_gain_method, 'off')

