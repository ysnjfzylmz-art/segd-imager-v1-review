"""The Filter page lists both stages and embeds read-only contextual help."""
from unittest.mock import patch

from PySide6.QtCore import QPoint
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QLabel, QPlainTextEdit, QPushButton, QTextEdit

from segd_imager.render.field_filter import FILTER_NAMES, FieldFilter, FilterRecipe
from segd_imager.render.region_spectrum import RegionSelection
from tests.test_comparison_ui import MainViewFixtureCase


def help_text(dialog):
    """Read human-visible content; also used by the independent Gain tests."""
    pieces = [dialog.windowTitle()]
    pieces.extend(label.text() for label in dialog.findChildren(QLabel))
    pieces.extend(edit.toPlainText() for edit in dialog.findChildren(QTextEdit))
    pieces.extend(edit.toPlainText() for edit in dialog.findChildren(QPlainTextEdit))
    return ' '.join(pieces).replace(',', '.')


class FilterHelpUITests(MainViewFixtureCase):
    def settle(self):
        self.app.processEvents()
        QTest.qWait(3)
        self.app.processEvents()

    def test_filter_tab_exposes_the_same_methods_in_both_slots_and_inline_help(self):
        self.add_records()
        window = self.window
        window.context_menu_actions['filtre'].trigger()
        self.settle()
        controls = window.filter_controls
        menu = window.application_menus['filtre']
        self.assertEqual([action for action in menu.actions() if not action.isSeparator()],
                         [window.context_menu_actions['filtre'], window.command_actions.band_off_dc_on])
        self.assertFalse(any('F–K' in button.text() for button in window.filter_toolbar.findChildren(QPushButton)))
        for editor in (controls.first, controls.second):
            self.assertTrue(editor.mode.isVisible())
            self.assertEqual([editor.mode.itemText(i) for i in range(editor.mode.count())],
                             ['Off', *FILTER_NAMES.values()])
        self.assertEqual(controls.first.mode.currentData(), 'cosine')
        self.assertEqual(controls.second.mode.currentData(), 'dc')
        self.assertTrue(all(field.isVisible() for field in controls.first.cosine_corners))
        self.assertFalse(controls.second.q.isVisible())
        controls.response_toggle.setChecked(True)
        self.settle()
        position = controls.apply_button.mapTo(window.context_sidebar, QPoint())
        scrollbar = controls.scroller.verticalScrollBar()
        self.assertGreater(scrollbar.maximum(), 0)
        scrollbar.setValue(scrollbar.maximum())
        self.settle()
        self.assertEqual(controls.apply_button.mapTo(window.context_sidebar, QPoint()), position)
        self.assertEqual(controls.tabs.tabText(1), 'i Bilgi')
        controls.tabs.setCurrentWidget(controls.info)
        self.assertTrue(window.context_sidebar.isAncestorOf(controls.info))
        self.assertTrue(controls.info.isVisible())
        self.assertIn('500 Hz', controls.info.context.text())
        terms = dict(off='atla', dc='ortalamasını', cosine='f1 ve f4', lowpass='Cutoff (Hz)',
                     highpass='Order (N)', bandpass='Low Cutoff', narrowband='Bandwidth (Hz)', notch='Center/Q')
        for key, term in terms.items():
            with self.subTest(topic=key):
                controls.info.topic.setCurrentIndex(controls.info.topic.findData(key))
                self.assertIn(term, controls.info.body.toPlainText())

    def test_second_stage_help_tracks_the_changed_method_without_unrelated_notes(self):
        self.add_records()
        self.window.open_context('filtre')
        controls = self.window.filter_controls
        controls.set_draft(FilterRecipe(FieldFilter('cosine', (10., 15., 180., 240.)), None))
        second = controls.second.mode
        second.setCurrentIndex(second.findData('dc'))
        controls.tabs.setCurrentWidget(controls.info)
        self.assertEqual(controls.info.topic.currentData(), 'dc')
        dc = controls.info.body.toPlainText()
        self.assertIn('aritmetik ortalamasını', dc)
        self.assertNotIn('Cosine Bandpass', dc)
        self.assertFalse(controls.info.context.isVisible())

        controls.tabs.setCurrentWidget(controls.settings_page)
        second.setCurrentIndex(second.findData('notch'))
        controls.tabs.setCurrentWidget(controls.info)
        self.assertEqual(controls.info.topic.currentData(), 'notch')
        notch = controls.info.body.toPlainText()
        self.assertIn('Center/Q, tek geçişin −3 dB', notch)
        self.assertIn('−6 dB', notch)
        self.assertIn('500 Hz', controls.info.context.text())
        controls.info.topic.setCurrentIndex(controls.info.topic.findData('cosine'))
        self.assertNotIn('İleri–geri', controls.info.body.toPlainText())
        controls.tabs.setCurrentWidget(controls.settings_page)
        second.activated.emit(second.currentIndex())
        controls.tabs.setCurrentWidget(controls.info)
        self.assertEqual(controls.info.topic.currentData(), 'notch')

    def test_drafts_and_help_preserve_render_buffers_roi_and_spectrum(self):
        self.add_records()
        window, wave = self.window, self.window.waveform
        wave.set_region(RegionSelection(.5, 1., 2, 8))
        self.settle()
        state = wave.preview, wave.region, wave.window, wave.trace_window
        curves = window.spectrum.plot.curves
        frame = wave._render_frame
        samples = wave.display_samples
        controls = window.filter_controls
        previous = controls.applied
        with patch('segd_imager.ui.waveform.filter_preview', side_effect=AssertionError('Draft ran SOS')), \
             patch('segd_imager.ui.waveform.bandpass_display', side_effect=AssertionError('Draft ran cosine')), \
             patch('numpy.fft.rfft', side_effect=AssertionError('Help ran FFT')):
            window.open_context('filtre')
            controls.set_draft(FilterRecipe(FieldFilter('bandpass', (10., 170.), order=4),
                                           FieldFilter('notch', (50.,), q=30.)))
            controls.tabs.setCurrentWidget(controls.info)
            self.settle()
            controls.info.topic.setCurrentIndex(controls.info.topic.findData('notch'))
            self.assertIn('2. filtre taslağı', controls.info.body.toPlainText())
        self.assertEqual(controls.applied, previous)
        self.assertEqual((wave.preview, wave.region, wave.window, wave.trace_window), state)
        self.assertIs(wave.display_samples, samples)
        self.assertIs(window.spectrum.plot.curves, curves)
        if frame is not None:
            self.assertIs(wave._render_frame, frame)

    def test_incompatible_draft_has_visible_reason_and_preserves_active_recipe(self):
        window = self.window
        window.open_context('filtre')
        controls = window.filter_controls
        previous = controls.applied
        low = FieldFilter('lowpass', (40.,), order=4)
        controls.set_draft(FilterRecipe(low, low))
        self.assertFalse(controls.apply_button.isEnabled())
        self.assertIn('birlikte seçilemez', controls.feedback.text())
        self.assertEqual(controls.applied, previous)
