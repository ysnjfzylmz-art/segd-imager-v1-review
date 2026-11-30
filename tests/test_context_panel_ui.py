"""Floating tools and full-screen shot geometry acceptance."""
import hashlib
from unittest.mock import patch

import numpy as np
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QDialog, QLabel, QStackedWidget

from tests.test_comparison_ui import MainViewFixtureCase


class ContextPanelUITests(MainViewFixtureCase):
    def settle(self):
        # Process platform window events before measuring shot geometry.
        for _ in range(3):
            self.app.processEvents()
            QTest.qWait(1)

    def test_categories_open_distinct_sections_in_one_modeless_tool_window(self):
        window = self.window
        self.assertIsInstance(window.context_stack, QStackedWidget)
        tool = window.context_sidebar
        self.assertIsInstance(tool, QDialog)
        self.assertTrue(tool.isWindow())
        self.assertFalse(tool.isModal())
        self.assertIs(tool.parentWidget(), window)
        self.assertFalse(window.centralWidget().isAncestorOf(tool))
        self.assertFalse(window.context_sidebar.isVisible())
        bar = window.menuBar()
        self.assertTrue(bar.isVisible())
        self.assertLessEqual(bar.height() + window.navigation_toolbar.height(), 108)
        self.assertEqual(tuple(window.application_menus),
                         ('dosya','gorunum','filtre','kazanc','inceleme','sensorqc','raporlar','yardim'))
        wave = window.waveform
        canvas = wave.size(), wave.mapToGlobal(QPoint()), wave.window, wave.trace_window
        for key, menu_key in (('veri','dosya'), ('gorunum','gorunum'), ('filtre','filtre'),
                              ('kazanc','kazanc'), ('inceleme','inceleme')):
            page = window.context_pages[key]
            menu = window.application_menus[menu_key]
            window.activateWindow()
            QTest.mouseClick(bar, Qt.MouseButton.LeftButton, pos=bar.actionGeometry(menu.menuAction()).center())
            self.settle()
            self.assertTrue(menu.isVisible(), menu_key)
            self.assertFalse(window.context_sidebar.isVisible(), menu_key)
            self.assertEqual((wave.size(), wave.mapToGlobal(QPoint()), wave.window, wave.trace_window), canvas)
            action = window.context_menu_actions[key]
            QTest.mouseClick(menu, Qt.MouseButton.LeftButton, pos=menu.actionGeometry(action).center())
            self.settle()
            self.assertTrue(window.context_sidebar.isVisible(), key)
            self.assertIs(window.context_stack.currentWidget(), page, key)
            self.assertTrue(page.isVisible(), key)
            self.assertFalse(window.navigator.isVisible(), key)
            self.assertEqual((wave.size(), wave.mapToGlobal(QPoint()), wave.window, wave.trace_window), canvas)
            window.context_close.click()
            self.settle()
        self.assertFalse(window.context_sidebar.isVisible())
        self.assertFalse(window.settings_button.isChecked())
        self.assertTrue(bar.isVisible())

    def test_escape_closes_open_menu_before_clearing_analysis_area(self):
        from segd_imager.render.region_spectrum import RegionSelection

        self.add_records()
        window = self.window
        window.focus_button.setChecked(True)
        region = RegionSelection(.3, .8, 1, 9)
        window.area_selection.publish(region, 'spectrum')
        window.details_button.setChecked(False)
        window.activateWindow()
        self.settle()
        bar, menu = window.menuBar(), window.application_menus['filtre']
        QTest.mouseClick(bar, Qt.MouseButton.LeftButton, pos=bar.actionGeometry(menu.menuAction()).center())
        self.settle()
        self.assertTrue(menu.isVisible())
        QTest.keyClick(menu, Qt.Key.Key_Escape)
        self.settle()
        self.assertFalse(menu.isVisible())
        self.assertEqual(window.waveform.region, region)
        self.assertTrue(window.isFullScreen())

    def test_moving_resizing_and_closing_tool_keeps_shot_geometry_and_parameters(self):
        self.add_records(channels=48)
        window, wave = self.window, self.window.waveform
        window.single_trace_pitch.setCurrentIndex(window.single_trace_pitch.findData(None))
        wave.set_view((.4, 1.05), (1.25, 35.25))
        self.settle()
        plot = wave.size(), wave.plot_rect(), wave.mapToGlobal(QPoint())
        preview = wave.preview
        view = wave.window, wave.trace_window
        window.open_context('filtre')
        self.settle()
        tool = window.context_sidebar
        origin, original_size = tool.pos(), tool.size()
        tool.move(origin + QPoint(-22, 16))
        tool.resize(tool.width() + 24, tool.height() + 20)
        self.settle()
        placement = tool.pos(), tool.size()
        self.assertNotEqual(placement[0], origin)
        self.assertNotEqual(placement[1], original_size)
        self.assertEqual((wave.size(), wave.plot_rect(), wave.mapToGlobal(QPoint())), plot)
        filters = window.filter_controls
        for control in (filters.first.mode, filters.second.mode, *filters.first.cosine_corners):
            self.assertTrue(window.context_pages['filtre'].isAncestorOf(control))
            self.assertTrue(control.isVisible())
        filters.first.cosine_corners[-1].setValue(220.)
        self.settle()
        tool.close()
        self.settle()
        self.assertFalse(window.settings_button.isChecked())
        self.assertFalse(tool.isVisible())
        self.assertEqual((wave.size(), wave.plot_rect(), wave.mapToGlobal(QPoint())), plot)
        window.open_context('filtre')
        self.settle()
        self.assertEqual((tool.pos(), tool.size()), placement)
        self.assertEqual(filters.first.cosine_corners[-1].value(), 220.)
        self.assertIs(wave.preview, preview)
        self.assertEqual((wave.window, wave.trace_window), view)

    def test_f6_list_reuses_floating_tool_and_preserves_view(self):
        self.add_records(channels=48, count=2)
        window, wave = self.window, self.window.waveform
        wave.set_view((.4, 1.05), (1., 35.))
        preview, view = wave.preview, (wave.window, wave.trace_window)
        window.open_context('filtre')
        self.settle()
        tool = window.context_sidebar
        plot_size = wave.size()
        QTest.keyClick(tool, Qt.Key.Key_F6)
        self.settle()
        self.assertTrue(window.navigator.isVisible())
        self.assertTrue(window.list_button.isChecked())
        self.assertIs(window.context_stack.currentWidget(), window.context_pages['liste'])
        self.assertFalse(window.context_pages['filtre'].isVisible())
        self.assertIs(window.navigator.window(), tool)
        self.assertEqual(wave.size(), plot_size)
        window.search.setText('shot')
        window.search.setFocus()
        self.settle()
        self.assertTrue(window.search.hasFocus())
        QTest.keyClick(window.search, Qt.Key.Key_Return)
        self.settle()
        self.assertTrue(tool.isVisible())
        self.assertTrue(window.list_button.isChecked())
        self.assertEqual(wave.size(), plot_size)
        window.open_context('kazanc')
        self.settle()
        self.assertFalse(window.navigator.isVisible())
        self.assertFalse(window.list_button.isChecked())
        self.assertTrue(window.context_pages['kazanc'].isVisible())
        window.activateWindow()
        window.setFocus()
        self.settle()
        QTest.keyClick(window, Qt.Key.Key_F6)
        QTest.keyClick(window, Qt.Key.Key_F6)
        self.settle()
        self.assertFalse(window.context_sidebar.isVisible())
        self.assertFalse(window.navigator.isVisible())
        self.assertIs(wave.preview, preview)
        self.assertEqual((wave.window, wave.trace_window), view)

    def test_agc_draft_does_not_claim_processing(self):
        self.add_records(channels=48)
        window, wave = self.window, self.window.waveform
        preview = wave.preview
        raw = list(preview.samples)
        displayed = list(wave.display_samples)
        window.open_context('kazanc')
        controls = window.gain_controls
        controls.method_selector.setCurrentIndex(controls.method_selector.findData('agc_rms'))
        window.agc_window.setValue(250)
        self.settle()
        for control in (window.agc_window, window.agc_max_gain, controls.apply_button):
            self.assertTrue(window.gain_toolbar.isAncestorOf(control))
            self.assertTrue(control.isEnabled())
        self.assertIs(wave.preview, preview)
        for actual, expected in zip(preview.samples, raw):
            self.assertIs(actual, expected)
            self.assertFalse(actual.flags.writeable)
        for actual, expected in zip(wave.display_samples, displayed):
            self.assertIs(actual, expected)
        report = window.comparison.report()
        self.assertFalse(report['agc'])
        self.assertTrue(all(not panel['processing_input'] for panel in report['panels'].values()))

    def test_section_geometry_preserves_aspect_locked_view_without_recompute(self):
        self.add_records(channels=48)
        window, wave = self.window, self.window.waveform
        window.single_trace_pitch.setCurrentIndex(window.single_trace_pitch.findData(None))
        window.aspect_lock.setChecked(True)
        wave.set_view((.4, 1.05), (1.25, 35.25))
        wave.set_selected_trace(7)
        self.settle()
        view, scale = (wave.window, wave.trace_window), wave.scale
        plot = wave.size(), wave.plot_rect()
        preview = wave.preview
        raw, displayed = list(preview.samples), list(wave.display_samples)
        with patch('numpy.fft.rfft', side_effect=AssertionError('Section navigation repeated FFT')), \
             patch('segd_imager.ui.waveform.bandpass_display',
                   side_effect=AssertionError('Section navigation repeated band DSP')):
            for key in ('veri', 'gorunum', 'filtre', 'kazanc', 'inceleme', 'liste'):
                window.open_context(key)
                self.settle()
                self.assertEqual((wave.size(), wave.plot_rect()), plot)
                self.assertEqual((wave.window, wave.trace_window), view)
            window.close_context()
            self.settle()
        self.assertIs(wave.preview, preview)
        self.assertEqual((wave.window, wave.trace_window), view)
        self.assertEqual(wave.selected_trace, 7)
        self.assertEqual(wave.scale, scale)
        self.assertTrue(wave.aspect_locked)
        for actual, expected in zip(preview.samples, raw):
            self.assertIs(actual, expected)
            self.assertFalse(actual.flags.writeable)
        for actual, expected in zip(wave.display_samples, displayed):
            self.assertIs(actual, expected)

    def test_escape_closes_focused_tool_and_leaves_fullscreen_view_intact(self):
        self.add_records(channels=48)
        window, wave = self.window, self.window.waveform
        wave.set_view((.4, 1.05), (1.25, 35.25))
        view = wave.window, wave.trace_window
        size = window.size()
        window.focus_button.setChecked(True)
        self.settle()
        self.assertTrue(window.isFullScreen())
        plot_size = wave.size()

        window.open_context('filtre')
        self.settle()
        QTest.keyClick(window.context_sidebar, Qt.Key.Key_Escape)
        self.settle()
        self.assertFalse(window.context_sidebar.isVisible())
        self.assertFalse(window.settings_button.isChecked())
        self.assertTrue(window.isFullScreen())
        self.assertEqual(wave.size(), plot_size)

        window.open_context('inceleme')
        self.settle()
        window.activateWindow()
        window.setFocus()
        self.settle()
        QTest.keyClick(window, Qt.Key.Key_Escape)
        self.settle()
        self.assertFalse(window.isFullScreen())
        self.assertEqual(window.size(), size)
        self.assertTrue(window.context_sidebar.isVisible())
        self.assertIs(window.context_stack.currentWidget(), window.context_pages['inceleme'])
        self.assertEqual((wave.window, wave.trace_window), view)

    def test_floating_details_and_tools_leave_aspect_locked_shot_geometry_fixed(self):
        paths = self.add_records(channels=48)
        window, wave = self.window, self.window.waveform
        window.single_trace_pitch.setCurrentIndex(window.single_trace_pitch.findData(None))
        window.aspect_lock.setChecked(True)
        wave.set_view((.4, 1.05), (1.25, 35.25))
        wave.set_selected_trace(7)
        self.settle()
        preview, uid = wave.preview, window.selected.uid
        view, scale = (wave.window, wave.trace_window), wave.scale
        raw = [array.copy() for array in preview.samples]
        displayed = list(wave.display_samples)
        plot = wave.size(), wave.plot_rect()

        def assert_unchanged():
            self.settle()
            self.assertIs(wave.preview, preview)
            self.assertEqual(window.selected.uid, uid)
            self.assertEqual((wave.size(), wave.plot_rect()), plot)
            self.assertEqual((wave.window, wave.trace_window), view)
            self.assertEqual(wave.selected_trace, 7)
            self.assertEqual(wave.scale, scale)
            self.assertTrue(wave.aspect_locked)
            for actual, expected in zip(preview.samples, raw):
                np.testing.assert_array_equal(actual, expected)
                self.assertFalse(actual.flags.writeable)
            for actual, expected in zip(wave.display_samples, displayed):
                self.assertIs(actual, expected)

        with patch('numpy.fft.rfft', side_effect=AssertionError('Details navigation repeated FFT')), \
             patch('segd_imager.ui.waveform.bandpass_display',
                   side_effect=AssertionError('Details navigation repeated band DSP')):
            for key in (None, 'filtre'):
                if key is None:
                    window.close_context()
                else:
                    window.open_context(key)
                assert_unchanged()
                window.details_button.setChecked(True)
                assert_unchanged()
                self.assertTrue(window.details_window.isWindow())
                self.assertFalse(window.details_window.isModal())
                self.assertIs(window.tabs.window(), window.details_window)
                self.assertTrue(window.tabs.isVisible())
                window.tabs.setCurrentWidget(window.spectrum)
                assert_unchanged()
                window.details_window.close()
                assert_unchanged()
                self.assertFalse(window.tabs.isVisible())
                self.assertFalse(window.details_button.isChecked())

            window.details_button.setChecked(True)
            window.focus_button.setChecked(True)
            self.settle()
            plot = wave.size(), wave.plot_rect()
            assert_unchanged()
            self.assertTrue(window.isFullScreen())
            self.assertTrue(window.tabs.isVisible())
            QTest.keyClick(window.details_window, Qt.Key.Key_Escape)
            assert_unchanged()
            self.assertFalse(window.tabs.isVisible())
            self.assertTrue(window.isFullScreen())

        self.assertEqual(self.source_digests[paths[0]], hashlib.sha256(paths[0].read_bytes()).hexdigest())


class FullscreenOnLoadUITests(MainViewFixtureCase):
    fullscreen_on_load = True

    def test_first_successful_preview_enters_fullscreen_and_browsing_respects_escape(self):
        window, wave = self.window, self.window.waveform
        self.assertFalse(window.isFullScreen())
        rejected = self.root / 'bad.sgd'
        rejected.write_bytes(b'not a SEG-D record')
        window.add_paths([rejected])
        self.wait_idle()
        self.assertIsNone(wave.preview)
        self.assertFalse(window.isFullScreen())

        window.search.setText('shot')
        window.open_context('veri')
        self.app.processEvents()
        self.assertTrue(window.context_sidebar.isVisible())
        paths = self.add_records(channels=12, count=2)
        self.assertIsNotNone(wave.preview)
        self.assertTrue(window.isFullScreen())
        self.assertTrue(window.focus_button.isChecked())
        self.assertTrue(window.menuBar().isVisible())
        self.assertFalse(window.context_sidebar.isVisible())
        self.assertIsNone(window.single_trace_pitch.currentData())
        self.assertEqual(wave.width(), window.comparison.width())
        first_uid = wave.preview.record_uid

        window.activateWindow()
        window.setFocus()
        self.app.processEvents()
        QTest.keyClick(window, Qt.Key.Key_Escape)
        self.app.processEvents()
        self.assertFalse(window.isFullScreen())
        window.move_record(1)
        self.wait_idle()
        self.assertIsNotNone(wave.preview)
        self.assertNotEqual(wave.preview.record_uid, first_uid)
        self.assertFalse(window.isFullScreen())
        for source in paths:
            self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), self.source_digests[source])
