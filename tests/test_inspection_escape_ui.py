"""Inspection navigation and keyboard cancellation without camera changes."""
import hashlib
import json
from threading import Event
import time
from unittest.mock import patch

from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QTabBar, QWidget

from segd_imager.render.region_spectrum import RegionSelection
from tests.test_comparison_ui import MainViewFixtureCase


class InspectionEscapeUITests(MainViewFixtureCase):
    region = RegionSelection(.5, 1., 1, 11)

    def geometry(self):
        wave = self.window.waveform
        return wave.size(), wave.mapToGlobal(QPoint()), wave.window, wave.trace_window

    def press_escape(self, target):
        QWidget.window(target).activateWindow()
        target.setFocus()
        self.app.processEvents()
        QTest.keyClick(target, Qt.Key.Key_Escape)
        self.app.processEvents()

    def test_inspection_routes_to_spectrum_and_retains_internal_diagnostic(self):
        self.add_records()
        w, wave = self.window, self.window.waveform
        wave.set_view((.3, 1.4), (1., 11.))
        before = self.geometry()
        raw = [hashlib.sha256(a.tobytes()).hexdigest() for a in wave.preview.samples]
        w.linear_noise_controls.analyze(); self.wait_idle()
        result = w.linear_noise_controls.result
        self.assertIsNotNone(result)
        w.linear_noise_controls.view.close()
        menu = w.application_menus['inceleme']
        self.assertFalse(any('Çizgisel Gürültü' in item.text() for item in menu.actions()))
        w.context_menu_actions['inceleme'].trigger()
        self.app.processEvents()
        self.assertIs(w.context_stack.currentWidget(), w.comparison_toolbar)
        self.assertTrue(w.region_show.isVisible())
        self.assertFalse(w.linear_noise_toolbar.isVisible())
        self.assertFalse(any(tab.isVisible() for tab in w.context_sidebar.findChildren(QTabBar)))
        self.assertEqual(w.context_title.text(), 'İnceleme')
        self.assertIs(w.linear_noise_controls.result, result)
        self.assertEqual(self.geometry(), before)
        self.assertEqual(raw, [hashlib.sha256(a.tobytes()).hexdigest() for a in wave.preview.samples])
        report_path = self.root/'inspection.json'
        w.write_report(report_path)
        features = json.loads(report_path.read_text(encoding='utf-8'))['available_features']
        self.assertTrue(features['region_spectrum'])
        self.assertFalse(features['linear_noise_diagnostics'])

    def test_spectrum_escape_from_plot_and_parameter_field_clears_only_analysis_area(self):
        self.add_records()
        w, wave = self.window, self.window.waveform
        w.focus_button.setChecked(True)
        wave.set_view((.3, 1.4), (1., 11.))
        self.app.processEvents()
        before = self.geometry()
        for location in ('plot', 'parameters'):
            with self.subTest(location=location):
                w.area_selection.publish(self.region, 'spectrum')
                self.assertIsNotNone(w.spectrum.region_result)
                if location == 'parameters':
                    w.open_context('inceleme')
                    target = w.region_start
                else:
                    target = w.spectrum.plot
                self.press_escape(target)
                self.assertIsNone(wave.region)
                self.assertIsNone(w.spectrum.region_result)
                self.assertIsNone(w.spectrum.report()['region'])
                self.assertFalse(wave.region_mode)
                self.assertFalse(w.region_mode_button.isChecked())
                self.assertTrue(w.details_window.isVisible())
                self.assertTrue(w.isFullScreen())
                self.assertEqual(self.geometry(), before)

    def test_escape_during_drag_discards_draft_and_previous_roi_and_restores_fk(self):
        self.add_records()
        w, wave = self.window, self.window.waveform
        w.area_selection.publish(self.region, 'spectrum')
        w.details_button.setChecked(False)
        w.open_fk_filter()
        before = self.geometry()
        w.fk_window.begin_drawing()
        self.assertFalse(w.fk_window.isVisible())
        rect = wave.plot_rect()
        start = QPoint(round(rect.left()+rect.width()*.2), round(rect.top()+rect.height()*.3))
        end = start+QPoint(70, 60)
        QTest.mousePress(wave, Qt.MouseButton.LeftButton, pos=start)
        QTest.mouseMove(wave, end)
        self.press_escape(wave)
        QTest.mouseRelease(wave, Qt.MouseButton.LeftButton, pos=end)
        self.app.processEvents()
        self.assertIsNone(wave.region)
        self.assertIsNone(wave._region_draft)
        self.assertFalse(w.area_selection.active)
        self.assertFalse(wave.region_mode)
        self.assertTrue(w.fk_window.isVisible())
        self.assertIsNone(w.fk_window.spectrum)
        self.assertEqual(self.geometry(), before)

    def test_fk_escape_discards_polygon_before_aperture_then_closes_window(self):
        self.add_records()
        w, wave = self.window, self.window.waveform
        w.open_fk_filter()
        w.area_selection.publish(self.region, 'fk'); self.wait_idle()
        fk = w.fk_window
        self.assertIsNotNone(fk.spectrum, fk.status.text())
        spectrum = fk.spectrum
        before = self.geometry()
        fk.plot.vertices = [(.05, 20.), (.15, 20.), (.15, 70.), (.05, 70.)]
        fk.plot.changed.emit()
        self.assertTrue(fk.apply.isEnabled())
        self.press_escape(fk.plot)
        self.assertFalse(fk.plot.vertices)
        self.assertFalse(fk.apply.isEnabled())
        self.assertIs(fk.spectrum, spectrum)
        self.assertEqual(wave.region, self.region)
        self.assertTrue(fk.isVisible())
        self.press_escape(fk.attenuation)
        self.assertIsNone(wave.region)
        self.assertIsNone(fk.spectrum)
        self.assertIsNone(fk.result)
        self.assertTrue(fk.isVisible())
        self.assertEqual(self.geometry(), before)
        self.press_escape(fk)
        self.assertFalse(fk.isVisible())

    def test_escape_cancels_pending_fk_and_late_worker_cannot_restore_selection(self):
        self.add_records()
        w, wave = self.window, self.window.waveform
        w.open_fk_filter()
        entered, release = Event(), Event()
        from segd_imager.qc.fk_filter import analyze_fk
        def blocked(*args, **kwargs):
            entered.set()
            release.wait(5)
            return analyze_fk(*args, **kwargs)
        with patch('segd_imager.ui.fk_filter.analyze_fk', side_effect=blocked):
            w.area_selection.publish(self.region, 'fk')
            deadline = time.monotonic()+5
            while not entered.is_set():
                self.app.processEvents(); time.sleep(.001)
                self.assertLess(time.monotonic(), deadline)
            try:
                before = self.geometry()
                fk = w.fk_window
                cancellation = fk.cancel_event
                self.press_escape(fk)
                self.assertTrue(cancellation.is_set())
                self.assertIsNone(fk.job)
                self.assertIsNone(wave.region)
            finally:
                release.set()
            self.wait_idle()
            self.assertIsNone(fk.spectrum)
            self.assertIsNone(fk.result)
            self.assertIsNone(wave.region)
            self.assertFalse(fk.apply.isEnabled())
            self.assertEqual(self.geometry(), before)

    def test_escape_without_selection_preserves_existing_tool_close_behavior(self):
        self.add_records()
        w = self.window
        for key, field in (('inceleme',w.region_start),('cizgisel',w.linear_noise_controls.start)):
            with self.subTest(key=key):
                w.open_context(key)
                self.assertIsNone(w.waveform.region)
                self.press_escape(field)
                self.assertFalse(w.context_sidebar.isVisible())
                self.assertIsNone(w.waveform.region)
