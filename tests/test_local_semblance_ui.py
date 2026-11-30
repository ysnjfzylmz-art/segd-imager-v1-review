"""Map/Original integration, native source isolation and diagnostic lifecycle."""
from threading import Event
from unittest.mock import patch

import numpy as np
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtTest import QTest

from segd_imager.qc.local_semblance import local_semblance
from tests.test_comparison_ui import MainViewFixtureCase


class LocalSemblanceUITests(MainViewFixtureCase):
    def prepare(self):
        self.add_records(channels=16)
        c = self.window.linear_noise_controls
        self.window.open_context('cizgisel')
        c.method.setCurrentIndex(c.method.findData('semblance'))
        return c

    def test_controls_map_fixed_color_scale_and_main_canvas_preserved(self):
        c = self.prepare()
        w = self.window
        raw = w.waveform.preview
        before = w.waveform.size(), w.waveform.plot_rect(), w.waveform.mapToGlobal(QPoint()), w.waveform.window
        self.assertTrue(c.aperture.isVisible())
        self.assertFalse(c.fmin.isVisible())
        c.analyze()
        self.wait_idle()
        self.assertIsNotNone(c.result)
        self.assertIs(c.canvases.currentWidget(), c.map)
        self.assertFalse(c.gain.isEnabled())
        self.assertFalse(c.reference.isEnabled())
        self.assertIs(w.waveform.preview, raw)
        self.assertEqual(before, (w.waveform.size(), w.waveform.plot_rect(), w.waveform.mapToGlobal(QPoint()), w.waveform.window))
        self.assertEqual(c.result.metadata['input_stage'], 'raw_decoded_pre_filter_pre_gain')
        self.assertFalse(c.result.metadata['automatic_flags'])

    def test_map_click_opens_correct_raw_time_and_channel_without_main_changes(self):
        c = self.prepare()
        c.analyze()
        self.wait_idle()
        i, column = 8, 100
        time = c.result.original.traces[i].t0+int(c.result.sample_indices[column])*.001
        main_view = self.window.waveform.window, self.window.waveform.trace_window
        rect = c.map.plot_rect()
        nx, nt = c.result.semblance.shape
        point = QPoint(round(rect.left()+(i+.5)/nx*rect.width()), round(rect.top()+(column+.5)/nt*rect.height()))
        QTest.mouseClick(c.map, Qt.MouseButton.LeftButton, pos=point)
        self.app.processEvents()
        self.assertEqual(c.branch.currentData(), 'original')
        self.assertEqual(c.wave.selected_trace, i)
        self.assertLessEqual(c.wave.window[0], time)
        self.assertGreaterEqual(c.wave.window[1], time)
        self.assertEqual(main_view, (self.window.waveform.window, self.window.waveform.trace_window))
        c.gain.setValue(10)
        self.assertEqual(c.wave.gain, 10)
        c.branch.setCurrentIndex(0)
        self.assertFalse(c.gain.isEnabled())
        c.view.close()
        c.show_result()
        self.assertTrue(c.view.isVisible())

    def test_gray_click_and_parameter_change_invalidate_map(self):
        c = self.prepare()
        c.analyze()
        self.wait_idle()
        c.inspect_cell(0, 0)
        self.assertEqual(c.branch.currentData(), 'semblance')
        self.assertIn('pencere', c.view_status.text())
        c.time_gate.setValue(60)
        self.assertIsNone(c.result)
        self.assertIsNone(c.map.result)
        self.assertFalse(c.open_view.isEnabled())

    def test_methods_remember_separate_slope_drafts_and_sem_defaults_horizontal(self):
        c = self.prepare()
        self.assertEqual(c.slope.value(), 0)
        c.slope.setValue(.5)
        c.method.setCurrentIndex(0)
        self.assertEqual(c.slope.value(), .25)
        c.method.setCurrentIndex(1)
        self.assertEqual(c.slope.value(), .5)

    def test_cancel_inflight_does_not_publish_map_and_switch_method_clears_result(self):
        c = self.prepare()
        release = Event()
        def slow(*args):
            release.wait(5)
            return local_semblance(*args[:3])
        with patch('segd_imager.ui.linearnoisetools.local_semblance', slow):
            c.analyze()
            c.cancel_analysis()
            release.set()
            self.wait_idle()
        self.assertIsNone(c.result)
        c.analyze()
        self.wait_idle()
        self.assertIsNotNone(c.result)
        c.method.setCurrentIndex(0)
        self.assertIsNone(c.result)
        self.assertFalse(c.aperture.isVisible())
        self.assertTrue(c.fmin.isVisible())
