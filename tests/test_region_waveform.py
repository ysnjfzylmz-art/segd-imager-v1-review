"""Shot ROI uses real time and ordinal trace cells without touching samples."""
import hashlib
import os
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import numpy as np
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication

from segd_imager.render.region_spectrum import RegionSelection
from segd_imager.render.display import bandpass_display
from segd_imager.ui.waveform import Waveform
from tests.test_viewport import preview_fixture


class RegionWaveformTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.wave = Waveform()
        self.wave.resize(900, 650)
        self.wave.show()
        self.wave.set_preview(preview_fixture())
        self.app.processEvents()
        self.changes = []
        self.wave.region_changed.connect(self.changes.append)

    def tearDown(self):
        self.wave.close()
        self.app.processEvents()

    def point(self, trace, seconds):
        w = self.wave
        r = w.plot_rect()
        return QPointF(r.left()+(trace-w.trace_window[0])/(w.trace_window[1]-w.trace_window[0])*r.width(),
                       r.top()+(seconds-w.window[0])/(w.window[1]-w.window[0])*r.height())

    def send(self, kind, point, button=Qt.MouseButton.NoButton, buttons=Qt.MouseButton.NoButton):
        self.app.sendEvent(self.wave, QMouseEvent(kind, point, point, button, buttons,
                                                Qt.KeyboardModifier.NoModifier))

    def drag(self, start, end, during=None):
        self.send(QEvent.Type.MouseButtonPress, start, Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton)
        self.send(QEvent.Type.MouseMove, end, buttons=Qt.MouseButton.LeftButton)
        if during:
            during()
        self.send(QEvent.Type.MouseButtonRelease, end, Qt.MouseButton.LeftButton)

    def assert_region(self, expected):
        r = self.wave.region
        self.assertEqual((r.trace_start, r.trace_stop), (expected.trace_start, expected.trace_stop))
        self.assertAlmostEqual(r.time_start, expected.time_start, places=12)
        self.assertAlmostEqual(r.time_end, expected.time_end, places=12)

    def test_reverse_rectangle_maps_nonzero_origin_and_emits_only_final(self):
        w = self.wave
        original_view = w.window, w.trace_window
        w.set_region_mode(True)
        self.drag(self.point(7.8, 1.2), self.point(2.2, .4),
                  during=lambda: self.assertEqual(self.changes, []))
        self.assert_region(RegionSelection(.4, 1.2, 2, 8))
        self.assertEqual(len(self.changes), 1)
        self.assertEqual((w.window, w.trace_window), original_view)
        self.assertIsNone(w.selected_trace)

    def test_click_or_one_dimensional_tiny_drag_never_creates_region(self):
        w = self.wave
        w.set_region_mode(True)
        point = self.point(4, 1.)
        for delta in (QPointF(0, 0), QPointF(2, 2), QPointF(100, 2), QPointF(2, 100)):
            self.drag(point, point+delta)
        self.assertIsNone(w.region)
        self.assertEqual(self.changes, [])
        self.assertIsNone(w.selected_trace)

    def test_setter_clamps_loaded_page_and_half_open_sample_extent(self):
        w = self.wave
        w.set_region(RegionSelection(-100., 100., -4, 40))
        expected_end = w.preview.traces[0].t0+len(w.preview.samples[0])*w.preview.traces[0].dt
        self.assert_region(RegionSelection(.1375, expected_end, 0, 12))
        old = w.region
        for region in (RegionSelection(np.nan, 1., 0, 2), RegionSelection(.5, np.inf, 0, 2),
                       RegionSelection(.5, .5, 0, 2), RegionSelection(8., 9., 0, 2),
                       RegionSelection(.5, 1., 12, 20), RegionSelection(.5, 1., 2, 2),
                       RegionSelection(.5, 1., .25, 2), RegionSelection(.5, 1., False, 2)):
            with self.subTest(region=region), self.assertRaises(ValueError):
                w.set_region(region)
            self.assertEqual(w.region, old)
        self.assertEqual(len(self.changes), 1)

    def test_drag_outside_plot_clamps_release_to_loaded_data(self):
        w = self.wave
        w.set_region_mode(True)
        self.drag(self.point(3.2, .6), self.point(100, 100.))
        end = w.preview.traces[0].t0+len(w.preview.samples[0])*w.preview.traces[0].dt
        self.assert_region(RegionSelection(.6, end, 3, 12))

    def test_roi_follows_viewport_without_recompute_or_sample_mutation(self):
        w = self.wave
        hashes = [hashlib.sha256(a.tobytes()).hexdigest() for a in w.preview.samples]
        w.set_band(True, (10., 15., 180., 240.))
        buffers = list(w.display_samples)
        with patch.object(w, '_refresh_scale', side_effect=AssertionError('ROI changed display transform')), \
             patch('segd_imager.ui.waveform.bandpass_display', side_effect=AssertionError('ROI ran filter')), \
             patch('numpy.fft.rfft', side_effect=AssertionError('ROI ran FFT')):
            selection = RegionSelection(.5, 1.2, 2, 7)
            w.set_region(selection)
            first = w.region_pixel_rect()
            w.set_view((.4, 2.), (1., 10.))
            second = w.region_pixel_rect()
            self.assertNotEqual(first, second)
            self.assert_region(selection)
            self.assertAlmostEqual(second.left(), self.point(2., .5).x())
            self.assertAlmostEqual(second.top(), self.point(2., .5).y())
            w.resize(1000, 750)
            self.app.processEvents()
            self.assert_region(selection)
            self.assertFalse(w.grab().isNull())
            w.set_region_mode(True)
            w.set_region_mode(False)
            self.assert_region(selection)
        self.assertEqual(hashes, [hashlib.sha256(a.tobytes()).hexdigest() for a in w.preview.samples])
        self.assertTrue(all(not a.flags.writeable for a in w.preview.samples))
        self.assertTrue(all(a is b for a, b in zip(buffers, w.display_samples)))
        self.assertEqual(len(self.changes), 1)

    def test_move_preserves_size_and_corner_resize_commits_once(self):
        w = self.wave
        w.set_region(RegionSelection(.5, 1.5, 2, 6))
        w.set_region_mode(True)
        self.changes.clear()
        self.drag(self.point(4., 1.), self.point(6., 1.4),
                  during=lambda: self.assertEqual(self.changes, []))
        self.assert_region(RegionSelection(.9, 1.9, 4, 8))
        self.assertEqual(len(self.changes), 1)
        self.changes.clear()
        self.drag(self.point(8., 1.9), self.point(9.7, 2.2),
                  during=lambda: self.assertEqual(self.changes, []))
        self.assert_region(RegionSelection(.9, 2.2, 4, 10))
        self.assertEqual(len(self.changes), 1)

    def test_mode_off_cancels_draft_normal_pan_and_click_stay_available(self):
        w = self.wave
        w.set_view((1., 2.), (3., 9.))
        w.set_region_mode(True)
        self.send(QEvent.Type.MouseButtonPress, self.point(4., 1.1), Qt.MouseButton.LeftButton,
                  Qt.MouseButton.LeftButton)
        self.send(QEvent.Type.MouseMove, self.point(7., 1.8), buttons=Qt.MouseButton.LeftButton)
        w.set_region_mode(False)
        self.send(QEvent.Type.MouseButtonRelease, self.point(7., 1.8), Qt.MouseButton.LeftButton)
        self.assertIsNone(w.region)
        self.assertEqual(self.changes, [])
        self.drag(self.point(6., 1.5), self.point(7.5, 1.75))
        np.testing.assert_allclose(w.window, (.75, 1.75), rtol=0, atol=1e-12)
        np.testing.assert_allclose(w.trace_window, (1.5, 7.5), rtol=0, atol=1e-12)
        self.drag(self.point(4.5, 1.), self.point(4.5, 1.))
        self.assertEqual(w.selected_trace, 4)
        self.assertIsNone(w.region)

    def test_record_or_page_message_clears_and_doubleclick_mode_is_explicit(self):
        w = self.wave
        w.set_region(RegionSelection(.5, 1.5, 2, 6))
        w.set_region_mode(True)
        w.set_view((.5, 2.), (2., 10.))
        before = w.window, w.trace_window
        self.send(QEvent.Type.MouseButtonDblClick, self.point(4., 1.), Qt.MouseButton.LeftButton)
        self.assertEqual((w.window, w.trace_window), before)
        w.set_preview(preview_fixture(uid='another-page'))
        self.assertIsNone(w.region)
        self.assertTrue(w.region_mode)
        self.assertIsNone(self.changes[-1])
        w.set_region(RegionSelection(.6, 1.6, 2, 6))
        w.set_message('Yükleniyor')
        self.assertIsNone(w.region)
        self.assertIsNone(w.preview)
        self.assertIsNone(w.region_pixel_rect())
        with self.assertRaises(ValueError):
            w.set_region(RegionSelection(.6, 1.6, 2, 6))

    def test_band_buffers_and_errors_cache_by_exact_preview_and_band_only(self):
        w = self.wave
        w.set_band(True, (10., 15., 180., 240.))
        buffers = list(w.display_samples)
        edges = w.display_status['edge_samples']
        with patch('segd_imager.ui.waveform.bandpass_display', side_effect=AssertionError('Repeated filter')), \
             patch('numpy.fft.rfft', side_effect=AssertionError('Repeated FFT')):
            w.set_per_trace(True)
            w.set_center_dc(False)
            w.set_reference_locked(True)
            w.set_mode('density')
            w.set_gain(2.)
            w.set_clip(1.)
            w.set_band(True, (10., 15., 180., 240.))
            self.assertTrue(all(a is b for a, b in zip(buffers, w.display_samples)))
            self.assertEqual(w.display_status['edge_samples'], edges)
        with patch('segd_imager.ui.waveform.bandpass_display', wraps=bandpass_display) as band:
            w.set_band(True, (8., 12., 180., 240.))
            self.assertEqual(band.call_count, len(w.preview.samples))
            band.reset_mock()
            # Equal UID/shape does not make a new decoded Preview the same source.
            w.set_preview(preview_fixture())
            self.assertEqual(band.call_count, len(w.preview.samples))
        w.set_band(True, (10., 15., 500., 600.))
        error = w.display_status['error']
        self.assertIsNotNone(error)
        invalid = list(w.display_samples)
        with patch('segd_imager.ui.waveform.bandpass_display', side_effect=AssertionError('Repeated invalid filter')):
            w.set_center_dc(True)
            w.set_per_trace(False)
            w.reset_reference()
            self.assertEqual(w.display_status['error'], error)
            self.assertTrue(all(a is b for a, b in zip(invalid, w.display_samples)))
            self.assertTrue(all(not a.flags.writeable for a in w.display_samples))
        w.set_message('Yükleniyor')
        self.assertIsNone(w._band_cache)


if __name__ == '__main__':
    unittest.main()
