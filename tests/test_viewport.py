"""Viewport contracts: ordinal trace cells and seconds, without sample mutation."""
import hashlib
import os
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import numpy as np
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QMouseEvent, QWheelEvent
from PySide6.QtWidgets import QApplication

from segd_imager.io.segd.reader import Preview, Trace
from segd_imager.render.viewport import axis_ticks, bounded_window
from segd_imager.ui.app import configure_app
from segd_imager.ui.waveform import Waveform


def preview_fixture(count=12, nsamples=4001, dt=.001, t0=.1375, uid='viewport'):
    """Direct decoded fixture with nonzero origin and nonordinal trace numbers."""
    seconds = np.arange(nsamples, dtype=np.float64)*dt
    arrays = []
    traces = []
    for j in range(count):
        a = (j + np.sin(2*np.pi*45*seconds+j*.13)
             + .2*np.sin(2*np.pi*3*seconds)).astype(np.float64)
        a.flags.writeable = False
        arrays.append(a)
        traces.append(Trace(number=200+7*j, channel_set=2, channel_type=1,
                            data_offset=0, nsamples=nsamples, dt=dt, t0=t0,
                            edit_code=0))
    return Preview(uid, traces, arrays, count, False)


class ViewportMathTests(unittest.TestCase):
    def test_bounds_preserve_span_and_reject_invalid_ranges(self):
        self.assertEqual(bounded_window(-8., 2., (.5, 5.5), .001), (.5, 2.5))
        self.assertEqual(bounded_window(9., 2., (.5, 5.5), .001), (3.5, 5.5))
        self.assertEqual(bounded_window(9., 20., (.5, 5.5), .001), (.5, 5.5))
        lo, hi = bounded_window(1., .00001, (.5, 5.5), .001)
        self.assertAlmostEqual(hi-lo, .001)
        for start, span, extent in ((np.nan, 1., (0., 1.)),
                                     (0., np.inf, (0., 1.)),
                                     (0., 0., (0., 1.)),
                                     (0., -1., (0., 1.)),
                                     (0., 1., (1., 1.))):
            with self.subTest(start=start, span=span, extent=extent):
                with self.assertRaises(ValueError):
                    bounded_window(start, span, extent, .001)

    def test_time_ticks_keep_true_origin_and_readable_pixel_spacing(self):
        for lo, hi, pixels in ((.1375, 3.6375, 584),
                                (.1375, .1435, 180),
                                (-.002, .002, 600)):
            with self.subTest(lo=lo, hi=hi, pixels=pixels):
                ticks, step = axis_ticks(lo, hi, pixels, 64)
                self.assertTrue(ticks)
                self.assertGreaterEqual(step/(hi-lo)*pixels, 64-1e-9)
                self.assertTrue(all(lo-1e-12 <= t <= hi+1e-12 for t in ticks))
                self.assertTrue(all(b > a for a, b in zip(ticks, ticks[1:])))
                # Labels are ticks in absolute seconds, never a shifted zero origin.
                for tick in ticks:
                    self.assertAlmostEqual(tick/step, round(tick/step), places=9)


class WaveformViewportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        configure_app(cls.app)

    def setUp(self):
        self.widget = Waveform()
        self.widget.resize(900, 650)
        self.widget.show()
        self.widget.set_preview(preview_fixture())
        self.app.processEvents()

    def tearDown(self):
        self.widget.close()
        self.app.processEvents()

    def point(self, trace_coordinate, seconds):
        w = self.widget
        r = w.plot_rect()
        return QPointF(r.left()+(trace_coordinate-w.trace_window[0])
                       /(w.trace_window[1]-w.trace_window[0])*r.width(),
                       r.top()+(seconds-w.window[0])/(w.window[1]-w.window[0])*r.height())

    def send_mouse(self, kind, position, button=Qt.MouseButton.NoButton,
                   buttons=Qt.MouseButton.NoButton):
        event = QMouseEvent(kind, position, position, button, buttons,
                            Qt.KeyboardModifier.NoModifier)
        self.app.sendEvent(self.widget, event)

    def send_wheel(self, position, delta, modifiers=Qt.KeyboardModifier.NoModifier, *, pixel_delta=0):
        event = QWheelEvent(position, position, QPoint(0, pixel_delta), QPoint(0, delta),
                            Qt.MouseButton.NoButton, modifiers,
                            Qt.ScrollPhase.NoScrollPhase, False)
        self.app.sendEvent(self.widget, event)

    def assert_window(self, actual, expected):
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)

    def test_wheel_zooms_both_axes_at_pointer_and_modifiers_select_one_axis(self):
        w = self.widget
        w.set_view((.5, 2.5), (2., 10.))
        position = self.point(4., 1.)
        self.send_wheel(position, 60)
        self.send_wheel(position, 60)
        self.assert_window(w.window, (.6, 2.2))
        self.assert_window(w.trace_window, (2.4, 8.8))
        self.assert_window(self.point(4., 1.).toTuple(), position.toTuple())
        self.send_wheel(position, 0, pixel_delta=-120)
        self.assert_window(w.window, (.5, 2.5))
        self.assert_window(w.trace_window, (2., 10.))

        self.send_wheel(position, 120, Qt.KeyboardModifier.ControlModifier)
        self.assert_window(w.window, (.5, 2.5))
        self.assert_window(w.trace_window, (2.4, 8.8))
        self.send_wheel(position, -120, Qt.KeyboardModifier.ControlModifier)
        self.send_wheel(position, 120, Qt.KeyboardModifier.ShiftModifier)
        self.assert_window(w.window, (.6, 2.2))
        self.assert_window(w.trace_window, (2., 10.))
        before = w.window, w.trace_window
        self.send_wheel(QPointF(0., 0.), 120)
        self.assertEqual((w.window, w.trace_window), before)

    def test_zoom_and_set_view_clamp_to_data_and_minimum_sample_cell(self):
        w = self.widget
        w.set_view((-100., 100.), (-100., 100.))
        self.assert_window(w.window, w.extent)
        self.assert_window(w.trace_window, (0., 12.))
        w.set_view((999., 1000.), (999., 1001.))
        self.assert_window(w.window, (w.extent[1]-1., w.extent[1]))
        self.assert_window(w.trace_window, (10., 12.))
        for _ in range(30):
            w.zoom(.1)
            w.zoom(.1, horizontal=True)
        self.assertAlmostEqual(w.window[1]-w.window[0], .001)
        self.assertAlmostEqual(w.trace_window[1]-w.trace_window[0], 1.)
        self.assertGreaterEqual(w.window[0], w.extent[0])
        self.assertLessEqual(w.window[1], w.extent[1])
        self.assertGreaterEqual(w.trace_window[0], 0.)
        self.assertLessEqual(w.trace_window[1], 12.)
        before = w.window, w.trace_window
        position = w.plot_rect().center()
        self.send_wheel(position, 120)
        self.assert_window(w.window, before[0])
        self.assert_window(w.trace_window, before[1])

    def test_fractional_trace_cells_and_nonzero_time_origin_select_raw_sample(self):
        w = self.widget
        w.set_view((.4, 1.8), (2.25, 7.75))
        trace = w.preview.traces[4]
        k = 1234
        seconds = trace.t0+k*trace.dt
        messages = []
        w.cursor.connect(messages.append)
        for mode in ('wiggle', 'density'):
            w.set_mode(mode)
            for coordinate in (4.01, 4.5, 4.99):
                with self.subTest(mode=mode, coordinate=coordinate):
                    position = self.point(coordinate, seconds+.49*trace.dt)
                    self.assertEqual(w.sample_at(position), (4, k))
                    self.send_mouse(QEvent.Type.MouseMove, position)
                    self.assertIn(f'İz {trace.number}', messages[-1])
                    self.assertIn(f'örnek {k}', messages[-1])
                    self.assertIn(f'ham decode={w.preview.samples[4][k]:.7g}', messages[-1])
                    self.assertLessEqual(abs((seconds+.49*trace.dt)
                                             -(trace.t0+k*trace.dt)), trace.dt/2)
            self.assertEqual(w.sample_at(self.point(4.999, seconds)), (4, k))
            self.assertEqual(w.sample_at(self.point(5.001, seconds)), (5, k))
        self.assertIsNone(w.sample_at(QPointF(0., 0.)))
        w.set_view(w.extent, (0., 12.))
        self.assertEqual(w.sample_at(w.plot_rect().topLeft()), (0, 0))
        self.assertEqual(w.sample_at(w.plot_rect().bottomRight()), (11, 4000))

    def test_drag_pan_uses_press_coordinates_without_cumulative_drift(self):
        w = self.widget
        w.set_view((1., 2.), (3., 9.))
        r = w.plot_rect()
        origin = QPointF(r.center())
        self.send_mouse(QEvent.Type.MouseButtonPress, origin,
                        Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton)
        middle = origin+QPointF(r.width()*.1, r.height()*.1)
        final = origin+QPointF(r.width()*.25, r.height()*.25)
        self.send_mouse(QEvent.Type.MouseMove, middle, buttons=Qt.MouseButton.LeftButton)
        self.send_mouse(QEvent.Type.MouseMove, final, buttons=Qt.MouseButton.LeftButton)
        self.assert_window(w.window, (.75, 1.75))
        self.assert_window(w.trace_window, (1.5, 7.5))
        self.send_mouse(QEvent.Type.MouseButtonRelease, final, Qt.MouseButton.LeftButton)
        self.send_mouse(QEvent.Type.MouseMove, origin)
        self.assert_window(w.window, (.75, 1.75))
        self.assert_window(w.trace_window, (1.5, 7.5))
        self.send_mouse(QEvent.Type.MouseButtonPress, origin,
                        Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton)
        far = origin-QPointF(r.width()*100, r.height()*100)
        self.send_mouse(QEvent.Type.MouseMove, far, buttons=Qt.MouseButton.LeftButton)
        self.send_mouse(QEvent.Type.MouseButtonRelease, far, Qt.MouseButton.LeftButton)
        self.assert_window(w.window, (w.extent[1]-1., w.extent[1]))
        self.assert_window(w.trace_window, (6., 12.))

    def test_resize_preserves_ratio_when_feasible_and_reports_actual_bounds(self):
        w = self.widget
        w.set_view((.5, 1.5), (3., 9.))
        original = w.viewport_report()['seconds_per_trace_at_equal_pixel_length']
        w.aspect_locked = True
        w.resize(1000, 800)
        self.app.processEvents()
        report = w.viewport_report()
        self.assertAlmostEqual(report['seconds_per_trace_at_equal_pixel_length'], original)
        self.assert_window(w.trace_window, (3., 9.))
        self.assertGreater(w.window[1]-w.window[0], 1.)
        self.assertEqual(report['horizontal_unit'], 'ordinal_trace_cell_not_distance')
        self.assertFalse(report['processing_input'])
        w.aspect_locked = False
        before = w.window, w.trace_window
        w.resize(900, 650)
        self.app.processEvents()
        self.assertEqual((w.window, w.trace_window), before)
        w.set_preview(preview_fixture(count=1))
        w.reset_view()
        w.aspect_locked = True
        old_ratio = w.viewport_report()['seconds_per_trace_at_equal_pixel_length']
        w.resize(600, 1000)
        self.app.processEvents()
        report = w.viewport_report()
        self.assert_window(w.window, w.extent)
        self.assert_window(w.trace_window, (0., 1.))
        r = w.plot_rect()
        actual = ((w.window[1]-w.window[0])*r.width()
                  /((w.trace_window[1]-w.trace_window[0])*r.height()))
        self.assertAlmostEqual(report['seconds_per_trace_at_equal_pixel_length'], actual)
        self.assertNotAlmostEqual(actual, old_ratio)

    def test_next_record_keeps_comparison_window_then_clamps_shorter_record(self):
        w = self.widget
        w.set_view((1., 2.), (3.25, 8.25))
        w.set_preview(preview_fixture(uid='next-shot'))
        self.assert_window(w.window, (1., 2.))
        self.assert_window(w.trace_window, (3.25, 8.25))
        self.assertEqual(w.preview.record_uid, 'next-shot')
        w.set_preview(preview_fixture(count=4, nsamples=1001, t0=.5, uid='short-shot'))
        self.assert_window(w.window, (.5, 1.5))
        self.assert_window(w.trace_window, (0., 4.))
        w.reset_view()
        self.assert_window(w.window, w.extent)
        self.assert_window(w.trace_window, (0., 4.))

    def test_navigation_never_recomputes_band_or_mutates_decoded_samples(self):
        w = self.widget
        raw = w.preview.samples
        hashes = [hashlib.sha256(a.tobytes()).hexdigest() for a in raw]
        timing = [(t.t0, t.dt) for t in w.preview.traces]
        w.set_band(True, (10., 15., 180., 240.))
        self.assertIsNone(w.display_status['error'])
        display_buffers = list(w.display_samples)
        with patch.object(w, '_refresh_scale', side_effect=AssertionError('Viewport recomputed display')), \
                patch('segd_imager.ui.waveform.bandpass_display',
                      side_effect=AssertionError('Viewport recomputed band')):
            w.set_view((.5, 1.5), (2., 8.))
            w.zoom(.8)
            w.zoom(.8, horizontal=True)
            position = w.plot_rect().center()
            self.send_wheel(position, 120)
            self.send_mouse(QEvent.Type.MouseButtonPress, position,
                            Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton)
            self.send_mouse(QEvent.Type.MouseMove, position+QPointF(20., 20.),
                            buttons=Qt.MouseButton.LeftButton)
            self.send_mouse(QEvent.Type.MouseButtonRelease, position+QPointF(20., 20.),
                            Qt.MouseButton.LeftButton)
            w.aspect_locked = True
            w.resize(1000, 750)
            self.app.processEvents()
            w.reset_view()
            self.app.processEvents()
        self.assertTrue(all(a is b for a, b in zip(raw, w.preview.samples)))
        self.assertTrue(all(a is b for a, b in zip(display_buffers, w.display_samples)))
        self.assertTrue(all(not a.flags.writeable for a in raw))
        self.assertEqual(hashes, [hashlib.sha256(a.tobytes()).hexdigest() for a in raw])
        self.assertEqual(timing, [(t.t0, t.dt) for t in w.preview.traces])


if __name__ == '__main__':
    unittest.main()
