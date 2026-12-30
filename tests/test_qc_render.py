"""QC display contracts: ordered WT/VA and explicit decoded-amplitude scope."""
import hashlib
import os
import unittest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import numpy as np
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from segd_imager.io.segd.reader import Preview, Trace
from segd_imager.ui.app import configure_app
from segd_imager.ui.waveform import Waveform


def decoded_preview(values, uid='qc-shot', t0=.1375, dt=.001, channel_type=1):
    arrays = [np.array(a, dtype=np.float64, copy=True) for a in values]
    for a in arrays:
        a.setflags(write=False)
    traces = [Trace(number=31+19*j, channel_set=2, channel_type=channel_type,
                    data_offset=0, nsamples=len(a), dt=dt, t0=t0, edit_code=0)
              for j, a in enumerate(arrays)]
    return Preview(uid, traces, arrays, len(arrays), False)


class QCRenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        configure_app(cls.app)

    def setUp(self):
        self.widget = Waveform()
        self.widget.resize(700, 600)
        self.widget.set_center_dc(False)
        self.widget.set_gain(.2)
        self.widget.show()
        self.app.processEvents()

    def tearDown(self):
        self.widget.close()
        self.app.processEvents()

    def base_wave(self):
        t = np.arange(4000)*.001
        return np.sin(2*np.pi*45*t)+.3*np.sin(2*np.pi*3*t)

    def image(self):
        self.app.processEvents()
        return self.widget.grab().toImage()

    def point(self, trace_coordinate, sample_index):
        w = self.widget
        r = w.plot_rect()
        t = w.preview.traces[0].t0+sample_index*w.preview.traces[0].dt
        x = r.left()+(trace_coordinate-w.trace_window[0])/(w.trace_window[1]-w.trace_window[0])*r.width()
        y = r.top()+(t-w.window[0])/(w.window[1]-w.window[0])*r.height()
        return QPointF(x, y)

    def pixel(self, image, point):
        ratio = image.width()/self.widget.width()
        color = image.pixelColor(round(point.x()*ratio), round(point.y()*ratio))
        return np.array([color.red(), color.green(), color.blue()])

    def assert_black(self, image, point):
        self.assertLess(int(self.pixel(image, point).max()), 80)

    def assert_paper(self, image, point):
        # Light time rulers are allowed; ink/area fill is not.
        self.assertGreater(int(self.pixel(image, point).min()), 210)

    def assert_curve(self, image, point):
        colors = [self.pixel(image, point+QPointF(dx, dy))
                  for dx in (-1., 0., 1.) for dy in (-1., 0., 1.)]
        self.assertTrue(any(int(color.max()) < 150 and int(np.ptp(color)) < 25 for color in colors))

    def test_locked_reference_preserves_tenfold_shot_amplitude_difference(self):
        w = self.widget
        wave = self.base_wave()
        first = decoded_preview([wave], uid='reference-shot')
        second = decoded_preview([wave*.1], uid='weak-shot')
        hashes = [hashlib.sha256(p.samples[0].tobytes()).hexdigest() for p in (first, second)]
        w.set_preview(first)
        w.set_reference_locked(True)
        scale = w.reference_scale
        first_rms = np.sqrt(np.mean(((w.display_samples[0]-w.centers[0])/w.trace_scales[0])**2))
        w.set_message('Önizleme okunuyor…')
        w.set_preview(second)
        second_rms = np.sqrt(np.mean(((w.display_samples[0]-w.centers[0])/w.trace_scales[0])**2))
        self.assertEqual(w.reference_scale, scale)
        self.assertEqual(w.trace_scales[0], scale)
        self.assertEqual(w.reference_source, 'reference-shot')
        self.assertAlmostEqual(first_rms/second_rms, 10.)
        self.assertEqual(w.display_status['amplitude_scope'], 'locked_reference')
        self.assertEqual(w.display_status['reference_record_uid'], 'reference-shot')
        self.assertEqual(w.display_status['reference_unit'], 'uncalibrated_decode')
        self.assertFalse(w.display_status['processing_input'])
        self.assertEqual(hashes, [hashlib.sha256(p.samples[0].tobytes()).hexdigest() for p in (first, second)])
        self.assertTrue(all(not p.samples[0].flags.writeable for p in (first, second)))

    def test_unlock_restores_record_p98_and_reset_captures_current_shot(self):
        w = self.widget
        wave = self.base_wave()
        first, second = decoded_preview([wave], uid='strong'), decoded_preview([wave*.1], uid='weak')
        w.set_preview(first)
        w.set_reference_locked(True)
        initial = w.reference_scale
        w.set_preview(second)
        w.reset_reference()
        self.assertAlmostEqual(w.reference_scale, initial*.1)
        self.assertEqual(w.reference_source, 'weak')
        w.set_reference_locked(False)
        self.assertIsNone(w.reference_scale)
        self.assertIsNone(w.reference_source)
        self.assertEqual(w.display_status['amplitude_scope'], 'record_page')
        weak_normalized = w.display_samples[0]/w.trace_scales[0]
        w.set_preview(first)
        np.testing.assert_allclose(w.display_samples[0]/w.trace_scales[0], weak_normalized, rtol=1e-13, atol=1e-13)
        self.assertIsNone(w.display_status['reference_record_uid'])

    def test_dc_and_filter_changes_start_new_reference_signature(self):
        w = self.widget
        wave = self.base_wave()
        w.set_preview(decoded_preview([wave+2.], uid='old-branch'))
        w.set_reference_locked(True)
        signature = w.reference_signature
        w.set_preview(decoded_preview([wave*.1+.7], uid='new-branch'))
        self.assertEqual(w.reference_source, 'old-branch')
        w.set_center_dc(True)
        self.assertNotEqual(w.reference_signature, signature)
        self.assertEqual(w.reference_source, 'new-branch')
        self.assertAlmostEqual(w.reference_scale, float(np.percentile(abs(wave*.1), 98)))
        signature = w.reference_signature
        w.set_band(True, (10., 15., 180., 240.))
        self.assertIsNone(w.display_status['error'])
        self.assertNotEqual(w.reference_signature, signature)
        self.assertEqual(w.reference_source, 'new-branch')
        band_values = w.display_samples[0]
        expected = float(np.percentile(abs(band_values[np.isfinite(band_values)]-w.centers[0]), 98))
        self.assertAlmostEqual(w.reference_scale, expected)
        signature = w.reference_signature
        w.set_band(False, (10., 15., 180., 240.))
        self.assertNotEqual(w.reference_signature, signature)
        self.assertAlmostEqual(w.reference_scale, float(np.percentile(abs(wave*.1), 98)))

    def test_dt_and_channel_type_changes_do_not_reuse_reference(self):
        w = self.widget
        wave = self.base_wave()
        w.set_preview(decoded_preview([wave], uid='original'))
        w.set_reference_locked(True)
        signature = w.reference_signature
        w.set_preview(decoded_preview([wave*.1], uid='other-dt', dt=.002))
        self.assertNotEqual(w.reference_signature, signature)
        self.assertEqual(w.reference_source, 'other-dt')
        self.assertAlmostEqual(w.reference_scale, float(np.percentile(abs(wave*.1), 98)))
        signature = w.reference_signature
        w.set_preview(decoded_preview([wave*.2], uid='other-channel', dt=.002, channel_type=2))
        self.assertNotEqual(w.reference_signature, signature)
        self.assertEqual(w.reference_source, 'other-channel')

    def test_reader_context_changes_start_a_separate_decoded_reference(self):
        w = self.widget
        wave = self.base_wave()
        w.reference_context = ('auto', '2.1', 8058, 'survey-folder-a')
        w.set_preview(decoded_preview([wave], uid='a-strong'))
        w.set_reference_locked(True)
        scale, signature = w.reference_scale, w.reference_signature
        w.set_preview(decoded_preview([wave*.1], uid='a-weak'))
        self.assertEqual(w.reference_scale, scale)
        self.assertEqual(w.reference_signature, signature)
        self.assertEqual(w.reference_source, 'a-strong')
        w.reference_context = ('auto', '2.1', 8058, 'survey-folder-b')
        w.set_preview(decoded_preview([wave*.2], uid='b-shot'))
        self.assertNotEqual(w.reference_signature, signature)
        self.assertAlmostEqual(w.reference_scale, scale*.2)
        self.assertEqual(w.reference_source, 'b-shot')

    def test_zero_or_nonfinite_first_shot_waits_for_measurable_reference(self):
        w = self.widget
        wave = self.base_wave()
        for invalid in (np.zeros(len(wave)), np.full(len(wave), np.nan), np.full(len(wave), np.inf)):
            with self.subTest(first_sample=invalid[0]):
                w.set_reference_locked(False)
                w.set_preview(decoded_preview([invalid], uid='no-reference'))
                w.set_reference_locked(True)
                self.assertIsNone(w.reference_scale)
                self.assertIsNone(w.reference_source)
                self.assertEqual(w.display_status['amplitude_scope'], 'awaiting_reference')
                self.assertIsNone(w.display_status['reference_scale'])
                self.assertEqual(w.display_status['effective_display_scale'], 1.)
                w.set_preview(decoded_preview([wave], uid='first-measurable'))
                self.assertEqual(w.reference_source, 'first-measurable')
                self.assertAlmostEqual(w.reference_scale, float(np.percentile(abs(wave), 98)))
                self.assertEqual(w.display_status['amplitude_scope'], 'locked_reference')

    def test_empty_shot_keeps_valid_reference_but_changed_invalid_branch_clears_it(self):
        w = self.widget
        wave = self.base_wave()
        w.reference_context = ('auto', '2.1', 8058, 'survey-a')
        w.set_preview(decoded_preview([wave], uid='valid-reference'))
        w.set_reference_locked(True)
        scale = w.reference_scale
        for invalid in (np.zeros(len(wave)), np.full(len(wave), np.nan)):
            w.set_preview(decoded_preview([invalid], uid='empty-shot'))
            self.assertEqual(w.reference_source, 'valid-reference')
            self.assertEqual(w.reference_scale, scale)
            self.assertEqual(w.display_status['amplitude_scope'], 'locked_reference')
        w.reference_context = ('auto', '2.1', 8058, 'survey-b')
        w.set_preview(decoded_preview([np.zeros(len(wave))], uid='other-empty-shot'))
        self.assertIsNone(w.reference_source)
        self.assertIsNone(w.reference_scale)
        self.assertEqual(w.display_status['amplitude_scope'], 'awaiting_reference')
        w.set_preview(decoded_preview([wave*.2], uid='new-context-reference'))
        self.assertEqual(w.reference_source, 'new-context-reference')
        w.set_band(True, (10., 15., 180., 600.))
        self.assertIsNotNone(w.display_status['error'])
        self.assertIsNone(w.reference_source)
        self.assertIsNone(w.reference_scale)
        self.assertEqual(w.display_status['amplitude_scope'], 'awaiting_reference')

    def test_per_trace_scope_exposes_normalization_and_no_physical_unit(self):
        w = self.widget
        wave = self.base_wave()
        w.set_preview(decoded_preview([wave, wave*.01]))
        w.set_reference_locked(True)
        w.set_per_trace(True)
        first = (w.display_samples[0]-w.centers[0])/w.trace_scales[0]
        second = (w.display_samples[1]-w.centers[1])/w.trace_scales[1]
        np.testing.assert_allclose(first, second, rtol=1e-13, atol=1e-13)
        self.assertEqual(w.display_status['amplitude_scope'], 'per_trace')
        self.assertIsNone(w.display_status['reference_record_uid'])
        self.assertEqual(w.display_status['reference_unit'], 'uncalibrated_decode')
        self.assertTrue(w.display_status['per_trace_p98'])
        self.assertFalse(w.display_status['processing_input'])
        np.testing.assert_array_equal(w.preview.samples[1], wave*.01)

    def test_wtva_fills_positive_right_lobe_and_leaves_negative_left_unfilled(self):
        w = self.widget
        w.set_preview(decoded_preview([[0., 0., 1., 0., 0., -1., 0., 0., 0.]]))
        w.set_mode('wtva')
        image = self.image()
        positive, negative = self.point(.5, 1.75), self.point(.5, 4.75)
        self.assert_black(image, positive+QPointF(42., 0.))
        self.assert_paper(image, positive-QPointF(42., 0.))
        self.assert_paper(image, negative-QPointF(42., 0.))
        self.assert_paper(image, negative+QPointF(42., 0.))
        spacing = w.plot_rect().width()
        self.assert_curve(image, positive+QPointF(.75*.2*.85*spacing, 0.))
        self.assert_curve(image, negative-QPointF(.75*.2*.85*spacing, 0.))

    def test_wiggle_has_black_both_polarities_without_variable_area(self):
        w = self.widget
        w.set_preview(decoded_preview([[0., 0., 1., 0., 0., -1., 0., 0., 0.]]))
        w.set_mode('wiggle')
        image = self.image()
        spacing = w.plot_rect().width()
        for sample, direction in ((1.75, 1.), (4.75, -1.)):
            baseline = self.point(.5, sample)
            self.assert_paper(image, baseline+QPointF(42.*direction, 0.))
            self.assert_curve(image, baseline+QPointF(direction*.75*.2*.65*spacing, 0.))

    def test_zero_trace_and_finite_gap_do_not_gain_false_area_fill(self):
        w = self.widget
        w.set_preview(decoded_preview([np.zeros(11)]))
        w.set_mode('wtva')
        image = self.image()
        self.assert_paper(image, self.point(.5, 4.5)+QPointF(42., 0.))
        self.assert_paper(image, self.point(.5, 4.5)-QPointF(42., 0.))
        w.set_preview(decoded_preview([[0., 1., 1., 1., np.nan, np.nan, np.nan, 1., 1., 1., 0.]]))
        image = self.image()
        self.assert_black(image, self.point(.5, 2.5)+QPointF(42., 0.))
        self.assert_paper(image, self.point(.5, 5.)+QPointF(42., 0.))
        self.assert_black(image, self.point(.5, 8.5)+QPointF(42., 0.))

    def test_isolated_finite_sample_is_visible_without_bridging_gaps(self):
        w = self.widget
        w.set_preview(decoded_preview([[np.nan, 1., np.nan]]))
        w.set_mode('wtva')
        image = self.image()
        baseline = self.point(.5, 1.)
        self.assert_curve(image, baseline+QPointF(.2*.85*w.plot_rect().width(), 0.))
        self.assert_paper(image, baseline+QPointF(42., -25.))
        self.assert_paper(image, baseline+QPointF(42., 25.))

    def test_click_selects_trace_at_true_time_and_keeps_raw_timing_polarity(self):
        w = self.widget
        wave = self.base_wave()[:1001]
        p = decoded_preview([wave, -wave, wave*.3], t0=.321, dt=.001)
        before = [hashlib.sha256(a.tobytes()).hexdigest() for a in p.samples]
        timing = [(t.t0, t.dt) for t in p.traces]
        w.set_preview(p)
        w.set_view((.521, 1.121), (.25, 2.75))
        selected, cursor = [], []
        w.trace_selected.connect(selected.append)
        w.cursor.connect(cursor.append)
        position = self.point(1.5, 432)
        QTest.mouseClick(w, Qt.MouseButton.LeftButton, pos=QPoint(round(position.x()), round(position.y())))
        self.assertEqual(w.selected_trace, 1)
        self.assertEqual(selected, [1])
        self.assertEqual(w.sample_at(position), (1, 432))
        QTest.mouseClick(w, Qt.MouseButton.LeftButton, pos=QPoint(round(position.x()), round(position.y())))
        self.assertEqual(selected, [1])
        QTest.mouseClick(w, Qt.MouseButton.LeftButton, pos=QPoint(0, 0))
        self.assertEqual(selected, [1])
        for mode in ('wtva', 'wiggle', 'density'):
            w.set_mode(mode)
            self.image()
            self.assertEqual(w.sample_at(position), (1, 432))
            self.assertEqual(w.display_status['mode'], mode)
            self.assertEqual(w.display_status['render_algorithm'],
                             'signed-density-extrema-4' if mode == 'density' else 'trace-extrema-path-1')
        self.assertEqual(before, [hashlib.sha256(a.tobytes()).hexdigest() for a in p.samples])
        self.assertEqual(timing, [(t.t0, t.dt) for t in p.traces])
        self.assertTrue(all(not a.flags.writeable for a in p.samples))
        np.testing.assert_array_equal(p.samples[1], -wave)
        w.set_preview(decoded_preview([wave], uid='next-shot'))
        self.assertIsNone(w.selected_trace)


if __name__ == '__main__':
    unittest.main()
