"""Comparison denominators and clip controls are display coordinates only."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import numpy as np
from PySide6.QtCore import QPointF
from PySide6.QtGui import QFont, QPainter
from PySide6.QtTest import QSignalSpy
from PySide6.QtWidgets import QApplication

from segd_imager.io.segd.reader import Preview, Trace
from segd_imager.render.region_spectrum import RegionSelection
from segd_imager.render.traceplot import trace_segments
from segd_imager.ui.waveform import Waveform, _clip_wiggle_path, _positive_area


def preview(values, uid='comparison-shot', t0=.1375, dt=.001):
    arrays = [np.array(a, dtype=np.float64, copy=True) for a in values]
    for a in arrays:
        a.setflags(write=False)
    traces = [Trace(number=100+7*j, channel_set=1, channel_type=1,
                    data_offset=0, nsamples=len(a), dt=dt, t0=t0, edit_code=0)
              for j, a in enumerate(arrays)]
    return Preview(uid, traces, arrays, len(arrays), False)


def hashes(arrays):
    return [hashlib.sha256(a.tobytes()).hexdigest() for a in arrays]


class WiggleClipGeometryTests(unittest.TestCase):
    def test_asymmetric_clip_preserves_stroke_and_fill_zero_crossings(self):
        times = np.array([.1375, .1395])
        probe = np.linspace(*times, 101)
        center = 150.
        for pair in ((-1., 3.), (3., -1.), (1., -3.), (-3., 1.)):
            left, right = pair
            crossing = times[0] + (times[1] - times[0]) * (-left / (right - left))
            source = np.array(pair)
            for limit in (.25, 1.5, 5.):
                with self.subTest(pair=pair, clip=limit):
                    clipped, ys = _clip_wiggle_path(source, times, limit)
                    np.testing.assert_allclose(
                        np.interp(probe, ys, clipped),
                        np.clip(np.interp(probe, times, source), -limit, limit),
                        atol=4e-13,
                    )
                    area = _positive_area(center + 4. * clipped, ys, center, clipped)
                    vertices = area[1:-1]
                    np.testing.assert_allclose(vertices[vertices[:, 0] == center, 1],
                                               [crossing], rtol=0, atol=2e-16)
                    np.testing.assert_array_equal(source, pair)

    def test_variable_area_keeps_fractional_sample_times_and_ignores_gap(self):
        source = np.array([3., -1., np.nan, -3., 1., 1.])
        t0, dt = .1375, .002
        segments = trace_segments(source, t0, dt, (t0, t0 + 5 * dt), 100)
        self.assertEqual(len(segments), 2)
        expected = ((t0, t0 + dt, t0 + .75 * dt),
                    (t0 + 3 * dt, t0 + 5 * dt, t0 + 3.75 * dt))
        for (indices, values), (first, last, crossing) in zip(segments, expected):
            clipped, ys = _clip_wiggle_path(values, t0 + indices * dt, 1.5)
            self.assertAlmostEqual(ys[0], first)
            self.assertAlmostEqual(ys[-1], last)
            area = _positive_area(clipped, ys, 0., clipped)
            np.testing.assert_allclose(area[1:-1][area[1:-1, 0] == 0., 1],
                                       [crossing], rtol=0, atol=2e-16)
        negative = np.array([-4., -1.])
        times = np.array([t0, t0 + dt])
        clipped, ys = _clip_wiggle_path(negative, times, 1.5)
        self.assertIsNone(_positive_area(clipped, ys, 0., clipped))


class WaveformComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.w = Waveform()
        self.w.resize(900, 600)
        self.w.set_center_dc(False)
        self.w.show()
        self.app.processEvents()

    def tearDown(self):
        self.w.close()
        self.app.processEvents()

    def wave(self):
        t = np.arange(2400)*.001
        return np.sin(2*np.pi*45*t)+.2*np.sin(2*np.pi*3*t)

    def image(self):
        self.app.processEvents()
        return self.w.grab().toImage()

    def point(self, trace_coordinate, sample_index):
        w, r = self.w, self.w.plot_rect()
        time = w.preview.traces[0].t0+sample_index*w.preview.traces[0].dt
        return QPointF(r.left()+(trace_coordinate-w.trace_window[0]) /
                       (w.trace_window[1]-w.trace_window[0])*r.width(),
                       r.top()+(time-w.window[0])/(w.window[1]-w.window[0])*r.height())

    def rgb(self, image, point):
        ratio = image.width()/self.w.width()
        c = image.pixelColor(round(point.x()*ratio), round(point.y()*ratio))
        return np.array([c.red(), c.green(), c.blue()])

    def assert_curve(self, image, point):
        pixel = 1. / image.devicePixelRatio()
        colors = [self.rgb(image, point+QPointF(dx, dy))
                  for dx in (-pixel, 0., pixel) for dy in (-pixel, 0., pixel)]
        # A .75 px stroke can straddle columns; pale rulers are still >210.
        self.assertTrue(any(c.max() < 195 and np.ptp(c) < 25 for c in colors),
                        f'Expected neutral curve near ({point.x():.2f}, {point.y():.2f})')

    def test_wtva_reuses_frame_for_inspection_and_redraws_after_data_view_changes(self):
        w = self.w
        source = preview([self.wave(), self.wave() * .4])
        w.set_preview(source)
        w.set_mode('wtva')
        initial = w.grab().toImage()
        with patch.object(w, '_paint_frame', wraps=w._paint_frame) as render:
            w.set_selected_trace(0)
            w.set_region(RegionSelection(.35, .85, 1, 2))
            marked = w.grab().toImage()
            self.assertNotEqual(marked, initial)
            render.assert_not_called()
            w.set_gain(.5)
            scaled = w.grab().toImage()
            self.assertNotEqual(scaled, marked)
            self.assertEqual(render.call_count, 1)
            w.zoom(.8, both_axes=True)
            w.grab()
            self.assertEqual(render.call_count, 2)
        self.assertIs(w.preview, source)
        self.assertTrue(all(not values.flags.writeable for values in source.samples))

    def test_clip_validation_is_atomic_and_schema_matches_public_limits(self):
        w = self.w
        w.set_preview(preview([self.wave()]))
        self.assertEqual(w.clip, 1.5)
        before = deepcopy(w.display_status)
        signals = QSignalSpy(w.display_changed)
        for bad in (0., -.1, .0999, 10.0001, np.nan, np.inf, -np.inf,
                    None, True, np.bool_(False), [], 'not-a-number'):
            with self.subTest(value=repr(bad)):
                with self.assertRaises(ValueError):
                    w.set_clip(bad)
                self.assertEqual(w.clip, 1.5)
                self.assertEqual(w.display_status, before)
        self.assertEqual(signals.count(), 0)
        for value in (.1, 10., 1.5):
            w.set_clip(value)
            self.assertEqual(w.clip, value)
            self.assertEqual(w.display_status['clip'], value)
        self.assertEqual(signals.count(), 3)
        w.set_clip(1.5)
        self.assertEqual(signals.count(), 3)
        schema_path = Path(__file__).resolve().parents[1]/'src/segd_imager/render/qc_render_schema.json'
        schema = json.loads(schema_path.read_text(encoding='utf-8'))
        clip = schema['parameters']['display_clip']
        self.assertEqual((clip['default'], clip['minimum'], clip['maximum']), (1.5, .1, 10))

    def test_invalid_override_and_per_trace_conflict_leave_state_unchanged(self):
        w = self.w
        w.set_preview(preview([self.wave(), self.wave()*.01]))
        initial = (w.scale, list(w.trace_scales), deepcopy(w.display_status))
        signals = QSignalSpy(w.display_changed)
        for bad in (0., -1., np.nan, np.inf, -np.inf, True, np.bool_(False), [], 'x'):
            with self.subTest(value=repr(bad)):
                with self.assertRaises(ValueError):
                    w.set_scale_override(bad)
        for bad_provenance in ([], 'x', {'bad': np.nan}, {'bad': object()}):
            with self.subTest(provenance=repr(bad_provenance)):
                with self.assertRaises(ValueError):
                    w.set_scale_override(2., bad_provenance)
        self.assertEqual((w.scale, w.trace_scales, w.display_status), initial)
        self.assertEqual(signals.count(), 0)
        w.set_per_trace(True)
        per_trace_scales = list(w.trace_scales)
        self.assertGreater(per_trace_scales[0]/per_trace_scales[1], 99.)
        with self.assertRaises(ValueError):
            w.set_scale_override(2.)
        self.assertTrue(w.per_trace)
        self.assertEqual(w.trace_scales, per_trace_scales)
        w.set_per_trace(False)
        w.set_scale_override(2.)
        with self.assertRaises(ValueError):
            w.set_per_trace(True)
        self.assertFalse(w.per_trace)
        self.assertEqual(w.scale, 2.)
        self.assertEqual(w.trace_scales, [2., 2.])

    def test_override_gain_and_clip_do_not_recompute_band_or_change_axis_samples(self):
        w = self.w
        p = preview([self.wave(), -self.wave()*.2], t0=.0235)
        w.set_preview(p)
        w.set_band(True, (10., 15., 180., 240.))
        w.set_reference_locked(True)
        w.set_view((.4235, 1.0735), (.2, 1.8))
        native, native_scales = w.native_scale, list(w.trace_scales)
        internal = {k: deepcopy(w.display_status[k]) for k in
                    ('amplitude_scope', 'reference_scale', 'reference_record_uid',
                     'reference_page', 'reference_context', 'reference_unit')}
        raw_hashes, band_hashes = hashes(p.samples), hashes(w.display_samples)
        band_ids, centers = [id(a) for a in w.display_samples], list(w.centers)
        time_axis = [(t.t0, t.dt, t.nsamples) for t in p.traces]
        viewport = w.viewport_report()
        cursor_point = self.point(1.5, 512)
        self.assertEqual(w.sample_at(cursor_point), (1, 512))
        spy = QSignalSpy(w.display_changed)
        evidence = {'record_uid': 'external-raw', 'statistic': 'P98', 'value_unit': 'uncalibrated_decode'}
        with patch.object(w, '_refresh_scale', side_effect=AssertionError('scale refresh is DSP here')), \
             patch('segd_imager.ui.waveform.bandpass_display', side_effect=AssertionError('band repeated')), \
             patch('numpy.fft.rfft', side_effect=AssertionError('FFT repeated')):
            w.set_scale_override(native*3, evidence)
            self.assertEqual(w.scale, native*3)
            self.assertEqual(w.trace_scales, [native*3, native*3])
            self.assertEqual(w.display_status['comparison_reference'], {'value': native*3, 'provenance': evidence})
            w.set_gain(.5)
            w.set_clip(.7)
            for mode in ('wtva', 'wiggle', 'density'):
                w.set_mode(mode)
                self.image()
                self.assertEqual(w.sample_at(cursor_point), (1, 512))
            w.set_scale_override(None)
        self.assertEqual(spy.count(), 7)
        self.assertEqual(w.native_scale, native)
        self.assertEqual(w.scale, native)
        self.assertEqual(w.trace_scales, native_scales)
        self.assertIsNone(w.display_status['comparison_reference'])
        self.assertTrue(w.native_scale_usable)
        self.assertEqual(w.display_status['native_reference_scale'], native)
        self.assertEqual(w.display_status['effective_display_scale'], native)
        self.assertEqual({k: w.display_status[k] for k in internal}, internal)
        self.assertIs(w.preview, p)
        self.assertEqual([id(a) for a in w.display_samples], band_ids)
        self.assertEqual(hashes(p.samples), raw_hashes)
        self.assertEqual(hashes(w.display_samples), band_hashes)
        self.assertEqual(w.centers, centers)
        self.assertEqual(w.viewport_report(), viewport)
        self.assertEqual([(t.t0, t.dt, t.nsamples) for t in p.traces], time_axis)
        self.assertTrue(all(not a.flags.writeable for a in p.samples+w.display_samples))
        np.testing.assert_allclose(w.display_samples[1], -.2*w.display_samples[0], rtol=1e-12, atol=1e-14)

    def test_override_evidence_is_copied_and_equal_reapplication_has_no_signal(self):
        w = self.w
        w.set_preview(preview([self.wave()]))
        evidence = {'record_uid': 'source-A', 'page': {'trace_start': 0, 'trace_count': 48}}
        expected = deepcopy(evidence)
        signals = QSignalSpy(w.display_changed)
        w.set_scale_override(9., evidence)
        evidence['page']['trace_count'] = 1
        self.assertEqual(w.display_status['comparison_reference']['provenance'], expected)
        w.display_status['comparison_reference']['provenance']['page']['trace_count'] = 2
        w.set_scale_override(9., deepcopy(expected))
        self.assertEqual(signals.count(), 1)
        # A changed reference identity is observable even if its denominator is equal.
        replacement = {'record_uid': 'source-B'}
        w.set_scale_override(9., replacement)
        self.assertEqual(signals.count(), 2)
        self.assertEqual(w.display_status['comparison_reference']['provenance'], replacement)
        w.set_scale_override(None)
        w.set_scale_override(None)
        self.assertEqual(signals.count(), 3)

    def test_refresh_preserves_override_but_recomputes_own_native_reference(self):
        w = self.w
        a = self.wave()
        w.set_preview(preview([a], uid='strong'))
        first_native = w.native_scale
        w.set_scale_override(first_native*4, {'record_uid': 'external'})
        w.set_preview(preview([a*.1], uid='weak'))
        self.assertAlmostEqual(w.native_scale, first_native*.1)
        self.assertEqual(w.scale, first_native*4)
        self.assertAlmostEqual(w.display_status['reference_scale'], first_native*.1)
        self.assertEqual(w.display_status['comparison_reference']['provenance']['record_uid'], 'external')
        w.set_scale_override(None)
        self.assertAlmostEqual(w.scale, first_native*.1)
        self.assertEqual(w.trace_scales, [w.native_scale])

    def test_native_reference_validity_distinguishes_fallback_and_retained_lock(self):
        w = self.w
        for values in (np.zeros(2400), np.full(2400, np.nan)):
            w.set_preview(preview([values]))
            self.assertEqual(w.native_scale, 1.)
            self.assertFalse(w.native_scale_usable)
            self.assertFalse(w.display_status['native_scale_usable'])
            w.set_scale_override(3., {'record_uid': 'other-panel'})
            self.assertFalse(w.native_scale_usable)
            self.assertEqual(w.native_scale, 1.)
            self.assertEqual(w.scale, 3.)
            w.set_scale_override(None)
        w.set_reference_locked(True)
        self.assertFalse(w.native_scale_usable)
        self.assertIsNone(w.reference_scale)
        w.set_preview(preview([self.wave()], uid='valid-reference'))
        valid = w.native_scale
        self.assertTrue(w.native_scale_usable)
        w.set_scale_override(valid*2)
        w.set_preview(preview([np.zeros(2400)], uid='zero-next-shot'))
        self.assertEqual(w.native_scale, valid)
        self.assertEqual(w.scale, valid*2)
        self.assertTrue(w.native_scale_usable)
        self.assertTrue(w.display_status['native_scale_usable'])
        self.assertEqual(w.display_status['reference_record_uid'], 'valid-reference')

    def test_wtva_and_wiggle_clip_bound_actual_positive_and_negative_excursions(self):
        w = self.w
        a = np.zeros(100)
        a[20:46], a[60:86] = 1., -1.
        w.set_preview(preview([np.zeros(100), np.zeros(100), a,
                               np.zeros(100), np.zeros(100), np.zeros(100)]))
        w.set_gain(2.)
        spacing = w.plot_rect().width()/6
        for mode, excursion in (('wtva', .85), ('wiggle', .65)):
            w.set_mode(mode)
            # The established default remains +/-1.5 reference units.
            w.set_clip(1.5)
            image = self.image()
            for sample, sign in ((27., 1.), (72., -1.)):
                self.assert_curve(image, self.point(2.5, sample)+QPointF(sign*1.5*spacing*excursion, 0.))
            for clip in (.25, .8):
                with self.subTest(mode=mode, clip=clip):
                    w.set_clip(clip)
                    image = self.image()
                    for sample, sign in ((27., 1.), (72., -1.)):
                        endpoint = self.point(2.5, sample)+QPointF(sign*clip*spacing*excursion, 0.)
                        self.assert_curve(image, endpoint)
                        outside = endpoint+QPointF(sign*12., 0.)
                        self.assertGreater(self.rgb(image, outside).min(), 210)
                    interior = self.point(2.5, 27.)+QPointF(clip*spacing*excursion*.5, 0.)
                    if mode == 'wtva':
                        self.assertLess(self.rgb(image, interior).max(), 80)
                    else:
                        self.assertGreater(self.rgb(image, interior).min(), 210)

    def test_density_clip_uses_same_reference_units_for_both_polarities(self):
        w = self.w
        w.set_preview(preview([np.ones(100), -np.ones(100)]))
        w.set_mode('density')
        self.assertEqual(w.display_status['render_algorithm'], 'signed-density-extrema-4')
        w._refresh_scale()
        self.assertEqual(w.display_status['render_algorithm'], 'signed-density-extrema-4')
        self.assertEqual(w.native_scale, 1.)
        for clip in (1.5, 1., 2.):
            w.set_clip(clip)
            image = self.image()
            for coordinate, color in ((.5, np.array([35., 87., 133.])),
                                      (1.5, np.array([169., 53., 49.]))):
                strength = min(1., 1./clip)
                expected = 255*(1-strength)+color*strength
                np.testing.assert_allclose(self.rgb(image, self.point(coordinate, 45.5)), expected, atol=2)

    def test_footer_uses_readable_short_text_only_when_full_caption_does_not_fit(self):
        w = self.w
        w.setFont(QFont('Segoe UI', 10))
        w.set_preview(preview([np.sin(np.arange(100)*.1)]))
        painted_footers = []

        class RecordingPainter(QPainter):
            def drawText(self, *args):
                if len(args) == 3 and hasattr(args[0], 'top') and args[0].top() == w.height()-24:
                    painted_footers.append((args[2], self.fontMetrics().horizontalAdvance(args[2]), args[0].width()))
                return super().drawText(*args)

        for mode, detail in (('wtva', 'WT / VA · pozitif sağa ve siyah dolgu'),
                             ('wiggle', 'Wiggle · pozitif sağa'),
                             ('density', 'kırmızı (−) / mavi (+) · 0 merkez')):
            w.set_mode(mode)
            full_text = 'İz numarası · eşit sıra aralığı, mesafe değildir · '+detail
            short_text = 'İz sırası · mesafe değildir'
            # Adapt to the OS font/DPI while keeping exactly 40 px spare.
            for narrow, width in ((True, w.fontMetrics().horizontalAdvance(short_text)+124),
                                  (False, w.fontMetrics().horizontalAdvance(full_text)+124)):
                with self.subTest(mode=mode, narrow=narrow):
                    w.resize(width, 600)
                    painted_footers.clear()
                    with patch('segd_imager.ui.waveform.QPainter', RecordingPainter):
                        self.image()
                    self.assertTrue(painted_footers)
                    text, measured_width, available_width = painted_footers[-1]
                    self.assertEqual(text, short_text if narrow else full_text)
                    self.assertLessEqual(measured_width, available_width)


if __name__ == '__main__':
    unittest.main()
