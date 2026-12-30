"""Scientific equivalence and bounded render-reuse contracts, without timing asserts."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import gc
from math import ceil
import hashlib
from threading import Event
import unittest
from unittest.mock import patch

import numpy as np
from PySide6.QtGui import QFont, QImage, QPainter
from PySide6.QtWidgets import QApplication

from segd_imager.io.segd.reader import Trace
from segd_imager.render.display import density_column
from segd_imager.render.gain import GainParameters, compute_display_gain
from segd_imager.render.traceplot import trace_segments
from segd_imager.ui.app import configure_app
from segd_imager.ui.overview_frame import capture_viewport, prepare_overview_frame, prepare_viewport_frame
from segd_imager.ui.waveform import Waveform, _trace_polygon, _DisplayCache
from tests.test_qc_render import decoded_preview


class RenderSpeedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        configure_app(cls.app)

    @staticmethod
    def _direct_frame(w):
        dpr = w.devicePixelRatioF()
        image = QImage(ceil(w.width() * dpr), ceil(w.height() * dpr), QImage.Format.Format_RGB32)
        image.setDevicePixelRatio(dpr)
        image.setDotsPerMeterX(round(w.logicalDpiX() / .0254))
        image.setDotsPerMeterY(round(w.logicalDpiY() / .0254))
        painter = QPainter(image)
        painter.setFont(QFont(w.font()))
        try:
            w._paint_frame(painter)
        finally:
            painter.end()
        return image

    def test_density_preserves_both_signed_extrema_in_temporal_order_and_gaps(self):
        a = np.array([0., 3., -9., 0., 0., -7., 2., 0.])
        before = a.tobytes()
        np.testing.assert_array_equal(density_column(a, 0., 1., (-.5, 7.5), 4), [3., -9., -7., 2.])
        np.testing.assert_array_equal(density_column(-a, 0., 1., (-.5, 7.5), 4), [-3., 9., 7., -2.])
        np.testing.assert_array_equal(density_column(a.reshape(2, 4)[:, ::-1].ravel(), 0., 1., (-.5, 7.5), 4),
                                      [-9., 3., 2., -7.])
        gap = a.copy(); gap[1] = np.nan
        shown = density_column(gap, 0., 1., (-.5, 7.5), 4)
        self.assertTrue(np.isnan(shown[:2]).all())
        np.testing.assert_array_equal(shown[2:], [-7., 2.])
        masked = np.ma.array(a, mask=[False, True, False, False, False, False, False, False])
        self.assertTrue(np.isnan(density_column(masked, 0., 1., (-.5, 7.5), 4)[:2]).all())
        self.assertEqual(a.tobytes(), before)

    def test_masked_payload_is_not_a_dc_p98_or_wiggle_sample(self):
        w = Waveform()
        self.addCleanup(w.close)
        w.set_center_dc(True)
        preview = decoded_preview([[0., 0., 3e8, 0., 1.]])
        raw = preview.samples[0]
        preview.samples[0] = np.ma.array(raw, mask=[0, 0, 1, 0, 0])
        w.set_preview(preview)
        self.assertEqual(w.centers, [.25])
        self.assertAlmostEqual(w.scale, .72)
        self.assertFalse(w.display_samples[0].flags.writeable)
        np.testing.assert_array_equal(w.display_samples[0], [0., 0., np.nan, 0., 1.])
        segments = trace_segments(preview.samples[0], 0., .001, (0., .004), 50)
        self.assertEqual([indices.tolist() for indices, _ in segments], [[0, 1], [3, 4]])
        np.testing.assert_array_equal(preview.samples[0].mask, [False, False, True, False, False])
        self.assertEqual(raw[2], 3e8)
        self.assertFalse(raw.flags.writeable)
        plain = decoded_preview([raw])
        w.set_preview(plain)
        self.assertIs(w.display_samples[0], plain.samples[0])

    def test_gain_clip_reference_count_is_explicitly_before_amplitude_slider(self):
        w = Waveform()
        self.addCleanup(w.close)
        w.set_preview(decoded_preview([np.sin(np.arange(2000) * .43)]))
        w.set_gain_state(GainParameters(agc_mode='rms'))
        levels = np.abs(w.render_amplitudes(0))
        baseline = np.count_nonzero(levels > w.clip)
        self.assertGreater(np.count_nonzero(10 * levels > w.clip), baseline)
        with patch.object(w, '_refresh_gain', side_effect=AssertionError('Unexpected gain recomputation')):
            w.set_display_amplitude(10.)
        metadata = w.display_status['gain_settings']
        self.assertEqual(metadata['display_clipped_samples'], baseline)
        self.assertEqual(metadata['display_clipped_samples_amplitude_factor'], 1.)
        self.assertEqual(metadata['display_clipped_samples_scope'], 'loaded_native_after_gain_before_display_amplitude')
        self.assertEqual(w.display_status['display_amplitude_factor'], 10.)

    def test_density_short_spikes_and_final_endpoint_survive_general_view(self):
        a = np.zeros(10000)
        a[77], a[78], a[-1] = 12., -21., -35.
        for height in (128, 255, 512):
            view = density_column(a, 0., .001, (0., 9.999), height)
            self.assertEqual(view.max(), 12.)
            self.assertEqual(view.min(), -35.)
            self.assertIn(-21., view)
        for t0, dt in ((.123456, .0007), (.1375, .002), (.35371298, .001)):
            view = density_column(a, t0, dt, (t0, t0 + 9999 * dt), 255)
            self.assertEqual(view.min(), -35.)

    def test_expired_previews_release_borrowed_cache_values_and_budget(self):
        cache = _DisplayCache(100)
        preview = decoded_preview([np.arange(100.)])
        cache.put(preview, 'native', preview.samples, 0)
        cache.put(preview, 'other', np.arange(5.), 40)
        self.assertEqual(cache.bytes, 40)
        del preview
        gc.collect()
        self.assertEqual(cache.bytes, 0)
        self.assertEqual(len(cache.entries), 0)

    def test_polygon_storage_is_owned_and_preserves_all_coordinates(self):
        for count in (0, 1, 2, 4096):
            source = np.column_stack((np.arange(count) * .17, -np.arange(count) * .31)).astype('<f8')
            polygon = _trace_polygon(count, source.tobytes())
            self.assertEqual(polygon.size(), count)
            if count:
                source[:] = 0.
                self.assertAlmostEqual(polygon[-1].x(), (count - 1) * .17)
                self.assertAlmostEqual(polygon[-1].y(), -(count - 1) * .31)
        with self.assertRaises(ValueError):
            _trace_polygon(3, bytes(16))

    def test_worker_image_matches_direct_renderer_in_all_modes_and_gain_states(self):
        w = Waveform(); self.addCleanup(w.close); w.resize(720, 450)
        t = np.arange(4096) * .001
        a = np.sin(2 * np.pi * 37 * t); a[700:703] = np.nan
        preview = decoded_preview([a, -a, np.zeros(len(a))], t0=.1375, dt=.001)
        w.set_preview(preview); w.reset_view()
        w.set_display_amplitude(.5)
        digest = hashlib.sha256(b''.join(a.tobytes() for a in preview.samples)).hexdigest()
        with ThreadPoolExecutor(max_workers=1) as pool:
            for parameters in (GainParameters(), GainParameters(agc_mode='rms'),
                               GainParameters(curve_mode='exponential_db', rate_db_per_second=2.)):
                w.set_gain_parameters(parameters)
                for mode in ('wtva', 'wiggle', 'density'):
                    w.set_mode(mode)
                    native = w.prepared_native(preview, w._native_settings())
                    frame = pool.submit(prepare_overview_frame, preview, native, w._native_settings(),
                                        w._gain_cache if w.gain_active else None,
                                        (w.scale, w.native_scale_usable), w.render_recipe()).result()
                    self.assertEqual(frame[0], w.render_key())
                    self.assertEqual(frame[1], self._direct_frame(w), (mode, parameters))
        self.assertEqual(digest, hashlib.sha256(b''.join(a.tobytes() for a in preview.samples)).hexdigest())

    def test_worker_viewport_matches_captured_zoom_pan_lines_and_sampling(self):
        w = Waveform()
        self.addCleanup(w.close)
        w.resize(720, 450)
        t = np.arange(4096) * .001
        a = np.sin(2 * np.pi * 37 * t)
        a[700:703] = np.nan
        preview = decoded_preview([a, -a, 2*a, np.zeros(len(a))], t0=.1375, dt=.001)
        preview = replace(preview, traces=[replace(trace, receiver_line=40 + j//2, receiver_station=100+j)
                                           for j, trace in enumerate(preview.traces)])
        with ThreadPoolExecutor(max_workers=1) as pool:
            for mode in ('wtva', 'wiggle', 'density'):
                w.set_preview(preview)
                w.set_mode(mode)
                w.set_band(True, (12., 18., 50., 60.))
                w.set_gain_parameters(GainParameters(agc_mode='rms'))
                w.set_clip(.6)
                w.set_view(time_window=(.45023, 1.20053), trace_window=(.31, 3.29))
                snapshot = capture_viewport(w)
                expected_key, expected_image = w.render_key(), self._direct_frame(w)

                w.reset_view()
                w.set_clip(1.2)
                w.set_preview(decoded_preview([np.zeros(2048)], uid='other-shot'))
                key, image = pool.submit(prepare_viewport_frame, snapshot).result()
                self.assertIs(snapshot.preview, preview)
                self.assertNotEqual(key, w.render_key())
                self.assertEqual(key, expected_key)
                self.assertEqual(image, expected_image, mode)

    def test_worker_viewport_skips_empty_and_honors_cancellation_before_paint(self):
        w = Waveform()
        self.addCleanup(w.close)
        self.assertIsNone(capture_viewport(w))
        w.set_preview(decoded_preview([np.arange(100.)]))
        snapshot = capture_viewport(w)
        cancel = Event()
        cancel.set()
        with patch.object(type(snapshot), '_paint_frame', side_effect=AssertionError('Unexpected render')):
            with self.assertRaises(InterruptedError):
                prepare_viewport_frame(snapshot, cancel=cancel)

    def test_paths_reuse_fixed_gain_clip_and_mode_but_recompute_changed_time(self):
        w = Waveform(); self.addCleanup(w.close); w.resize(720, 450)
        w.set_preview(decoded_preview([np.sin(np.arange(6000) * .13)])); w.reset_view()
        w.show(); self.app.processEvents(); w.grab()
        from segd_imager.ui.waveform import trace_segments
        with patch('segd_imager.ui.waveform.trace_segments', wraps=trace_segments) as paths:
            w.set_gain(2.); w.grab()
            w.set_clip(.7); w.grab()
            w.set_display_amplitude(2.); w.grab()
            w.set_mode('wiggle'); w.grab()
            self.assertEqual(paths.call_count, 0)
            w.set_view(time_window=(w.extent[0] + .5, w.extent[1] - .5)); w.grab()
            self.assertGreater(paths.call_count, 0)
        self.assertLessEqual(w._path_cache.bytes, w._path_cache.byte_limit)

    def test_display_amplitude_scales_all_modes_at_fixed_clip_and_reuses_density_extrema(self):
        w = Waveform()
        self.addCleanup(w.close)
        w.resize(720, 450)
        samples = np.sin(np.arange(6000) * .13)
        w.set_preview(decoded_preview([samples, -samples]))
        w.show()
        self.app.processEvents()
        for mode in ('wtva', 'wiggle', 'density'):
            with self.subTest(mode=mode):
                w.set_mode(mode)
                w.set_display_amplitude(1.)
                w.set_gain(2.)
                expected = w.grab().toImage()
                w.set_gain(1.)
                before = w.grab().toImage()
                with patch('segd_imager.ui.waveform.density_column', side_effect=AssertionError('Extrema recomputed')):
                    w.set_display_amplitude(2.)
                    shown = w.grab().toImage()
                self.assertEqual(w.gain, 1.)
                self.assertEqual(w.clip, 1.5)
                self.assertNotEqual(shown, before)
                self.assertEqual(shown, expected)

    def test_gain_mixed_native_grids_equal_independent_trace_results(self):
        arrays, traces = [], []
        for j, (n, dt, t0) in enumerate(((257, .001, .15), (333, .002, .7), (257, .001, .15)) * 3):
            arrays.append(np.sin(np.arange(n) * .13) * (j + 1))
            traces.append(Trace(j + 1, 1, 1, 0, n, dt, t0, 0))
        for p in (GainParameters(agc_mode='rms'), GainParameters(agc_mode='mean_abs'),
                  GainParameters(curve_mode='power', power_exponent=1.3)):
            together = compute_display_gain(arrays, traces, [0.] * len(traces), 1., p)
            for j, (a, t) in enumerate(zip(arrays, traces)):
                alone = compute_display_gain([a], [t], [0.], 1., p)
                np.testing.assert_array_equal(together.multipliers[j], alone.multipliers[0])
                self.assertEqual(together.report['per_trace'][j]['coefficient_sha256'],
                                 alone.report['per_trace'][0]['coefficient_sha256'])
