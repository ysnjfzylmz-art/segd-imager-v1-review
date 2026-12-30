"""Bounded multi-trace execution must produce the same samples and images."""
from dataclasses import replace
from threading import Event
import unittest
from unittest.mock import patch

import numpy as np
from PySide6.QtWidgets import QApplication

from segd_imager.render.field_filter import FieldFilter, filter_preview
from segd_imager.render.gain import GainParameters, compute_display_gain
from segd_imager.render.trace_identity import native_blocks
from segd_imager.ui.app import configure_app
from segd_imager.ui.overview_frame import capture_viewport, prepare_viewport_frame
from segd_imager.ui.waveform import Waveform, automatic_drawing
from tests.test_comparison_ui import MainViewFixtureCase
from tests.test_qc_render import decoded_preview


def single_rows(traces, samples):
    return ((i, i + 1) for i in range(len(samples)))


class WideShotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        configure_app(cls.app)

    def setUp(self):
        values = np.random.default_rng(67).standard_normal((70, 513))
        values[0] = 0.
        values[34, 100:104] = np.nan
        values[35, 200] = np.inf
        self.preview = decoded_preview(values, dt=.002)

    def test_native_block_limits_and_boundaries(self):
        p = self.preview
        self.assertEqual(list(native_blocks(p.traces, p.samples)), [(0, 32), (32, 64), (64, 70)])
        for field, value in [('channel_set', 7), ('scan_type', 3), ('channel_type', 5),
                             ('t0', .1), ('dt', .004), ('timing_known', False)]:
            traces = list(p.traces)
            traces[4] = replace(traces[4], **{field: value})
            self.assertEqual(list(native_blocks(traces, p.samples))[:2], [(0, 4), (4, 5)])
        self.assertEqual(next(native_blocks(p.traces, [np.zeros(65536)] * 70)), (0, 2))

    def test_sos_values_flags_and_chain_match_each_trace(self):
        p = self.preview
        p.traces[-2] = replace(p.traces[-2], dt=.01)
        p.traces[-1] = replace(p.traces[-1], timing_known=False)
        p.samples[36] = np.ma.masked_array(p.samples[36], mask=np.arange(513) == 311)
        band = FieldFilter('bandpass', (10., 80.), order=4)
        notch = FieldFilter('notch', (50.,), q=20.)
        for recipe in (band, notch, (band, notch)):
            with patch('segd_imager.render.field_filter.native_blocks', single_rows):
                expected = filter_preview(p, recipe)
            actual = filter_preview(p, recipe)
            self.assertEqual(actual.status, expected.status)
            for got, ref in zip(actual.traces, expected.traces, strict=True):
                self.assertEqual(got.values.tobytes(), ref.values.tobytes())
                self.assertEqual(got.flags.tobytes(), ref.flags.tobytes())
                self.assertFalse(got.values.flags.writeable or got.flags.flags.writeable)
        event = Event()
        event.set()
        with self.assertRaises(InterruptedError):
            filter_preview(p, band, cancel=event)

    def test_agc_preserves_per_trace_hash_statistics_and_boundaries(self):
        p = self.preview
        for method in ('rms', 'mean_abs'):
            for window in (1., 200., 10000.):
                args = (p.samples, p.traces, [0.] * 70, 2.,
                        GainParameters(agc_mode=method, agc_window_ms=window))
                with patch('segd_imager.render.gain.native_blocks', single_rows):
                    expected = compute_display_gain(*args)
                actual = compute_display_gain(*args)
                self.assertEqual(actual.report, expected.report)
                for gain, ref in zip(actual.multipliers, expected.multipliers, strict=True):
                    self.assertFalse(gain.flags.writeable)
                    self.assertEqual(gain.tobytes(), ref.tobytes())

    def test_pan_reuses_geometry_and_never_changes_pixels(self):
        w = Waveform()
        self.addCleanup(w.close)
        w.resize(900, 530)
        w.set_preview(self.preview)
        w.reset_view()
        w.set_mode('wtva')
        w.set_gain_parameters(GainParameters(agc_mode='rms'))
        cache = w._worker_geometry
        for left, factor in ((0., 1.), (3.25, 1.), (3.25, 3.), (5., .15)):
            w.set_view(trace_window=(left, left + 54.))
            w.set_display_amplitude(factor)
            ref = prepare_viewport_frame(capture_viewport(w))
            state = capture_viewport(w)
            state._geometry_cache = cache
            self.assertEqual(prepare_viewport_frame(state), ref)
            with patch('segd_imager.ui.waveform._clip_wiggle_path', side_effect=AssertionError):
                self.assertEqual(prepare_viewport_frame(state), ref)
            self.assertLessEqual(cache.bytes, cache.byte_limit)
        w.set_preview(decoded_preview([[1., -1., 2.]]))
        self.assertIsNot(w._worker_geometry, cache)

    def test_auto_uses_physical_pixels(self):
        self.assertEqual(automatic_drawing(1084, 1., 501), 'density')
        self.assertEqual(automatic_drawing(1084, 1., 500), 'wiggle')
        self.assertEqual(automatic_drawing(1084, 1.5, 300), 'wtva')


class WideWindowTests(MainViewFixtureCase):
    def test_manual_override_and_auto_zoom(self):
        w = self.window
        wave = w.waveform
        w._all_traces_on_load = True
        w.set_display_preset('raw')
        self.add_records(channels=12)
        wave.set_preview(decoded_preview([np.arange(13.)] * 2200))
        w.display_mode.setCurrentIndex(w.display_mode.findData('auto'))
        width = wave.plot_rect().width() * wave.devicePixelRatioF()
        for pitch, mode in ((1.5, 'density'), (3., 'wiggle'), (6., 'wtva')):
            wave.set_view(trace_window=(0., width / pitch))
            self.assertEqual(wave.mode, mode)
            self.assertEqual(w.display_mode.currentData(), 'auto')
        w.display_mode.setCurrentIndex(w.display_mode.findData('wiggle'))
        wave.reset_view()
        self.assertEqual(wave.mode, 'wiggle')

    def test_lookahead_skips_hidden_and_respects_memory(self):
        w = self.window
        w._all_traces_on_load = True
        w.set_display_preset('raw')
        self.add_records(channels=3, count=5)
        w.table.setCurrentCell(1, 0)
        self.wait_idle()
        w._prefetch_timer.stop()
        w.table.setRowHidden(2, True)
        w._preview_cache.clear()
        w._preview_cache_bytes = 0
        w._prefetch_attempted.clear()
        with patch('segd_imager.ui.app._available_memory', return_value=128 * 1024**2):
            w.prefetch_neighbor()
            self.assertIsNone(w._prefetch)
        with patch('segd_imager.ui.app._available_memory', return_value=6 * 1024**3):
            for _ in range(2):
                w.prefetch_neighbor()
                self.wait_idle()
                w._prefetch_timer.stop()
        self.assertEqual([k[0] for k in w._preview_cache], [w.entries[i].uid for i in (3, 4)])
        self.assertEqual(w.table.currentRow(), 1)
