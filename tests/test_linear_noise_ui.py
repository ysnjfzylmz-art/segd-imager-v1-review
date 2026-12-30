"""Diagnostic view isolation, lifecycle and stale-job integration acceptance."""
import hashlib
from threading import Event
from unittest.mock import patch

import numpy as np
from PySide6.QtCore import QPoint

from segd_imager.qc.linear_noise import isolate_near_zero
from segd_imager.render.region_spectrum import RegionSelection
from tests.test_comparison_ui import MainViewFixtureCase


class LinearNoiseUITests(MainViewFixtureCase):
    def test_new_section_disabled_without_data_and_canvas_fixed(self):
        w = self.window
        c = w.linear_noise_controls
        self.assertFalse(c.apply.isEnabled())
        self.assertFalse(c.open_view.isEnabled())
        self.assertNotIn('cizgisel', w.context_menu_actions)
        before = w.waveform.size(), w.waveform.mapToGlobal(QPoint())
        w.open_context('cizgisel')
        self.app.processEvents()
        self.assertTrue(w.linear_noise_toolbar.isVisible())
        self.assertEqual((w.waveform.size(), w.waveform.mapToGlobal(QPoint())), before)

    def test_result_uses_raw_and_never_changes_main_filters_gain_or_source(self):
        paths = self.add_records()
        w, c = self.window, self.window.linear_noise_controls
        raw = w.waveform.preview
        displayed = list(w.waveform.display_samples)
        state = w.waveform.spectral_settings, w.waveform.band_enabled, w.waveform.gain
        geometry = w.waveform.size(), w.waveform.plot_rect(), w.waveform.window, w.waveform.trace_window
        c.analyze()
        self.wait_idle()
        self.assertIsNotNone(c.result)
        self.assertTrue(c.view.isVisible())
        self.assertIs(w.waveform.preview, raw)
        self.assertEqual((w.waveform.size(), w.waveform.plot_rect(), w.waveform.window, w.waveform.trace_window), geometry)
        self.assertEqual((w.waveform.spectral_settings, w.waveform.band_enabled, w.waveform.gain), state)
        self.assertTrue(all(a is b for a, b in zip(displayed, w.waveform.display_samples)))
        np.testing.assert_array_equal(c.result.original.samples, raw.samples)
        c.reference.setCurrentIndex(1)
        c.gain.setValue(20)
        c.branch.setCurrentIndex(1)
        self.assertEqual(c.wave.gain, 20)
        self.assertEqual(w.waveform.gain, state[2])
        self.assertAlmostEqual(c.wave.scale, np.percentile(np.abs(np.concatenate(raw.samples)), 98))
        c.view.close()
        self.assertIsNotNone(c.result)
        c.show_result()
        self.assertTrue(c.view.isVisible())
        self.assertEqual(hashlib.sha256(paths[0].read_bytes()).hexdigest(), self.source_digests[paths[0]])

    def test_draft_and_source_changes_clear_result(self):
        self.add_records(count=2)
        w, c = self.window, self.window.linear_noise_controls
        c.analyze()
        self.wait_idle()
        c.slope.setValue(.5)
        self.assertIsNone(c.result)
        self.assertFalse(c.open_view.isEnabled())
        self.assertIsNone(c.wave.preview)
        c.analyze()
        self.wait_idle()
        self.assertIsNotNone(c.result)
        w.table.setCurrentCell(1, 0)
        self.wait_idle()
        self.assertIsNone(c.result)
        self.assertIs(c.source, w.waveform.preview)

    def test_invalid_recipe_does_not_show_old_result(self):
        self.add_records()
        c = self.window.linear_noise_controls
        c.fmin.setValue(200)
        c.fmax.setValue(100)
        c.analyze()
        self.wait_idle()
        self.assertIsNone(c.result)
        self.assertIn('Nyquist', c.feedback.text())
        self.assertTrue(c.apply.isEnabled())

    def test_cancelled_inflight_job_never_commits(self):
        self.add_records()
        c = self.window.linear_noise_controls
        release = Event()
        def slow(*args):
            release.wait(5)
            return isolate_near_zero(*args[:3])
        with patch('segd_imager.ui.linearnoisetools.isolate_near_zero', slow):
            c.analyze()
            self.assertFalse(c.apply.isEnabled())
            c.cancel_analysis()
            release.set()
            self.wait_idle()
        self.assertIsNone(c.result)
        self.assertTrue(c.apply.isEnabled())
        self.assertFalse(c.view.isVisible())

    def test_visible_region_uses_shared_main_and_spectrum_roi(self):
        self.add_records(channels=16)
        w, c = self.window, self.window.linear_noise_controls
        w.waveform.set_view((.4, 1.4), (2., 14.))
        c.select_visible()
        self.assertEqual((c.first.value(), c.last.value()), (3, 14))
        self.assertEqual((c.start.value(), c.end.value()), (400, 1400))
        self.assertEqual(w.waveform.region, RegionSelection(.4, 1.4, 2, 14))
