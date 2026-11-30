"""Three parameter tabs and reversible diagnostic selection integration."""
from threading import Event
from unittest.mock import patch
import hashlib

import numpy as np

from segd_imager.qc.frequency_slope_amplitude import select_frequency_slope_amplitude
from tests.test_comparison_ui import MainViewFixtureCase


class FrequencySelectionUITests(MainViewFixtureCase):
    def prepare(self):
        paths = self.add_records(channels=16)
        c = self.window.linear_noise_controls
        self.window.open_context('cizgisel')
        c.method.setCurrentIndex(c.method.findData('fsa'))
        return c, paths

    def test_three_tabs_active_fields_and_collapsible_bounds(self):
        c, _ = self.prepare()
        f = c.selection_controls
        self.assertEqual([f.tabText(i) for i in range(f.count())], ['Frequency','Slope','Amplitude'])
        self.assertTrue(f.isVisible())
        self.assertTrue(c.header_apply.isVisible())
        self.assertFalse(c.slope.isVisible())
        self.assertFalse(c.first.isVisible())
        frequency_height = f.sizeHint().height()
        f.setCurrentIndex(2)
        self.assertGreater(f.sizeHint().height(), frequency_height)
        f.setCurrentIndex(0)
        c.bounds_toggle.setChecked(True)
        self.assertTrue(c.first.isVisible())
        f.frequency_mode.setCurrentIndex(f.frequency_mode.findData('lowpass'))
        self.assertTrue(f.high.isVisible())
        self.assertFalse(f.low.isVisible())
        f.frequency_mode.setCurrentIndex(f.frequency_mode.findData('bandpass'))
        self.assertTrue(f.low.isVisible())
        f.setCurrentIndex(2)
        f.amplitude_mode.setCurrentIndex(f.amplitude_mode.findData('off'))
        self.assertFalse(f.rms_max.isVisible())

    def test_three_branches_shared_component_reference_and_main_buffers_unchanged(self):
        c, paths = self.prepare()
        w = self.window
        raw = w.waveform.preview
        state = w.waveform.window, w.waveform.trace_window, w.waveform.size(), w.waveform.spectral_settings, w.waveform.gain
        displayed = list(w.waveform.display_samples)
        c.header_apply.click()
        self.wait_idle()
        self.assertIsNotNone(c.result)
        self.assertEqual(c.reference.currentData(), 'component')
        self.assertEqual(c.branch.count(), 3)
        result = c.result
        scale = result.metadata['component_reference_p98_decode']
        for i in (0,1,2):
            c.branch.setCurrentIndex(i)
            self.assertAlmostEqual(c.wave.scale, scale)
        self.assertIs(c.wave.preview, result.original)
        c.gain.setValue(10)
        self.assertEqual(c.wave.gain, 10)
        self.assertIs(c.result, result)
        self.assertIs(w.waveform.preview, raw)
        self.assertTrue(all(a is b for a,b in zip(displayed, w.waveform.display_samples)))
        self.assertEqual(state, (w.waveform.window, w.waveform.trace_window, w.waveform.size(), w.waveform.spectral_settings, w.waveform.gain))
        self.assertEqual(hashlib.sha256(paths[0].read_bytes()).hexdigest(), self.source_digests[paths[0]])

    def test_amplitude_parameter_change_requires_recompute_and_invalid_recipe_reported(self):
        c, _ = self.prepare()
        c.analyze()
        self.wait_idle()
        self.assertIsNotNone(c.result)
        c.selection_controls.rms_min.setValue(30)
        self.assertIsNone(c.result)
        self.assertIsNone(c.wave.preview)
        c.analyze()
        self.wait_idle()
        self.assertIsNone(c.result)
        self.assertIn('RMS Min', c.feedback.text())
        self.assertTrue(c.apply.isEnabled())

    def test_info_preserves_draft_and_methods_restore_separate_views(self):
        c, _ = self.prepare()
        before = c.selection_controls.parameters()
        c.show_help()
        self.assertIn('RMS', c._help.text())
        self.assertEqual(c.selection_controls.parameters(), before)
        c._help.close()
        c.method.setCurrentIndex(0)
        self.assertFalse(c.selection_controls.isVisible())
        self.assertFalse(c.header_apply.isVisible())
        self.assertTrue(c.slope.isVisible())
        self.assertEqual(c.branch.count(), 2)
        c.method.setCurrentIndex(c.method.findData('fsa'))
        self.assertEqual(c.selection_controls.parameters(), before)
        self.assertEqual(c.reference.currentData(), 'component')

    def test_cancel_and_source_change_never_publish_old_selection(self):
        c, _ = self.prepare()
        release = Event()
        def slow(*args):
            release.wait(5)
            return select_frequency_slope_amplitude(*args[:3])
        with patch('segd_imager.ui.linearnoisetools.select_frequency_slope_amplitude', slow):
            c.analyze()
            c.cancel_analysis()
            release.set()
            self.wait_idle()
        self.assertIsNone(c.result)
        c.analyze()
        self.wait_idle()
        self.assertIsNotNone(c.result)
        c.set_source(None)
        self.assertIsNone(c.result)
        self.assertFalse(c.open_view.isEnabled())
