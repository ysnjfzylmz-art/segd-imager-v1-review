"""Only applied branch state is exported, frozen before the save dialog."""
import hashlib
import json
import time
from unittest.mock import patch

from PySide6.QtGui import QImage
from PySide6.QtTest import QTest

from segd_imager.export.image_snapshot import PNG_METADATA_KEY, write_snapshot
from segd_imager.ui.imageexport import diagnostic_snapshot, main_snapshot
from tests.test_comparison_ui import MainViewFixtureCase


class ImageExportUITests(MainViewFixtureCase):
    def wait_export(self):
        deadline = time.monotonic()+20
        while self.window.image_export.busy:
            self.app.processEvents()
            QTest.qWait(5)
            self.assertLess(time.monotonic(), deadline)
        self.app.processEvents()
        self.assertIsNone(self.window.image_export.last_error)

    def prepare_diagnostic(self, method='fsa'):
        self.add_records(channels=16)
        c = self.window.linear_noise_controls
        c.method.setCurrentIndex(c.method.findData(method))
        c.analyze()
        self.wait_idle()
        return c

    def test_buttons_disabled_until_valid_view_and_invalidated_result_cannot_export(self):
        e = self.window.image_export
        self.assertFalse(e.main_action.isEnabled())
        self.assertFalse(e.diagnostic_button.isEnabled())
        c = self.prepare_diagnostic()
        self.assertTrue(e.main_action.isEnabled())
        self.assertTrue(e.diagnostic_button.isEnabled())
        c.selection_controls.rms_max.setValue(30)
        self.assertFalse(e.diagnostic_button.isEnabled())
        with self.assertRaisesRegex(ValueError, 'hesaplanmış'):
            diagnostic_snapshot(self.window)

    def test_main_uses_applied_filter_and_gain_not_unapplied_drafts(self):
        self.add_records(channels=16)
        w = self.window
        self.apply_fixed_gain(2)
        w.waveform.set_view((.4, 1.2), (2., 12.))
        # Change a draft corner without applying it.
        w.filter_controls.first.cosine_corners[0].setValue(17)
        snap = main_snapshot(w)
        state = snap.metadata['panels']['active']
        self.assertEqual(state['band_corners_hz'][0], 10)
        self.assertEqual(state['fixed_factor'], 2)
        self.assertEqual(state['viewport']['time_window_seconds'], [.4, 1.2])
        self.assertEqual(state['viewport']['trace_edge_indices'], [2., 12.])
        self.assertIn('10/15/180/240 Hz', snap.metadata['footer']['text'])

    def test_file_dialog_freezes_view_and_background_save_retains_source_hash(self):
        paths = self.add_records(channels=16)
        w = self.window
        w.waveform.set_view((.4, 1.2), (2., 12.))
        target = self.root/'captured.png'
        def choose(*args):
            w.waveform.set_view((0., .5), (0., 8.))
            return str(target), 'PNG'
        with patch('segd_imager.ui.imageexport.QFileDialog.getSaveFileName', side_effect=choose):
            w.image_export.main_action.trigger()
        self.wait_export()
        image = QImage(str(target))
        meta = json.loads(image.text(PNG_METADATA_KEY))
        self.assertEqual(meta['panels']['active']['viewport']['time_window_seconds'], [.4, 1.2])
        self.assertEqual(meta['source_files'][0]['sha256'], self.source_digests[paths[0]])
        self.assertEqual(hashlib.sha256(paths[0].read_bytes()).hexdigest(), self.source_digests[paths[0]])
        self.assertEqual(w.waveform.window, (0., .5))

    def test_fsa_branches_only_list_operations_applied_to_visible_branch(self):
        c = self.prepare_diagnostic()
        c.gain.setValue(10)
        selected = diagnostic_snapshot(self.window)
        self.assertIsNotNone(selected.metadata['applied_to_display']['amplitude'])
        self.assertEqual(selected.metadata['applied_to_display']['frequency'], {'frequency_mode':'off'})
        self.assertEqual(selected.metadata['display']['fixed_factor'], 10)
        self.assertIn('Selected · RMS', selected.metadata['footer']['text'])
        c.branch.setCurrentIndex(c.branch.findData('component'))
        component = diagnostic_snapshot(self.window)
        self.assertIsNone(component.metadata['applied_to_display']['amplitude'])
        self.assertNotIn('Selected · RMS', component.metadata['footer']['text'])
        c.branch.setCurrentIndex(c.branch.findData('original'))
        original = diagnostic_snapshot(self.window)
        self.assertEqual(original.metadata['applied_to_display']['operation'], 'raw_decoded_ROI')
        self.assertFalse(original.metadata['applied_to_display']['diagnostic_processing_applied'])
        self.assertNotIn('Önhazırlık', original.metadata['footer']['text'])
        target = self.root/'original.png'
        write_snapshot(target, original)
        self.assertEqual(json.loads(QImage(str(target)).text(PNG_METADATA_KEY))['display_branch'], 'original')

    def test_semblance_map_has_no_display_gain_and_includes_map_zoom(self):
        c = self.prepare_diagnostic('semblance')
        c.map.xwindow = (4., 12.)
        c.map.ywindow = (10., 70.)
        c.map.update()
        snap = diagnostic_snapshot(self.window)
        applied = snap.metadata['applied_to_display']
        self.assertFalse(applied['display_gain_applied'])
        self.assertEqual(applied['map_trace_window'], [4., 12.])
        self.assertIn('sabit renk aralığı 0–1', snap.metadata['footer']['text'])
        c.branch.setCurrentIndex(1)
        original = diagnostic_snapshot(self.window)
        self.assertEqual(original.metadata['applied_to_display']['operation'], 'raw_decoded_ROI')

    def test_tabbed_main_view_exports_only_the_visible_recipe(self):
        self.add_records(channels=16)
        self.window.compare_button.setChecked(True)
        self.app.processEvents()
        before = self.window.waveform.size(), self.window.waveform.window, self.window.waveform.trace_window
        snap = main_snapshot(self.window)
        self.assertEqual(set(snap.metadata['panels']), {'processed'})
        self.assertTrue(snap.metadata['panels']['processed']['band_enabled'])
        self.assertIn('Filtreli', snap.metadata['footer']['text'])
        self.assertIn('Cosine Bandpass', snap.metadata['footer']['text'])
        self.window.comparison.tabs.setCurrentIndex(1)
        self.app.processEvents()
        raw = main_snapshot(self.window)
        self.assertEqual(set(raw.metadata['panels']), {'raw'})
        self.assertFalse(raw.metadata['panels']['raw']['band_enabled'])
        self.assertIn('Ham', raw.metadata['footer']['text'])
        self.assertNotIn('Cosine Bandpass', raw.metadata['footer']['text'])
        self.assertNotIn('Sol panel', raw.metadata['footer']['text'])
        self.assertEqual(before, (self.window.waveform.size(), self.window.waveform.window, self.window.waveform.trace_window))

    def test_cancelled_dialog_writes_nothing_and_does_not_change_view(self):
        self.add_records(channels=16)
        e = self.window.image_export
        before = self.window.waveform.window, self.window.waveform.trace_window
        with patch('segd_imager.ui.imageexport.QFileDialog.getSaveFileName', return_value=('', '')):
            e.save_main()
        self.assertFalse(e.busy)
        self.assertEqual(before, (self.window.waveform.window, self.window.waveform.trace_window))
