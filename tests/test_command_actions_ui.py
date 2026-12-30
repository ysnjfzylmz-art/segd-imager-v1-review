"""Command identity and distinct, reversible raw/reference inspection recipes."""
import hashlib

import numpy as np
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import QPushButton

from segd_imager.render.field_filter import FieldFilter, FilterRecipe
from segd_imager.render.gain import GainParameters
from segd_imager.ui.imageexport import main_snapshot
from tests.test_comparison_ui import MainViewFixtureCase
from tests.fixture_factory import record


class CommandActionsUITests(MainViewFixtureCase):
    def test_file_and_report_operations_have_single_shared_actions(self):
        w, c = self.window, self.window.command_actions
        self.assertIs(w.list_add_button.defaultAction(), c.open_files)
        self.assertEqual(sum(a.shortcut() == QKeySequence(QKeySequence.StandardKey.Open) for a in w.actions()), 1)
        self.assertEqual([a.data() for a in w.application_menus['dosya'].actions() if a.data()],
                         ['open_files', 'open_folder', 'reload', 'demo'])
        self.assertIn(c.about, w.application_menus['yardim'].actions())
        self.assertEqual([a.data() for a in w.application_menus['raporlar'].actions() if not a.isSeparator()],
                         ['save_image', 'save_report'])
        self.assertIs(w.image_export.main_action, c.save_image)
        self.assertIs(w.image_export.diagnostic_button.defaultAction(), c.save_diagnostic_image)
        self.assertNotIn(c.save_image, w.navigation_toolbar.actions())
        self.assertFalse({'Dosya ekle…','Klasör ekle…','Tanı raporu…'} &
                         {button.text() for button in w.data_toolbar.findChildren(QPushButton)})
        self.assertFalse(c.save_image.isEnabled())
        self.assertFalse(c.raw_reference.isEnabled())

    def test_raw_reference_restores_filter_gain_reference_and_preserves_view(self):
        self.add_records(channels=4)
        w, wave = self.window, self.window.waveform
        recipe = FilterRecipe(FieldFilter('cosine', (10., 15., 120., 180.)))
        self.assertTrue(w.apply_filter_recipe(recipe))
        params = GainParameters(curve_mode='exponential_db', rate_db_per_second=3.)
        self.assertTrue(w.apply_gain_settings(params, method='exponential_db'))
        wave.set_view((.3, 1.6), (1., 4.))
        geometry, mode = (wave.size(), wave.window, wave.trace_window), wave.mode
        old_scale, old_source = wave.scale, wave.reference_source
        original = wave.render_amplitudes(0).copy()
        hashes = [hashlib.sha256(a.tobytes()).hexdigest() for a in wave.preview.samples]
        w.raw_button.click()
        self.assertTrue(w.raw_reference.active)
        self.assertFalse(wave.filter_active)
        self.assertFalse(wave.center_dc)
        self.assertFalse(wave.gain_active)
        self.assertEqual(wave.gain, 1.)
        self.assertEqual(wave.mode, mode)
        self.assertEqual((wave.size(), wave.window, wave.trace_window), geometry)
        self.assertIs(wave.display_samples[0], wave.preview.samples[0])
        self.assertTrue(main_snapshot(w).metadata['raw_reference_active'])
        w.raw_button.click()
        self.assertFalse(w.raw_reference.active)
        self.assertEqual(w.filter_controls.applied, recipe)
        self.assertEqual(wave.gain_parameters, params)
        self.assertEqual((wave.scale, wave.reference_source), (old_scale, old_source))
        np.testing.assert_array_equal(wave.render_amplitudes(0), original)
        self.assertEqual((wave.size(), wave.window, wave.trace_window), geometry)
        self.assertEqual(hashes, [hashlib.sha256(a.tobytes()).hexdigest() for a in wave.preview.samples])

    def test_band_off_dc_on_keeps_gain_and_zoom_and_has_different_raw_semantics(self):
        self.add_records(channels=4)
        w, wave = self.window, self.window.waveform
        self.assertTrue(w.apply_filter_recipe(FilterRecipe(FieldFilter('cosine', (10., 15., 120., 180.)), None)))
        self.assertTrue(w.apply_gain_settings(GainParameters(), fixed_factor=2.5, method='fixed'))
        wave.set_view((.4, 1.3), (1., 4.)); before = wave.window, wave.trace_window, wave.mode
        w.raw_button.click()
        self.assertFalse(wave.center_dc)
        self.assertEqual(wave.gain, 1.)
        w.command_actions.band_off_dc_on.trigger()
        self.assertFalse(w.raw_reference.active)
        self.assertFalse(wave.filter_active)
        self.assertTrue(wave.center_dc)
        self.assertEqual(wave.gain, 2.5)
        self.assertEqual(w._applied_gain_method, 'fixed')
        self.assertEqual((wave.window, wave.trace_window, wave.mode), before)
        self.assertEqual(w.filter_controls.applied, FilterRecipe())

    def test_failed_recipe_keeps_raw_reference_and_new_valid_recipe_commits_new_flow(self):
        self.add_records(channels=4)
        w, wave = self.window, self.window.waveform
        w.raw_button.click()
        invalid = FilterRecipe(FieldFilter('cosine', (10., 20., 400., 600.)))
        self.assertFalse(w.apply_filter_recipe(invalid))
        self.assertTrue(w.raw_reference.active)
        self.assertFalse(wave.filter_active)
        self.assertFalse(wave.center_dc)
        self.assertTrue(w.apply_filter_recipe(FilterRecipe()))
        self.assertFalse(w.raw_reference.active)
        self.assertFalse(w.raw_button.isChecked())
        self.assertTrue(wave.center_dc)

    def test_raw_mode_across_ffid_retains_current_source_and_restores_locked_recipe(self):
        self.add_records(channels=4, count=2)
        w, wave = self.window, self.window.waveform
        params = GainParameters(curve_mode='exponential_db', rate_db_per_second=2.)
        self.assertTrue(w.apply_gain_settings(params, method='exponential_db'))
        reference, reference_source = wave.scale, wave.reference_source
        w.raw_button.click(); w.move_record(1); self.wait_idle()
        self.assertTrue(w.raw_reference.active)
        self.assertIs(wave.display_samples[0], wave.preview.samples[0])
        self.assertEqual(wave.preview.record_uid, w.selected.uid)
        w.raw_button.click()
        self.assertFalse(w.raw_reference.active)
        self.assertEqual(wave.gain_parameters, params)
        self.assertEqual((wave.scale, wave.reference_source), (reference, reference_source))
        self.assertEqual(wave.gain_status['source_scope']['record_uid'], w.selected.uid)

    def test_shared_comparison_cannot_restore_incompatible_saved_agc(self):
        self.add_records(channels=4)
        w, wave = self.window, self.window.waveform
        params = GainParameters(agc_mode='rms')
        self.assertTrue(w.apply_gain_settings(params, method='agc_rms'))
        w.raw_button.click()
        w.open_field_comparison()
        self.assertTrue(w.comparison.enabled)
        w.raw_button.click()
        self.assertTrue(w.raw_reference.active)
        self.assertTrue(w.raw_button.isChecked())
        self.assertFalse(wave.gain_active)
        w.compare_button.setChecked(False); w.raw_button.click()
        self.assertFalse(w.raw_reference.active)
        self.assertEqual(wave.gain_parameters, params)

    def test_restore_in_new_project_captures_new_reference_instead_of_crossing_contexts(self):
        self.add_records(channels=4)
        w, wave = self.window, self.window.waveform
        original_source = wave.reference_source
        w.raw_button.click()
        folder = self.root/'other-project'; folder.mkdir()
        path = folder/'shot2.segd'
        path.write_bytes(record(ffid=2, channels=4, dt_us=1000,
                               values=tuple(np.sin(np.arange(2400) * .37) * 7.)))
        w.add_paths([path]); self.wait_idle()
        row = next(j for j, entry in enumerate(w.entries) if entry.path == str(path.resolve()))
        w.table.setCurrentCell(row, 0); self.wait_idle()
        w.raw_button.click()
        self.assertFalse(w.raw_reference.active)
        self.assertNotEqual(wave.reference_source, original_source)
        self.assertEqual(wave.reference_source, w.selected.uid)

    def test_incompatible_restoration_keeps_a_complete_raw_recipe(self):
        self.add_records(channels=4)
        w, wave = self.window, self.window.waveform
        self.assertTrue(w.apply_gain_settings(GainParameters(balance_mode='rms'), method='rms'))
        w.raw_button.click()
        path = self.root/'slow-sampling.segd'
        path.write_bytes(record(ffid=3, channels=4, dt_us=4000,
                               values=tuple(np.sin(np.arange(2400) * .31))))
        w.add_paths([path]); self.wait_idle()
        row = next(j for j, entry in enumerate(w.entries) if entry.path == str(path.resolve()))
        w.table.setCurrentCell(row, 0); self.wait_idle()
        w.raw_button.click()
        self.assertTrue(w.raw_reference.active)
        self.assertTrue(w.raw_button.isChecked())
        self.assertFalse(wave.filter_active)
        self.assertFalse(wave.center_dc)
        self.assertFalse(wave.gain_active)
        self.assertEqual(w.filter_controls.applied, FilterRecipe(None, None))
        self.assertIs(wave.display_samples[0], wave.preview.samples[0])
        self.assertIn('Nyquist', w.statusBar().currentMessage())
        w.command_actions.band_off_dc_on.trigger()
        self.assertFalse(w.raw_reference.active)
        self.assertFalse(wave.filter_active)
        self.assertTrue(wave.center_dc)
        self.assertEqual(wave.gain_parameters.balance_mode, 'rms')
