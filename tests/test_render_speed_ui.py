"""Adjacent-shot preparation and independent display adjustments."""
import json
from threading import Event, get_ident
import time
from unittest.mock import patch

from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QFrame, QLabel

from segd_imager.render.gain import GainParameters
from segd_imager.render.region_spectrum import RegionSelection
from segd_imager.ui.app import prepare_page_gain
from segd_imager.ui.imageexport import main_snapshot
from tests.test_comparison_ui import MainViewFixtureCase


class RenderPreparationUITests(MainViewFixtureCase):
    def wait_idle(self):
        # Yield Python's GIL while native NumPy/Qt worker rendering runs.
        deadline = time.monotonic() + 20
        while self.window._workers or self.window._pending_paths:
            self.app.processEvents()
            time.sleep(.001)
            self.assertLess(time.monotonic(), deadline, 'Render preparation timeout')
        self.app.processEvents()

    def prepare_three_shots(self):
        self.window._all_traces_on_load = True
        self.window.set_display_preset('raw')
        self.add_records(channels=12, count=3)
        self.window.table.setCurrentCell(1, 0)
        self.wait_idle()
        self.window._prefetch_timer.stop()
        self.window.waveform.grab()

    def test_quick_amplitude_changes_pixels_without_running_gain_filter_or_spectrum(self):
        w, wave = self.window, self.window.waveform
        self.assertFalse(w.amplitude_slider.isEnabled())
        self.add_records(count=2)
        self.assertTrue(w.amplitude_slider.isEnabled())
        parameters = GainParameters(agc_mode='rms')
        self.assertTrue(w.apply_gain_settings(parameters, method='agc_rms'))
        w.area_selection.publish(RegionSelection(.3, .7, 0, 10), 'spectrum')
        w.details_button.setChecked(False)
        wave.set_view((.2, 1.2), (0., 12.))
        self.app.processEvents()
        view = (wave.size(), wave.mapToGlobal(QPoint()), wave.window, wave.trace_window)
        preview, gain_cache, spectrum = wave.preview, wave._gain_cache, w.spectrum.region_result
        filter_recipe, clip = w.filter_controls.applied, wave.clip
        before = wave.grab().toImage()
        with patch.object(wave, '_refresh_scale', side_effect=AssertionError('Filter or gain recomputed')), \
             patch.object(w.spectrum, 'refresh', side_effect=AssertionError('Spectrum recomputed')):
            w.amplitude_slider.setValue(16)
            self.app.processEvents()
            self.assertNotEqual(wave.grab().toImage(), before)
            self.assertEqual((wave.size(), wave.mapToGlobal(QPoint()), wave.window, wave.trace_window), view)
            self.assertIs(wave.preview, preview)
            self.assertIs(wave._gain_cache, gain_cache)
            self.assertIs(w.spectrum.region_result, spectrum)
            self.assertEqual(wave.gain_parameters, parameters)
            self.assertEqual(w.filter_controls.applied, filter_recipe)
            self.assertEqual(wave.clip, clip)
            self.assertEqual(wave.display_amplitude_factor, 2.)
            png = main_snapshot(w).metadata['panels']['active']
            self.assertEqual((png['display_amplitude_factor'], png['fixed_factor']), (2., 1.))
            path = self.root/'amplitude.json'
            w.write_report(path)
            self.assertEqual(json.loads(path.read_text(encoding='utf-8'))['display']['display_amplitude_factor'], 2.)
            w.amplitude_reset.click()
            self.assertEqual(wave.grab().toImage(), before)
        w.amplitude_slider.setValue(-16)
        w.move_record(1)
        self.wait_idle()
        self.assertNotEqual(wave.preview.record_uid, preview.record_uid)
        self.assertEqual(wave.display_amplitude_factor, .5)
        self.assertEqual(wave.gain_parameters, parameters)

    def test_front_panel_amplitude_accepts_exact_numeric_values_and_wide_slider_limits(self):
        w, wave = self.window, self.window.waveform
        field = w.amplitude_factor
        frame = w.amplitude_slider.parentWidget()
        self.assertIsInstance(frame, QFrame)
        label = frame.findChild(QLabel, 'shotAmplitudeLabel')
        self.assertEqual(label.text(), 'Genlik')
        self.assertIs(label.buddy(), w.amplitude_slider)
        self.assertIs(field.parentWidget(), frame.parentWidget())
        self.assertFalse(field.isEnabled())
        self.add_records(count=2)
        self.assertTrue(field.isEnabled())
        label_position = label.pos()
        gap = w.amplitude_slider.geometry().left() - label.geometry().right() - 1
        self.assertEqual(gap, 2)
        self.assertEqual(w.amplitude_slider.width(), 106)
        edit = field.lineEdit()

        def enter(value):
            field.setFocus()
            edit.selectAll()
            QTest.keyClicks(edit, value.replace('.', field.locale().decimalPoint()))
            QTest.keyClick(edit, Qt.Key.Key_Return)

        enter('83.4567')
        self.assertGreater(edit.contentsRect().width(), edit.fontMetrics().horizontalAdvance(field.text()))
        self.assertEqual(field.value(), 83.4567)
        self.assertEqual((wave.display_amplitude_factor, w.raw_waveform.display_amplitude_factor), (83.4567, 83.4567))
        png = main_snapshot(w).metadata['panels']['active']
        self.assertEqual(png['display_amplitude_factor'], 83.4567)
        w.move_record(1)
        self.wait_idle()
        self.assertEqual((field.value(), wave.display_amplitude_factor), (83.4567, 83.4567))

        w.amplitude_slider.setValue(w.amplitude_slider.minimum())
        self.assertEqual((field.value(), wave.display_amplitude_factor), (.01, .01))
        w.amplitude_slider.setValue(w.amplitude_slider.maximum())
        self.assertEqual((field.value(), wave.display_amplitude_factor), (100., 100.))
        self.app.processEvents()
        self.assertEqual(label.pos(), label_position)
        enter('1.0001')
        self.assertEqual(w.amplitude_slider.value(), 0)
        self.assertTrue(w.amplitude_reset.isEnabled())
        self.assertEqual(wave.display_amplitude_factor, 1.0001)
        w.amplitude_reset.click()
        self.assertEqual((field.value(), wave.display_amplitude_factor), (1., 1.))
        self.assertFalse(w.amplitude_reset.isEnabled())

    def test_front_panel_amplitude_is_shared_by_comparison_and_separate_from_raw_recipe(self):
        self.add_records()
        w, wave, raw = self.window, self.window.waveform, self.window.raw_waveform
        self.assertTrue(w.apply_gain_settings(GainParameters(), fixed_factor=1.5, method='fixed'))
        w.compare_button.setChecked(True)
        w.amplitude_slider.setValue(16)
        self.assertEqual((wave.display_amplitude_factor, raw.display_amplitude_factor), (2., 2.))
        self.assertEqual((wave.gain, raw.gain), (1.5, 1.))
        self.assertEqual(wave.scale, raw.scale)
        w.raw_button.click()
        self.assertTrue(w.raw_reference.active)
        self.assertEqual(wave.gain, 1.)
        self.assertEqual(wave.display_amplitude_factor, 2.)
        w.raw_button.click()
        self.assertEqual((wave.gain, wave.display_amplitude_factor), (1.5, 2.))

    def wait_for_playback(self, predicate):
        deadline = time.monotonic() + 5
        while not predicate():
            self.app.processEvents()
            time.sleep(.002)
            self.assertLess(time.monotonic(), deadline, 'Shot playback timeout')
        self.app.processEvents()

    def test_play_visits_visible_shots_in_order_and_stops_at_the_end(self):
        w, wave = self.window, self.window.waveform
        self.assertFalse(w.shot_play_button.isEnabled())
        self.add_records(count=4)
        diagnostic_file = self.root / 'shot2_bad.sgd'
        diagnostic_file.write_bytes(b'truncated SEG-D header')
        w.add_paths([diagnostic_file])
        self.wait_idle()
        self.assertEqual(len(w.entries), 5)
        self.assertTrue(w.shot_play_button.isEnabled())
        self.assertIs(w.shot_play_button.parentWidget(), w.amplitude_slider.parentWidget().parentWidget())
        w.table.setRowHidden(next(row for row, entry in enumerate(w.entries) if getattr(entry, 'ffid', None) == 2), True)
        selected_rows = []
        w.table.currentCellChanged.connect(lambda row, *_: selected_rows.append(getattr(w.entries[row], 'ffid', None)))
        w._shot_play_timer.setInterval(35)
        QTest.mouseClick(w.shot_play_button, Qt.MouseButton.LeftButton)
        self.assertTrue(w.shot_play_button.isChecked())
        self.wait_for_playback(lambda: not w.shot_play_button.isChecked())

        self.assertEqual(selected_rows, [3, 4])
        self.assertEqual(w.selected.ffid, 4)
        self.assertEqual(wave.preview.record_uid, w.selected.uid)
        self.assertFalse(w._shot_play_timer.isActive())
        self.assertFalse(w.shot_play_button.isEnabled())

    def test_play_waits_for_the_current_read_and_escape_stops_future_advances(self):
        from segd_imager.io.segd.reader import read_preview

        self.add_records(count=3)
        w, wave = self.window, self.window.waveform
        entered, release = Event(), Event()
        w._shot_play_timer.setInterval(35)

        def slow_read(record, *args, **kwargs):
            if record.ffid == 2:
                entered.set()
                if not release.wait(4):
                    raise AssertionError('Playback test did not release the read')
            return read_preview(record, *args, **kwargs)

        with patch('segd_imager.ui.app.read_preview', side_effect=slow_read):
            w.shot_play_button.click()
            try:
                self.wait_for_playback(entered.is_set)
                self.assertIsNone(wave.preview)
                self.assertEqual(w.selected.ffid, 2)
                self.assertTrue(w.shot_play_button.isChecked())
                self.assertFalse(w._shot_play_timer.isActive())
                w.activateWindow()
                wave.setFocus()
                self.app.processEvents()
                QTest.keyClick(wave, Qt.Key.Key_Escape)
                self.assertFalse(w.shot_play_button.isChecked())
            finally:
                release.set()
            self.wait_idle()
            QTest.qWait(100)
        self.assertEqual(w.selected.ffid, 2)
        self.assertEqual(wave.preview.record_uid, w.selected.uid)
        self.assertFalse(w._shot_play_timer.isActive())

    def test_playback_stops_on_an_indexed_shot_that_cannot_be_read(self):
        self.add_records(count=3)
        w, wave = self.window, self.window.waveform
        w._shot_play_timer.setInterval(35)
        with patch('segd_imager.ui.app.read_preview', side_effect=OSError('Controlled preview failure')):
            w.shot_play_button.click()
            self.assertTrue(w.shot_play_button.isChecked())
            self.wait_for_playback(lambda: not w.shot_play_button.isChecked())

        self.assertEqual(w.selected.ffid, 2)
        self.assertIsNone(wave.preview)
        self.assertFalse(w._shot_play_timer.isActive())
        self.assertIn('Otomatik ilerleme durdu', w.statusBar().currentMessage())

    def test_playback_escape_takes_priority_over_spectrum_escape(self):
        self.add_records(count=2)
        w, wave = self.window, self.window.waveform
        w._shot_play_timer.setInterval(5000)
        w.focus_button.setChecked(True)
        region = RegionSelection(.3, .7, 0, 10)
        w.area_selection.publish(region, 'spectrum')
        w.details_window.activateWindow()
        w.spectrum.plot.setFocus()
        self.app.processEvents()
        w.shot_play_button.click()

        QTest.keyClick(w.spectrum.plot, Qt.Key.Key_Escape)
        self.app.processEvents()
        self.assertFalse(w.shot_play_button.isChecked())
        self.assertEqual(wave.region, region)
        self.assertTrue(w.details_window.isVisible())
        self.assertTrue(w.isFullScreen())
        QTest.keyClick(w.spectrum.plot, Qt.Key.Key_Escape)
        self.app.processEvents()
        self.assertIsNone(wave.region)

    def test_async_viewport_discards_stale_frame_and_guards_export(self):
        from segd_imager.ui.overview_frame import prepare_viewport_frame

        self.prepare_three_shots()
        window, wave = self.window, self.window.waveform
        wave.set_mode('wtva')
        t0, t1 = wave.extent
        tmid = (t0 + t1) * .5
        old_view, new_view = (t0, tmid), (t0, (tmid + t1) * .5)
        entered, release = Event(), Event()
        painted_keys = []
        def render(state, *, cancel):
            if state.window == old_view:
                entered.set()
                if not release.wait(5):
                    raise RuntimeError('Viewport test worker timed out.')
            # Simulate a worker reaching publication after cancellation.
            return prepare_viewport_frame(state)
        remember = wave.remember_frame
        def remember_current(preview, frame):
            if frame is not None:
                painted_keys.append(frame[0])
            remember(preview, frame)
        with (patch('segd_imager.ui.waveform._ASYNC_WT_VA_MIN_TRACES', 2),
              patch('segd_imager.ui.app.prepare_viewport_frame', side_effect=render),
              patch.object(wave, 'remember_frame', side_effect=remember_current)):
            wave.set_view(time_window=old_view)
            wave.grab()
            deadline = time.monotonic() + 4.
            try:
                while not entered.is_set() and time.monotonic() < deadline:
                    self.app.processEvents()
                    time.sleep(.002)
                self.assertTrue(entered.is_set())
                obsolete_key = wave.render_key()
                wave.set_view(time_window=new_view)
                wave.grab()
                self.assertTrue(wave.frame_pending())
                with self.assertRaisesRegex(ValueError, 'hazırlanıyor'):
                    main_snapshot(window)
            finally:
                release.set()
            deadline = time.monotonic() + 7.
            while wave.frame_pending() and time.monotonic() < deadline:
                self.app.processEvents()
                time.sleep(.002)
            self.assertFalse(wave.frame_pending())
            self.assertEqual(wave._render_frame[0], wave.render_key())
            self.assertNotIn(obsolete_key, painted_keys)
            self.assertIn(wave.render_key(), painted_keys)
            self.assertIsNotNone(main_snapshot(window))

    def test_both_neighbors_prepare_gain_and_frame_without_changing_selection(self):
        self.prepare_three_shots()
        w = self.window
        self.assertTrue(w.apply_gain_settings(GainParameters(agc_mode='rms'), method='agc_rms'))
        current = w.selected.uid
        gain_key, report, normalized = w.waveform._gain_cache
        entry = w.waveform._display_cache.entries[id(w.waveform.preview), ('gain', gain_key)]
        self.assertEqual(entry[2], sum(samples.nbytes for samples in normalized))
        self.assertEqual(report['per_trace'], w.waveform.gain_status['per_trace'])
        threads = []
        def gain(*args, **kwargs):
            threads.append(get_ident())
            return prepare_page_gain(*args, **kwargs)
        with patch('segd_imager.ui.app.prepare_page_gain', side_effect=gain):
            for _ in range(2):
                w.prefetch_neighbor(); self.wait_idle(); w._prefetch_timer.stop()
        self.assertEqual(w.selected.uid, current)
        self.assertTrue(threads and all(thread != get_ident() for thread in threads))
        for index in (0, 2):
            entry = w.entries[index]
            key = w.preview_key(entry, w.trace_page_limits(), 0, None)
            page = w._preview_cache[key]
            self.assertTrue(w._prepared_page_complete(page, entry))
            self.assertTrue(w.waveform.prepared_frames(page[0]))
        painted = []
        paint = w.waveform._paint_frame
        def draw(painter):
            if w.waveform.preview is not None: painted.append(w.waveform.preview.record_uid)
            paint(painter)
        with patch.object(w.waveform, '_paint_frame', side_effect=draw):
            w.move_record(1); self.wait_idle(); w.waveform.grab()
        self.assertEqual(painted, [])
        self.assertEqual(w.waveform.preview.record_uid, w.selected.uid)
        self.assertEqual(w.waveform.gain_parameters.agc_mode, 'rms')

    def test_changed_gain_during_prefetch_is_not_promoted_with_old_coefficients(self):
        self.prepare_three_shots()
        w = self.window
        self.assertTrue(w.apply_gain_settings(GainParameters(agc_mode='rms'), method='agc_rms'))
        release = Event()
        def gain(*args, **kwargs):
            if not release.wait(5): raise TimeoutError('Prefetch release timeout')
            return prepare_page_gain(*args, **kwargs)
        with patch('segd_imager.ui.app.prepare_page_gain', side_effect=gain):
            w.prefetch_neighbor()
            old_token = w._prefetch[0]
            try:
                self.assertTrue(w.apply_gain_settings(GainParameters(agc_mode='mean_abs'), method='agc_mean_abs'))
                w.move_record(1)
                self.assertNotEqual(w._preview_token, old_token)
            finally:
                release.set()
            self.wait_idle()
        self.assertEqual(w.waveform.preview.record_uid, w.selected.uid)
        self.assertEqual(w.waveform.gain_status['parameters']['agc_mode'], 'mean_abs')
        self.assertEqual(w.waveform._gain_cache[0][-1].agc_mode, 'mean_abs')

    def test_locked_reference_gain_is_prepared_on_worker_with_exact_reference(self):
        self.prepare_three_shots()
        w = self.window
        w.waveform.set_reference_locked(True)
        self.assertTrue(w.apply_gain_settings(GainParameters(agc_mode='rms'), method='agc_rms'))
        reference = w.waveform.scale
        w.prefetch_neighbor(); self.wait_idle(); w._prefetch_timer.stop()
        key = w.preview_key(w.entries[2], w.trace_page_limits(), 0, None)
        page = w._preview_cache[key]
        self.assertTrue(w._prepared_page_complete(page, w.entries[2]))
        w.move_record(1); self.wait_idle()
        self.assertEqual(w.waveform.scale, reference)
        self.assertEqual(w.waveform.gain_status['reference']['value'], reference)

    def test_display_mode_change_refreshes_neighbor_frame_without_decoding_again(self):
        self.prepare_three_shots()
        w = self.window
        w.prefetch_neighbor(); self.wait_idle(); w._prefetch_timer.stop()
        entry = w.entries[2]
        key = w.preview_key(entry, w.trace_page_limits(), 0, None)
        page = w._preview_cache[key]
        self.assertTrue(w._prepared_page_complete(page, entry))
        w.waveform.set_mode('density')
        self.assertFalse(w._prepared_page_complete(page, entry))
        with patch('segd_imager.ui.app.read_preview', side_effect=AssertionError('Repeated raw decode')):
            w.prefetch_neighbor(); self.wait_idle(); w._prefetch_timer.stop()
        self.assertTrue(w._prepared_page_complete(page, entry))

    def test_cache_pressure_does_not_restart_unlimited_neighbor_preparation(self):
        self.prepare_three_shots()
        w = self.window
        w.waveform._display_cache.byte_limit = 1
        w.waveform._display_cache.entries.clear(); w.waveform._display_cache.bytes = 0
        threads = []
        from segd_imager.ui.app import prepare_native_display
        def native(*args, **kwargs):
            threads.append(get_ident())
            return prepare_native_display(*args, **kwargs)
        with patch('segd_imager.ui.app.prepare_native_display', side_effect=native):
            for _ in range(5):
                w.prefetch_neighbor(); self.wait_idle(); w._prefetch_timer.stop()
        self.assertLessEqual(len(threads), 2)
