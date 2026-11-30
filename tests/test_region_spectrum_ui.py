"""Region-spectrum interaction contracts against bounded independent SEG-D bytes."""
import hashlib
import json
from dataclasses import replace
from threading import Event, get_ident
import time
from unittest.mock import patch

import numpy as np
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest

from segd_imager.render.region_spectrum import RegionSelection
from segd_imager.render.gain import GainParameters
from tests.fixture_factory import record
from tests.test_comparison_ui import MainViewFixtureCase

from segd_imager.ui.spectrum import frequency_ticks, visible_curve

class RegionSpectrumUITests(MainViewFixtureCase):
    def test_region_group_selector_separates_scan_types_and_zero_trace_has_no_db(self):
        self.add_records(channels=2)
        wave = self.window.waveform
        source = wave.preview
        dt = source.traces[0].dt
        n = len(source.samples[0])
        t = np.arange(n)*dt
        samples = [np.sin(2*np.pi*20*t), np.sin(2*np.pi*70*t)]
        traces = [replace(source.traces[j], scan_type=j+1) for j in range(2)]
        wave.set_preview(replace(source, samples=samples, traces=traces))
        spectrum = self.window.spectrum
        spectrum.set_region(RegionSelection(0., n*dt, 0, 2))
        self.assertEqual(spectrum.group.count(), 2)
        self.assertEqual(spectrum.group.currentIndex(), -1)
        self.assertEqual(spectrum.report()['status'], 'choose_group')
        self.assertIsNone(spectrum.region_result)
        for index, frequency in enumerate((20., 70.)):
            spectrum.group.setCurrentIndex(index)
            result = spectrum.region_result
            self.assertIsNotNone(result, spectrum.caption.text())
            self.assertEqual(result.metadata['scan_type'], index+1)
            self.assertEqual(result.metadata['used_trace_count'], 1)
            self.assertAlmostEqual(float(result.frequencies[result.raw_psd.argmax()]), frequency, delta=1/(n*dt))
        silent = [np.zeros(n), np.zeros(n)]
        wave.set_preview(replace(source, samples=silent))
        spectrum.set_region(None)
        self.assertEqual(spectrum.report()['status'], 'no_reference')
        self.assertIsNone(spectrum.plot.curves)
        self.assertIsNone(spectrum.report()['analysis']['relative_reference_raw_psd_peak'])
        spectrum.scope.setCurrentIndex(spectrum.scope.findData('trace_amplitude'))
        self.assertEqual(spectrum.report()['status'], 'no_reference')
        self.assertIsNone(spectrum.report()['analysis']['relative_reference_raw_amplitude_peak'])

    def test_visible_window_includes_last_loaded_sample(self):
        self.window.set_display_preset('raw')
        self.add_records(channels=4)
        wave = self.window.waveform
        wave.reset_view()
        self.window.select_visible_region()
        result = self.window.spectrum.region_result
        self.assertTrue(wave.region.include_time_end)
        self.assertEqual(result.metadata['samples_per_trace'], len(wave.preview.samples[0]))
        self.assertEqual(result.metadata['actual_last_sample_time_s'], wave.window[1])

    def test_large_spectrum_publishes_only_latest_selection(self):
        from segd_imager.render.region_spectrum import analyze_region
        self.window._all_traces_on_load = True
        self.window.set_display_preset('raw')
        self.add_records(channels=130)
        wave, spectrum = self.window.waveform, self.window.spectrum
        start, end = wave.extent
        first, latest = (RegionSelection(start + offset, start + offset + .1, 0, 130)
                         for offset in (.1, .3))
        entered, release = Event(), Event()
        threads = []
        def compute(*args, **kwargs):
            threads.append(get_ident())
            if args[2] == first:
                entered.set()
                if not release.wait(5):
                    raise RuntimeError('Spectrum test worker timed out.')
            return analyze_region(*args, **kwargs)
        with patch('segd_imager.ui.spectrum.analyze_region', side_effect=compute):
            spectrum.set_region(first)
            self.assertTrue(entered.wait(2))
            self.assertEqual(spectrum.report()['status'], 'pending')
            spectrum.set_region(latest)
            self.assertIsNone(spectrum.region_result)
            release.set()
            self.wait_idle()
        self.assertTrue(all(thread != get_ident() for thread in threads))
        self.assertEqual(spectrum.report()['status'], 'ok')
        self.assertAlmostEqual(spectrum.region_result.metadata['actual_time_start_s'], latest.time_start)

    def test_fixed_db_reference_preserves_level_across_compatible_regions(self):
        self.window.set_display_preset('raw')
        self.add_records(channels=1)
        wave, spectrum = self.window.waveform, self.window.spectrum
        source = wave.preview
        trace = source.traces[0]
        n = 256
        tone = np.sin(2 * np.pi * 19 * np.arange(n) / n)
        data = np.r_[tone, .5 * tone]
        wave.set_preview(replace(source, traces=[replace(trace, nsamples=2*n)], samples=[data]))
        t0, dt = trace.t0, trace.dt
        spectrum.set_region(RegionSelection(t0, t0 + n*dt, 0, 1))
        spectrum.set_fixed_reference(True)
        spectrum.set_region(RegionSelection(t0 + n*dt, t0 + 2*n*dt, 0, 1))
        self.assertAlmostEqual(float(spectrum.plot.curves[1].max()), 20 * np.log10(.5), places=10)
        self.assertEqual(spectrum.report()['analysis']['display_db_reference']['mode'], 'fixed_raw_peak')
        spectrum.set_region(RegionSelection(t0, t0 + 128*dt, 0, 1))
        self.assertAlmostEqual(float(spectrum.plot.curves[1].max()), 0.)
        self.assertEqual(spectrum.report()['analysis']['display_db_reference']['mode'], 'selection_raw_peak')
        self.assertIn('askıda', spectrum.caption.text())

    def test_spectrum_ticks_are_integer_and_plot_preserves_narrow_peaks(self):
        for nyquist in (333.33333, 4.375, 0.023):
            ticks, scale, unit = frequency_ticks(nyquist, 700)
            self.assertGreater(len(ticks), 1)
            self.assertEqual(len(set(ticks)), len(ticks))
            self.assertTrue(all(abs(tick * scale - round(tick * scale)) < 1e-9 for tick in ticks))
            self.assertLessEqual(ticks[-1], nyquist)
            self.assertEqual(unit, 'Hz' if nyquist >= 5 else 'mHz')
        freq = np.arange(2000)
        values = np.full(2000, -90.)
        values[999] = 4.
        plotted_freq, plotted = visible_curve(freq, values, 200)
        self.assertEqual(plotted_freq[plotted.argmax()], 999)
        self.assertLess(len(plotted), len(values))

    def settle(self):
        for _ in range(4):
            self.app.processEvents()
            QTest.qWait(2)

    def select_region(self, selection=None):
        self.window.open_context('inceleme')
        self.window.region_mode_button.setChecked(True)
        self.window.waveform.set_region(selection or RegionSelection(.5, 1., 2, 8))
        self.settle()
        return self.window.spectrum.region_result

    def drag(self, start, end, modifiers=Qt.KeyboardModifier.NoModifier):
        wave = self.window.waveform
        QTest.mousePress(wave, Qt.MouseButton.LeftButton, modifiers, pos=start)
        QTest.mouseMove(wave, end, delay=5)
        QTest.mouseRelease(wave, Qt.MouseButton.LeftButton, modifiers, pos=end)
        self.settle()

    def assert_raw_unchanged(self, arrays, copies):
        for actual, identity, expected in zip(self.window.waveform.preview.samples, arrays, copies):
            self.assertIs(actual, identity)
            self.assertFalse(actual.flags.writeable)
            np.testing.assert_array_equal(actual, expected)

    def test_mouse_rectangle_opens_existing_spectrum_beside_one_left_form(self):
        paths = self.add_records()
        window, wave = self.window, self.window.waveform
        wave.set_view((.3, 1.3), (0., 12.))
        self.settle()
        view = wave.window, wave.trace_window
        arrays = list(wave.preview.samples)
        copies = [array.copy() for array in arrays]
        window.open_context('inceleme')
        window.region_mode_button.setChecked(True)
        self.settle()
        rect = wave.plot_rect()
        self.drag(QPoint(round(rect.left()+.2*rect.width()), round(rect.top()+.2*rect.height())),
                  QPoint(round(rect.left()+.7*rect.width()), round(rect.top()+.7*rect.height())))
        self.assertIsNotNone(wave.region)
        self.assertGreater(wave.region.time_end, wave.region.time_start)
        self.assertGreater(wave.region.trace_stop, wave.region.trace_start)
        self.assertTrue(window.details_button.isChecked())
        self.assertTrue(window.tabs.isVisible())
        self.assertIs(window.tabs.currentWidget(), window.spectrum)
        self.assertEqual(window.spectrum.scope.currentData(), 'region')
        self.assertIsNotNone(window.spectrum.region_result)
        self.assertEqual((wave.window, wave.trace_window), view)
        self.assertIs(window.context_stack.currentWidget(), window.context_pages['inceleme'])
        for control in (window.region_start, window.region_end, window.region_first,
                        window.region_last, window.region_visible, window.region_clear, window.region_show):
            self.assertTrue(window.context_pages['inceleme'].isAncestorOf(control))
        self.assertIsNotNone(wave.region_pixel_rect())
        self.assert_raw_unchanged(arrays, copies)
        self.assertEqual(self.source_digests[paths[0]], hashlib.sha256(paths[0].read_bytes()).hexdigest())

    def test_numeric_corrections_visible_selection_and_clear_have_data_coordinates(self):
        self.add_records()
        window, wave = self.window, self.window.waveform
        self.select_region()
        window.region_start.setValue(600.)
        window.region_end.setValue(1100.)
        window.region_first.setValue(4)
        window.region_last.setValue(9)
        window.region_apply.click()
        self.settle()
        self.assertEqual(wave.region, RegionSelection(.6, 1.1, 3, 9))
        self.assertIsNotNone(window.spectrum.region_result)
        wave.set_view((.45, 1.25), (1.25, 9.25))
        self.settle()
        window.region_visible.click()
        self.settle()
        self.assertAlmostEqual(wave.region.time_start, .45)
        self.assertAlmostEqual(wave.region.time_end, 1.25)
        self.assertEqual((wave.region.trace_start, wave.region.trace_stop), (1, 10))
        window.region_clear.click()
        self.settle()
        self.assertIsNone(wave.region)
        self.assertIsNone(window.spectrum.region_result)
        if window.spectrum.scope.currentData() == 'region':
            self.assertIsNone(window.spectrum.plot.curves)

    def test_manual_button_in_spectrum_draws_on_shot_and_analyzes_only_on_release(self):
        window, wave = self.window, self.window.waveform
        self.assertFalse(window.spectrum.manual_area_button.isEnabled())
        self.assertFalse(window.region_manual.isEnabled())
        self.add_records()
        wave.set_view((.2, 1.4), (0., 12.))
        window.show_region_spectrum()
        self.settle()
        canvas = wave.size(), wave.mapToGlobal(QPoint()), wave.window, wave.trace_window
        panel_position = window.details_window.pos()
        QTest.mouseClick(window.spectrum.manual_area_button, Qt.MouseButton.LeftButton)
        self.settle()
        self.assertFalse(window.details_window.isVisible())
        self.assertTrue(window.region_mode_button.isChecked())
        rect = wave.plot_rect()
        start = QPoint(round(rect.left()+.15*rect.width()), round(rect.top()+.2*rect.height()))
        end = QPoint(round(rect.left()+.72*rect.width()), round(rect.top()+.7*rect.height()))
        from segd_imager.render.region_spectrum import analyze_region
        with patch('segd_imager.ui.spectrum.analyze_region', wraps=analyze_region) as calculate:
            QTest.mousePress(wave, Qt.MouseButton.LeftButton, pos=start)
            QTest.mouseMove(wave, end)
            calculate.assert_not_called()
            self.assertIsNone(wave.region)
            self.assertIsNotNone(wave.region_pixel_rect())
            QTest.mouseRelease(wave, Qt.MouseButton.LeftButton, pos=end)
            self.settle()
            calculate.assert_called_once()
        selection = wave.region
        self.assertEqual((selection.trace_start, selection.trace_stop), (1, 9))
        self.assertAlmostEqual(selection.time_start, .44, delta=.005)
        self.assertAlmostEqual(selection.time_end, 1.04, delta=.005)
        self.assertEqual((window.region_first.value(), window.region_last.value()), (2, 9))
        self.assertIsNotNone(window.spectrum.region_result)
        self.assertTrue(window.details_window.isVisible())
        self.assertEqual(window.details_window.pos(), panel_position)
        self.assertEqual((wave.size(), wave.mapToGlobal(QPoint()), wave.window, wave.trace_window), canvas)

    def test_existing_area_can_be_tilted_from_either_corner_and_recomputed_only_on_release(self):
        from segd_imager.render.region_spectrum import analyze_region

        self.add_records()
        window, wave = self.window, self.window.waveform
        wave.set_view((.2, 1.8), (0., 12.))
        original = RegionSelection(.55, .95, 2, 10)
        self.select_region(original)
        view = wave.window, wave.trace_window
        arrays = list(wave.preview.samples)
        self.assertTrue(window.spectrum.tilt_area_button.isVisible())
        QTest.mouseClick(window.spectrum.tilt_area_button, Qt.MouseButton.LeftButton)
        self.settle()
        self.assertTrue(wave.region_tilt_mode)
        self.assertFalse(window.details_window.isVisible())

        corner = wave.region_pixel_polygon()[1].toPoint()
        target = corner + QPoint(8, round(wave.plot_rect().height() * .10))
        with patch('segd_imager.ui.spectrum.analyze_region', wraps=analyze_region) as calculate:
            QTest.mousePress(wave, Qt.MouseButton.LeftButton, pos=corner)
            QTest.mouseMove(wave, target)
            calculate.assert_not_called()
            self.assertEqual(wave.region, original)
            draft = wave.region_pixel_polygon()
            self.assertGreater(draft[1].y(), draft[0].y())
            QTest.mouseRelease(wave, Qt.MouseButton.LeftButton, pos=target)
            self.settle()
            calculate.assert_called_once()

        tilted = wave.region
        self.assertGreater(tilted.right_time_shift_s, .1)
        self.assertEqual((tilted.time_start, tilted.time_end), (original.time_start, original.time_end))
        self.assertEqual((tilted.trace_start, tilted.trace_stop), (2, 10))
        self.assertEqual((wave.window, wave.trace_window), view)
        report = window.spectrum.report()
        self.assertEqual(report['region']['right_time_shift_s'], tilted.right_time_shift_s)
        self.assertEqual(report['analysis']['selection_shape'], 'tilted_gate')
        self.assertEqual(report['analysis']['used_trace_count'], 8)
        self.assertIn('Eğimli bölge', window.spectrum.caption.text())
        self.assertTrue(window.details_window.isVisible())
        self.assertEqual([id(a) for a in wave.preview.samples], [id(a) for a in arrays])

        right_gate = tilted.time_bounds_at(tilted.trace_stop)
        self.drag(wave.region_pixel_polygon()[0].toPoint(),
                  wave.region_pixel_polygon()[0].toPoint() + QPoint(0, round(wave.plot_rect().height() * .22)))
        tilted = wave.region
        self.assertLess(tilted.right_time_shift_s, 0.)
        self.assertAlmostEqual(tilted.time_end - tilted.time_start, .4)
        np.testing.assert_allclose(tilted.time_bounds_at(tilted.trace_stop), right_gate, atol=1e-14)
        window.escape_view()
        self.assertIsNone(wave.region)
        self.assertFalse(wave.region_tilt_mode)
        self.assertFalse(window.spectrum.tilt_area_button.isVisible())
        self.assertEqual((wave.window, wave.trace_window), view)

    def test_manual_window_can_be_redrawn_inside_previous_and_dragged_at_data_limits(self):
        self.add_records()
        window, wave = self.window, self.window.waveform
        wave.set_view((0., 2.399), (0., 12.))
        view = wave.window, wave.trace_window
        window.open_context('inceleme')
        window.area_selection.publish(RegionSelection(.2, 1.9, 1, 10), 'spectrum')
        window.region_manual.click()
        self.assertTrue(wave.region_mode)
        self.assertFalse(window.context_sidebar.isVisible())
        rect = wave.plot_rect()
        point = lambda x,y: QPoint(round(rect.left()+x*rect.width()), round(rect.top()+y*rect.height()))
        self.drag(point(.26,.30), point(.32,.34), Qt.KeyboardModifier.ShiftModifier)
        new = wave.region
        self.assertEqual((new.trace_start, new.trace_stop), (3, 4))
        self.assertLess(new.time_end-new.time_start, .11)
        self.assertGreater(new.time_end-new.time_start, .08)
        self.assertIsNotNone(window.spectrum.region_result)
        # Grab from outside this one-trace box and move it against both bounds.
        self.drag(point(.05,.04), point(.99,.98), Qt.KeyboardModifier.ControlModifier)
        moved = wave.region
        self.assertEqual((moved.trace_start, moved.trace_stop), (11, 12))
        self.assertAlmostEqual(moved.time_end, 2.4)
        self.assertAlmostEqual(moved.time_end-moved.time_start, new.time_end-new.time_start)
        self.assertEqual((wave.window, wave.trace_window), view)
        self.assertIsNotNone(window.spectrum.region_result)

    def test_rectangle_can_be_moved_and_resized_without_panning_or_touching_samples(self):
        self.add_records()
        window, wave = self.window, self.window.waveform
        wave.set_view((.2, 1.4), (0., 12.))
        self.select_region(RegionSelection(.5, 1., 2, 6))
        view, raw = (wave.window, wave.trace_window), [array.copy() for array in wave.preview.samples]
        rect = wave.region_pixel_rect()
        dx = round(wave.plot_rect().width()/12)
        self.drag(rect.center().toPoint(), rect.center().toPoint()+QPoint(dx, 15))
        moved = wave.region
        self.assertEqual(moved.trace_stop-moved.trace_start, 4)
        self.assertEqual(moved.trace_start, 3)
        self.assertAlmostEqual(moved.time_end-moved.time_start, .5)
        rect = wave.region_pixel_rect()
        start = QPoint(round(rect.right()), round(rect.center().y()))
        self.drag(start, start+QPoint(dx, 0))
        self.assertGreater(wave.region.trace_stop, moved.trace_stop)
        self.assertEqual(wave.region.trace_start, moved.trace_start)
        self.assertEqual((wave.region.time_start, wave.region.time_end), (moved.time_start, moved.time_end))
        self.assertEqual((wave.window, wave.trace_window), view)
        for actual, expected in zip(wave.preview.samples, raw):
            np.testing.assert_array_equal(actual, expected)

    def test_display_coordinates_and_p98_do_not_recompute_region_fft(self):
        self.add_records()
        window, wave = self.window, self.window.waveform
        self.select_region()
        result, curves = window.spectrum.region_result, window.spectrum.plot.curves
        with patch('numpy.fft.rfft', side_effect=AssertionError('Display coordinates repeated region FFT')):
            wave.set_view((.4, 1.2), (1., 10.))
            self.assertTrue(window.apply_gain_settings(GainParameters(),fixed_factor=1.75,method='fixed'))
            window.clip_spin.setValue(.7)
            self.assertTrue(window.apply_gain_settings(GainParameters(),method='legacy_trace'))
            self.assertTrue(window.apply_gain_settings(GainParameters(),method='off'))
            window.reference_lock.setChecked(not window.reference_lock.isChecked())
            window.close_context()
            self.settle()
        self.assertIs(window.spectrum.region_result, result)
        self.assertIs(window.spectrum.plot.curves, curves)

    def test_filter_change_refreshes_region_but_same_raw_reference_remains(self):
        self.add_records()
        window, wave = self.window, self.window.waveform
        self.select_region()
        before = window.spectrum.region_result
        raw_before = window.spectrum.plot.curves[1].copy()
        shown_before = window.spectrum.plot.curves[2].copy()
        selection = wave.region
        window.filter_controls.first.cosine_corners[1].setValue(30.)
        window.filter_controls.apply_button.click()
        self.settle()
        self.assertIsNot(window.spectrum.region_result, before)
        self.assertEqual(wave.region, selection)
        np.testing.assert_allclose(window.spectrum.plot.curves[1], raw_before)
        self.assertFalse(np.array_equal(window.spectrum.plot.curves[2], shown_before))

    def test_shot_and_trace_page_changes_clear_selection_and_stale_result(self):
        self.add_records(channels=205, count=2)
        window, wave = self.window, self.window.waveform
        self.select_region()
        uid = wave.preview.record_uid
        window.shot_next.click()
        self.wait_idle()
        self.settle()
        self.assertNotEqual(wave.preview.record_uid, uid)
        self.assertIsNone(wave.region)
        self.assertIsNone(window.spectrum.region_result)
        self.select_region()
        window.page_next.click()
        self.wait_idle()
        self.settle()
        self.assertEqual(wave.preview.trace_start, 96)
        self.assertIsNone(wave.region)
        self.assertIsNone(window.spectrum.region_result)

    def test_short_or_nonfinite_region_has_controlled_status_and_no_stale_curves(self):
        self.add_records()
        self.select_region()
        self.window.waveform.set_region(RegionSelection(.5, .505, 2, 8))
        self.settle()
        self.assertIsNone(self.window.spectrum.plot.curves)
        self.assertTrue(self.window.spectrum.plot.caption or self.window.region_status.text())
        path = self.root/'nonfinite.sgd'
        signal = np.sin(np.arange(2400)*.12)
        signal[700] = np.nan
        path.write_bytes(record(ffid=3, channels=3, values=tuple(signal), dt_us=1000))
        self.window.add_paths([path])
        self.wait_idle()
        row = next(i for i, entry in enumerate(self.window.entries) if entry.ffid == 3)
        self.window.table.setCurrentCell(row, 0)
        self.wait_idle()
        self.select_region(RegionSelection(.5, 1., 0, 3))
        self.assertIsNone(self.window.spectrum.plot.curves)
        self.assertFalse(self.qt_errors)

    def test_trace_scope_can_be_restored_without_losing_inspection_region(self):
        self.add_records()
        self.select_region()
        spectrum, wave = self.window.spectrum, self.window.waveform
        selection = wave.region
        spectrum.scope.setCurrentIndex(spectrum.scope.findData('trace'))
        spectrum.trace.setValue(4)
        self.settle()
        self.assertEqual(spectrum.scope.currentData(), 'trace')
        self.assertEqual(wave.selected_trace, 3)
        self.assertEqual(wave.region, selection)
        self.assertIsNotNone(spectrum.plot.curves)
        spectrum.scope.setCurrentIndex(spectrum.scope.findData('region'))
        self.settle()
        self.assertIsNotNone(spectrum.region_result)

    def test_region_show_restores_region_scope_and_empty_region_is_explicit(self):
        self.add_records()
        window, spectrum, wave = self.window, self.window.spectrum, self.window.waveform
        self.select_region()
        selection = wave.region
        spectrum.scope.setCurrentIndex(spectrum.scope.findData('trace'))
        self.settle()
        self.assertEqual(spectrum.scope.currentData(), 'trace')
        window.details_button.setChecked(False)
        window.region_show.click()
        self.settle()
        self.assertEqual(spectrum.scope.currentData(), 'region')
        self.assertEqual(wave.region, selection)
        self.assertIsNotNone(spectrum.region_result)
        self.assertIs(window.tabs.currentWidget(), spectrum)
        self.assertTrue(spectrum.isVisible())
        window.region_clear.click()
        self.settle()
        self.assertIsNone(wave.region)
        window.region_show.click()
        self.settle()
        self.assertEqual(spectrum.scope.currentData(), 'region')
        self.assertEqual(spectrum.report()['status'], 'empty')
        self.assertIsNone(spectrum.region_result)
        self.assertIsNone(spectrum.plot.curves)
        self.assertIn('Bölge', spectrum.plot.caption)

    def test_report_contains_region_identity_bounds_and_sample_provenance(self):
        self.add_records()
        self.select_region()
        path = self.root/'region-report.json'
        self.window.write_report(path)
        report = json.loads(path.read_text(encoding='utf-8'))
        spectrum = self.window.spectrum.report()
        serialized = json.dumps(spectrum, allow_nan=False)
        self.assertIn(self.window.selected.uid, serialized)
        self.assertIn('region', serialized)
        self.assertIn('0.5', serialized)
        self.assertTrue(any(word in serialized for word in ('sample_slice', 'sample_start', 'slices')))
        self.assertIn(spectrum, report['display'].values())
        self.assertFalse(report['samples_included'])
        self.assertFalse(report['display']['processing_applied'])

    def test_close_floating_spectrum_keeps_plot_size_and_reopens_cached_region(self):
        self.add_records()
        window,wave=self.window,self.window.waveform
        result=self.select_region()
        window.aspect_lock.setChecked(True)
        self.settle()
        region,preview=wave.region,wave.preview
        view=wave.window,wave.trace_window
        size=wave.size()
        with patch('numpy.fft.rfft',side_effect=AssertionError('Closing/reopening repeated FFT')):
            window.region_close.click()
            self.settle()
            self.assertFalse(window.tabs.isVisible())
            self.assertFalse(window.context_sidebar.isVisible())
            self.assertFalse(window.details_button.isChecked())
            self.assertFalse(wave.region_mode)
            self.assertEqual(wave.size(),size)
            self.assertEqual((wave.window,wave.trace_window),view)
            self.assertEqual(wave.region,region)
            self.assertIs(wave.preview,preview)
            self.assertIs(window.spectrum.region_result,result)
            window.open_context('inceleme')
            window.region_show.click()
            self.settle()
            self.assertTrue(window.spectrum.isVisible())
            self.assertIs(window.spectrum.region_result,result)
            window.spectrum.close_button.click()
            self.settle()
            self.assertFalse(window.tabs.isVisible())
            self.assertEqual(wave.region,region)

    def test_header_close_keeps_another_parameter_section_open(self):
        self.add_records()
        window=self.window
        self.select_region()
        window.open_context('filtre')
        self.settle()
        window.spectrum.close_button.click()
        self.settle()
        self.assertFalse(window.tabs.isVisible())
        self.assertTrue(window.context_sidebar.isVisible())
        self.assertEqual(window._context_key,'filtre')
        self.assertIsNotNone(window.waveform.region)
        self.assertFalse(window.waveform.region_mode)

    def test_close_in_fullscreen_remains_closed_after_escape(self):
        self.add_records()
        window,wave=self.window,self.window.waveform
        self.select_region()
        region=wave.region
        window.focus_button.setChecked(True)
        self.settle()
        window.show_region_spectrum()
        self.settle()
        self.assertTrue(window.isFullScreen())
        window.region_close.click()
        self.settle()
        QTest.keyClick(window,Qt.Key.Key_Escape)
        self.settle()
        self.assertTrue(window.isFullScreen())
        self.assertIsNone(wave.region)
        self.assertFalse(window.tabs.isVisible())
        QTest.keyClick(window,Qt.Key.Key_Escape)
        self.settle()
        self.assertFalse(window.isFullScreen())
        self.assertFalse(window.tabs.isVisible())
        self.assertFalse(window.context_sidebar.isVisible())
        self.assertFalse(window.details_button.isChecked())
        self.assertFalse(wave.region_mode)
        self.assertIsNone(wave.region)


if __name__ == '__main__':
    import unittest
    unittest.main()
