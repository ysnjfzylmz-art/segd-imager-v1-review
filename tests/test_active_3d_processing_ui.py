"""3D shot display operations follow indexed receiver lines and native samples."""
import hashlib
import json
import struct
from unittest.mock import patch

import numpy as np
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QAbstractSlider

from segd_imager.render.field_filter import FieldFilter, FilterRecipe
from segd_imager.render.gain import GainParameters
from tests.fixture_factory import record
from tests.test_comparison_ui import MainViewFixtureCase


CHANNELS_PER_LINE = 98


def multirate_shot():
    # SEG-D 3.1 §8.16 CSD and §8.18 THE1. Two scans repeat channel-set number 1.
    values = np.sin(np.arange(384) * .22) + .6 * np.sin(np.arange(384) * 2.4)
    shot = bytearray(record(ffid=701, scans=2, channels=CHANNELS_PER_LINE,
                            dt_us=1000, values=tuple(values)))
    second_csd = 192
    shot[second_csd + 23:second_csd + 26] = (4000).to_bytes(3, 'big')
    shot[second_csd + 8:second_csd + 12] = (len(values) * 4000).to_bytes(4, 'big')
    header_size, trace_bytes = 288, 52 + 4 * len(values)
    second_samples = struct.pack(f'>{len(values)}f', *(values * 100))
    for index in range(2 * CHANNELS_PER_LINE):
        offset = header_size + index * trace_bytes
        second = index >= CHANNELS_PER_LINE
        shot[offset + 20:offset + 23] = (200 if second else 100).to_bytes(3, 'big')
        station = 1100 + index % CHANNELS_PER_LINE
        shot[offset + 23:offset + 26] = station.to_bytes(3, 'big')
        if second:
            shot[offset + 52:offset + trace_bytes] = second_samples
    return shot


class Active3DProcessingTests(MainViewFixtureCase):
    def add_shot(self):
        source = self.root / 'multi-line.sgd'
        source.write_bytes(multirate_shot())
        self.window.set_display_preset('raw')
        self.window.add_paths([source])
        self.wait_idle()
        return source

    def test_bottom_trace_scroll_pans_a_loaded_3d_shot_without_reading(self):
        self.add_shot()
        window, wave = self.window, self.window.waveform
        window.all_traces_action.setChecked(True)
        self.wait_idle()
        preview = wave.preview
        self.assertTrue(window.trace_count.isVisible())
        self.assertTrue(window.trace_scroll.isVisible())
        navigator = window.trace_scroll.parentWidget()
        waveform_bottom = wave.mapTo(window, QPoint(0, wave.height())).y()
        self.assertEqual(navigator.mapTo(window, QPoint()).y(), waveform_bottom)
        self.assertLess(navigator.height(), 44)
        self.assertFalse(window.trace_scroll.isEnabled())
        self.assertEqual(window.trace_range.text(), '1–196 / 196')

        wave.set_view(time_window=(.05, .22))
        time_window = wave.window
        with patch.object(window, 'load_trace_page', side_effect=AssertionError('In-memory pan read a page')):
            window.trace_count.setValue(24)
            self.assertTrue(window.trace_scroll.isEnabled())
            self.assertEqual(window.trace_scroll.pageStep(), 24)
            window.trace_scroll.triggerAction(QAbstractSlider.SliderAction.SliderToMaximum)
            self.assertEqual(wave.trace_window, (172., 196.))
            self.assertEqual(window.trace_range.text(), '173–196 / 196')
            window.trace_scroll.triggerAction(QAbstractSlider.SliderAction.SliderSingleStepSub)
            self.assertEqual(wave.trace_window, (171., 195.))
            window.trace_scroll.triggerAction(QAbstractSlider.SliderAction.SliderToMinimum)
            self.assertEqual(wave.trace_window, (0., 24.))
        self.assertIs(wave.preview, preview)
        self.assertEqual(wave.window, time_window)

    def test_bottom_trace_scroll_crosses_pages_and_keeps_the_display_window(self):
        self.add_shot()
        window, wave = self.window, self.window.waveform
        recipe = FilterRecipe(FieldFilter('lowpass', (60.,), order=4))
        self.assertTrue(window.apply_filter_recipe(recipe))
        self.assertTrue(window.apply_gain_settings(GainParameters(), fixed_factor=2., method='fixed'))
        wave.set_view(time_window=(.05, .22))
        time_window = wave.window
        first_preview = wave.preview
        window.trace_count.setValue(24)
        scroll = window.trace_scroll
        self.assertFalse(scroll.hasTracking())
        self.assertEqual(scroll.maximum(), 172)

        scroll.setValue(80)
        self.wait_idle()
        self.assertIsNot(wave.preview, first_preview)
        self.assertEqual(window.trace_range.text(), '81–104 / 196')
        self.assertEqual(wave.window, time_window)
        self.assertEqual(wave.trace_window[1] - wave.trace_window[0], 24.)
        self.assertEqual(wave.gain, 2.)
        self.assertEqual(window.filter_controls.applied, recipe)
        self.assertIsNotNone(wave.field_filter_result)
        preview = wave.preview
        scroll.triggerAction(QAbstractSlider.SliderAction.SliderSingleStepAdd)
        self.assertEqual(window.trace_range.text(), '82–105 / 196')
        self.assertIs(wave.preview, preview)

        scroll.triggerAction(QAbstractSlider.SliderAction.SliderToMaximum)
        self.wait_idle()
        self.assertEqual(window.trace_range.text(), '173–196 / 196')
        self.assertEqual(window.trace_count.value(), 24)
        self.assertEqual(wave.window, time_window)
        scroll.triggerAction(QAbstractSlider.SliderAction.SliderToMinimum)
        self.wait_idle()
        self.assertEqual(window.trace_range.text(), '1–24 / 196')
        self.assertEqual(wave.trace_window, (0., 24.))
        self.assertEqual(wave.window, time_window)

    def test_page_keys_follow_receiver_lines_only_when_a_shot_panel_has_focus(self):
        self.add_shot()
        window, wave = self.window, self.window.waveform
        window.all_traces_action.setChecked(True)
        self.wait_idle()
        wave.set_view((.05, .22), (0., 24.))
        time_window = wave.window
        preview = wave.preview
        window.activateWindow()
        self.app.processEvents()
        QTest.mouseClick(wave, Qt.MouseButton.LeftButton, pos=wave.plot_rect().center().toPoint())
        self.assertTrue(wave.hasFocus())
        QTest.keyClick(wave, Qt.Key.Key_PageDown)
        self.assertEqual(wave.trace_window, (98., 122.))
        self.assertEqual(wave.window, time_window)
        self.assertIs(wave.preview, preview)
        QTest.keyClick(wave, Qt.Key.Key_PageUp)
        self.assertEqual(wave.trace_window, (0., 24.))

        window.shot_next.setFocus()
        QTest.keyClick(window.shot_next, Qt.Key.Key_PageDown)
        self.assertEqual((wave.trace_window, wave.window), ((0., 24.), time_window))

        window.open_processed_comparison(True)
        self.app.processEvents()
        raw = window.raw_waveform
        QTest.keyClick(wave, Qt.Key.Key_Tab)
        self.app.processEvents()
        self.assertTrue(raw.isVisible())
        QTest.mouseClick(raw, Qt.MouseButton.LeftButton, pos=raw.plot_rect().center().toPoint())
        self.assertTrue(raw.hasFocus())
        QTest.keyClick(raw, Qt.Key.Key_PageDown)
        self.assertEqual(wave.trace_window, (98., 122.))
        self.assertEqual(raw.trace_window, wave.trace_window)
        self.assertEqual(wave.window, time_window)
        QTest.keyClick(raw, Qt.Key.Key_PageDown, Qt.KeyboardModifier.ShiftModifier)
        self.assertGreater(wave.window[0], time_window[0])
        self.assertEqual(wave.trace_window, (98., 122.))

    def test_alt_p_and_alt_n_use_the_visible_shot_list_and_leave_menus_closed(self):
        self.add_records(count=3)
        window, wave = self.window, self.window.waveform
        window.table.setRowHidden(1, True)
        window.activateWindow()
        self.app.processEvents()
        QTest.mouseClick(wave, Qt.MouseButton.LeftButton, pos=wave.plot_rect().center().toPoint())
        self.assertEqual(window.selected.ffid, 1)
        wave.set_view(trace_window=(0., 4.))
        QTest.keyClick(wave, Qt.Key.Key_PageDown)
        self.assertEqual(wave.trace_window, (4., 8.))

        QTest.keyClick(wave, Qt.Key.Key_N, Qt.KeyboardModifier.AltModifier)
        self.wait_idle()
        self.assertEqual(window.selected.ffid, 3)
        self.assertFalse(window.application_menus['inceleme'].isVisible())
        QTest.keyClick(wave, Qt.Key.Key_P, Qt.KeyboardModifier.AltModifier)
        self.wait_idle()
        self.assertEqual(window.selected.ffid, 1)
        self.assertFalse(window.application_menus['inceleme'].isVisible())

    def test_filter_validates_off_page_rates_and_gain_covers_all_loaded_native_samples(self):
        self.add_shot()
        window, wave = self.window, self.window.waveform
        controls = window.filter_controls
        self.assertEqual(controls.intervals(), (.001, .004))
        self.assertEqual({trace.dt for trace in wave.preview.traces}, {.001})
        self.assertIn('2 alıcı hattı', window.trace_page_info.text())
        self.assertIn('bu sayfada 96 iz', controls.active.toolTip())

        old_recipe = controls.applied
        controls.set_draft(FilterRecipe(FieldFilter('lowpass', (200.,), order=4)))
        controls.apply_button.click()
        self.assertEqual(controls.applied, old_recipe)
        self.assertIn('125 Hz', controls.feedback.text())

        wave.set_view((.03, .12), (0., 6.))
        viewport = wave.window, wave.trace_window
        recipe = FilterRecipe(FieldFilter('lowpass', (60.,), order=4))
        controls.set_draft(recipe)
        controls.apply_button.click()
        self.assertEqual(controls.applied, recipe)
        parameters = GainParameters(curve_mode='exponential_db', rate_db_per_second=6.)
        self.assertTrue(window.apply_gain_settings(parameters, method='exponential_db'))
        self.assertEqual((wave.window, wave.trace_window), viewport)

        def check_trace(index):
            trace = wave.preview.traces[index]
            filtered = wave.display_samples[index]
            self.assertEqual(filtered.size, trace.nsamples)
            self.assertFalse(np.allclose(filtered, wave.preview.samples[index]))
            factors = 10. ** (6. * trace.dt * np.arange(filtered.size) / 20.)
            expected = (filtered - wave.centers[index]) * factors / wave.scale
            np.testing.assert_allclose(wave.render_amplitudes(index), expected, rtol=1e-12)

        check_trace(90)  # Outside both visible trace and time ranges.
        window.change_trace_page(1)
        self.wait_idle()
        self.assertEqual(wave.preview.trace_start, 96)
        self.assertEqual({row['sampling_hz'] for row in wave.field_filter_result.status['sampling_groups']},
                         {250., 1000.})
        self.assertEqual(wave.preview.traces[-1].receiver_line, 200.)
        self.assertEqual(wave.gain_status['selection_method'], 'exponential_db')
        check_trace(len(wave.preview.samples) - 1)

    def test_expanding_lines_waits_for_compatible_filter_and_keeps_gain(self):
        self.add_shot()
        window, wave = self.window, self.window.waveform
        window.line_count.setValue(1)
        self.wait_idle()
        recipe = FilterRecipe(FieldFilter('lowpass', (200.,), order=4))
        self.assertTrue(window.apply_filter_recipe(recipe))
        self.assertIsNotNone(wave.field_filter_result)
        self.assertTrue(window.apply_gain_settings(GainParameters(), fixed_factor=2., method='fixed'))

        window.show_all_receiver_lines()
        self.wait_idle()
        self.assertEqual(window.filter_controls.applied, recipe)
        self.assertIsNone(wave.field_filter_result)
        self.assertIs(wave.display_samples[-1], wave.preview.samples[-1])
        self.assertTrue(wave.center_dc)
        self.assertIn('Frekans filtresi bekliyor', window.filter_controls.active.text())
        self.assertIn('125 Hz', window.view_status.text())
        self.assertEqual(wave.gain_status['fixed_factor'], 2.)

        report = self.root / 'scope.json'
        window.write_report(report)
        scope = json.loads(report.read_text(encoding='utf-8'))['display']['processing_scope']
        self.assertEqual(scope['receiver_lines'], [100., 200.])
        self.assertEqual(scope['trace_count'], 196)
        self.assertEqual(scope['timed_loaded_trace_count'], 96)
        self.assertIn('125 Hz', scope['spectral_filter_block_reason'])

        window.line_count.setValue(1)
        self.wait_idle()
        self.assertIsNotNone(wave.field_filter_result)
        self.assertEqual(wave.field_filter_result.status['applied_segments'], 96)
        self.assertNotIn('bekliyor', window.filter_controls.active.text())

    def test_whole_shot_balancing_and_both_agcs_keep_group_references_separate(self):
        source = self.add_shot()
        original = hashlib.sha256(source.read_bytes()).digest()
        window, wave = self.window, self.window.waveform
        window.all_traces_action.setChecked(True)
        self.wait_idle()
        self.assertEqual(len(wave.preview.samples), 196)
        self.assertEqual(wave.mode, 'density')

        for method, parameters in (
                ('rms', GainParameters(balance_mode='rms')),
                ('agc_rms', GainParameters(agc_mode='rms', agc_window_ms=80.)),
                ('agc_mean_abs', GainParameters(agc_mode='mean_abs', agc_window_ms=80.))):
            with self.subTest(method=method):
                self.assertTrue(window.apply_gain_settings(parameters, method=method))
                details = wave.gain_status['per_trace']
                self.assertEqual([row['page_trace_index'] for row in details], list(range(196)))
                references = wave.gain_status['reference']['groups']
                self.assertEqual([(row['scan_type'], row['channel_set']) for row in references], [(1, 1), (2, 1)])
                for index, reference in ((0, references[0]), (195, references[1])):
                    source_values = wave.preview.samples[index]
                    line = wave.preview.traces[index].receiver_line
                    group_samples = (values for trace, values in zip(wave.preview.traces, wave.preview.samples)
                                     if trace.receiver_line == line)
                    pooled = np.concatenate([np.abs(values - values.mean()) for values in group_samples])
                    expected = np.percentile(pooled, 98)
                    self.assertAlmostEqual(reference['value'], expected, places=10)
                    self.assertEqual(details[index]['group_reference'], reference['value'])
                    self.assertFalse(source_values.flags.writeable)
                self.assertIn('2 kanal grubunda ayrı P98', window.gain_controls.status.toolTip())
        self.assertEqual(hashlib.sha256(source.read_bytes()).digest(), original)
