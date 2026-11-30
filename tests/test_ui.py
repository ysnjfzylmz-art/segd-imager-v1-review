import hashlib
from dataclasses import replace
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, get_ident
import time
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import numpy as np
from PySide6.QtTest import QTest
from PySide6.QtCore import QMimeData, QPoint, QPointF, Qt, QUrl
from PySide6.QtGui import QDragEnterEvent, QDragMoveEvent, QDropEvent, QWheelEvent
from PySide6.QtWidgets import QAbstractButton, QApplication, QPushButton, QMenuBar, QToolBar

from segd_imager.ui.app import MainWindow, configure_app
from segd_imager.render.gain import GainParameters
from segd_imager.render.field_filter import FilterRecipe
from segd_imager.render.preview_limits import ALL_TRACES_PREVIEW_LIMITS
from segd_imager.ui.waveform import envelope, prepare_native_display
from tests.fixture_factory import record, aa_record, rev3_optional_record, rev3_wide_mixed_record, REV3_OPTIONAL_TIME_ZERO


class UITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        configure_app(cls.app)

    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.window = MainWindow(fullscreen_on_load=False, all_traces_on_load=False)
        self.window.compare_button.setChecked(False)
        self.window.show()

    def tearDown(self):
        self.window.close()
        self.app.processEvents()
        self.tmp.cleanup()

    def wait_idle(self, timeout=15):
        deadline = time.monotonic() + timeout
        while True:
            self.app.processEvents()
            if not (self.window._workers or self.window._pending_paths):
                return
            self.assertLess(time.monotonic(), deadline, 'UI worker timeout')
            # Let Python preview workers run between GUI event-pump iterations.
            time.sleep(.005)

    def test_wide_rev31_record_loads_all_2400_traces_and_full_view(self):
        path = self.root/'wide.segd'
        path.write_bytes(record('3.1', '9058', channels=2400, values=(0., 1., -2.)*1000))
        self.window._all_traces_on_load = True
        self.window.add_paths([path])
        self.wait_idle(timeout=60)
        wave = self.window.waveform
        self.assertEqual((self.window.selected.revision, self.window.selected.format_code), ('3.1', '9058'))
        self.assertTrue(self.window.all_traces_action.isChecked())
        self.assertEqual((len(wave.preview.samples), wave.preview.total_traces), (2400, 2400))
        self.assertEqual((wave.preview.traces[0].number, wave.preview.traces[-1].number), (1, 2400))
        self.assertEqual(wave.trace_window, (0., 2400.))
        self.assertEqual(self.window.trace_count.value(), 2400)
        self.assertEqual(wave.mode, 'density')
        self.assertFalse(wave.grab().isNull())

    def test_multiline_rev31_scope_and_wide_preview(self):
        path = self.root / '3d.segd'
        samples = (0., 1., -2., 1.) * 8
        data = bytearray(record('3.1', '9058', channels=9000, values=samples))
        stride = 52 + 4 * len(samples)
        for index in range(9000):
            extension = 192 + index * stride + 20
            data[extension:extension + 3] = (100 + index // 3000).to_bytes(3, 'big')
            data[extension + 3:extension + 6] = (index % 3000 + 1).to_bytes(3, 'big')
        path.write_bytes(data)
        window = self.window
        window._all_traces_on_load = True
        window.add_paths([path])
        self.wait_idle(timeout=60)
        wave = window.waveform
        self.assertEqual(len(wave.preview.samples), 9000)
        self.assertEqual(window.line_count.value(), 3)
        self.assertTrue(window.all_traces_action.isChecked())
        self.assertIn('3/3 hat', window.line_info.text())

        window.line_count.setValue(1)
        window.line_start.setValue(2)
        self.wait_idle(timeout=60)
        self.assertEqual(wave.preview.receiver_lines, (101.,))
        self.assertEqual(wave.preview.total_traces, 3000)
        self.assertEqual([trace.number for trace in wave.preview.traces], list(range(3001, 6001)))
        self.assertEqual(wave.trace_window, (0., 3000.))
        self.assertIn('3000/9000 iz', window.line_info.text())
        self.assertEqual(len(window.selected.traces), 9000)

        preview = wave.preview
        window.density_colors.setCurrentIndex(window.density_colors.findData('gray'))
        self.assertIs(wave.preview, preview)
        self.assertEqual(wave.display_status['density_palette'], 'gray')
        self.assertEqual(window.raw_waveform.density_palette, 'gray')
        self.assertFalse(wave.grab().isNull())

        window.line_start.setValue(1)
        window.line_count.setValue(3)
        self.wait_idle(timeout=60)
        self.assertEqual(len(wave.preview.samples), 9000)
        self.assertIsNone(wave.preview.receiver_lines)

    def test_shot_preview_cache_reuses_decodes_and_rejects_changed_source(self):
        paths = [self.root / f'{ffid}.segd' for ffid in (1, 2)]
        for ffid, path in enumerate(paths, 1):
            path.write_bytes(record(ffid=ffid))
        window = self.window
        window.add_paths(paths)
        self.wait_idle()
        first = window.waveform.preview
        window.move_record(1)
        self.wait_idle()
        with patch('segd_imager.ui.app.read_preview', side_effect=AssertionError('cached read')):
            window.move_record(-1)
            self.wait_idle()
            self.assertIs(window.waveform.preview, first)

        window.move_record(1)
        self.wait_idle()
        paths[0].write_bytes(record(ffid=3, channels=5))
        window.move_record(-1)
        self.wait_idle()
        self.assertIsNone(window.waveform.preview)
        self.assertIn('Kaynak değişti', window.waveform.message)

    def test_cached_ffid_reuses_frame_until_display_parameters_change(self):
        paths = [self.root / f'{ffid}.segd' for ffid in (1, 2)]
        for ffid, path in enumerate(paths, 1):
            path.write_bytes(record(ffid=ffid, values=(0., 1., -2., 2.) * 10))
        window = self.window
        window.add_paths(paths)
        self.wait_idle()
        wave = window.waveform
        initial = wave.grab().toImage()
        window.move_record(1)
        self.wait_idle()
        painted = []
        draw = wave._paint_frame

        def record_paint(painter):
            if wave.preview is not None:
                painted.append(wave.preview.record_uid)
            draw(painter)

        with patch.object(wave, '_paint_frame', side_effect=record_paint):
            window.move_record(-1)
            self.wait_idle()
            self.assertEqual(wave.grab().toImage(), initial)
            self.assertEqual(painted, [])
            wave.set_clip(.5)
            self.assertNotEqual(wave.grab().toImage(), initial)
            self.assertEqual(painted, [window.selected.uid])

    def test_pending_adjacent_prefetch_is_promoted_to_selected_ffid(self):
        paths = [self.root / f'{ffid}.segd' for ffid in (1, 2)]
        for ffid, path in enumerate(paths, 1):
            path.write_bytes(record(ffid=ffid))
        window = self.window
        window._all_traces_on_load = True
        window.add_paths(paths)
        self.wait_idle()
        window._prefetch_timer.stop()
        unblock = Event()
        threads = []
        from segd_imager.io.segd.reader import read_preview

        def delayed_read(*args, **kwargs):
            if not unblock.wait(4):
                raise TimeoutError('Test could not release the prefetch.')
            return read_preview(*args, **kwargs)

        def track_preparation(*args, **kwargs):
            threads.append(get_ident())
            return prepare_native_display(*args, **kwargs)

        with (patch('segd_imager.ui.app.read_preview', side_effect=delayed_read) as read,
              patch('segd_imager.ui.app.prepare_native_display', side_effect=track_preparation)):
            window.prefetch_neighbor()
            token = window._prefetch[0]
            try:
                self.assertEqual(window.waveform.preview.record_uid, window.selected.uid)
                window.move_record(1)
                self.assertEqual(window._preview_token, token)
            finally:
                unblock.set()
            self.wait_idle()
            self.assertEqual(read.call_count, 1)
            self.assertTrue(threads and all(thread != get_ident() for thread in threads))
        self.assertEqual(window.selected.ffid, 2)
        self.assertEqual(window.waveform.preview.record_uid, window.selected.uid)

    def test_automatic_over_budget_pages_use_wide_capacity_and_keep_order(self):
        path = self.root/'paged_wide.segd'
        path.write_bytes(record('3.0', channels=280))
        self.window._all_traces_on_load = True
        budget = replace(ALL_TRACES_PREVIEW_LIMITS, preview_bytes=130*6*8)
        with patch('segd_imager.ui.app.ALL_TRACES_PREVIEW_LIMITS', budget):
            self.window.add_paths([path])
            self.wait_idle()
            self.assertFalse(self.window.all_traces_action.isEnabled())
            self.assertIn('Sayfalı görünüm', self.window.trace_page_info.text())
            for first, last in ((1, 130), (131, 260), (261, 280)):
                traces = self.window.waveform.preview.traces
                self.assertEqual([trace.number for trace in traces], list(range(first, last+1)))
                if last < 280:
                    self.window.page_next.click()
                    self.wait_idle()
            self.window.page_previous.click()
            self.wait_idle()
            self.assertEqual(self.window.waveform.preview.trace_start, 130)

    def test_async_open_order_navigation_filter_gain_and_readonly(self):
        paths = [self.root/name for name in ('shot10.segd', 'shot2.segd')]
        for p in paths:
            p.write_bytes(record(ffid=10 if '10' in p.name else 2))
        before = [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]
        self.window.add_paths(paths)
        self.wait_idle()
        self.assertEqual([r.ffid for r in self.window.entries], [2, 10])
        self.assertEqual(self.window.selected.ffid, 2)
        self.assertIsNotNone(self.window.waveform.preview)
        data = self.window.waveform.preview.samples[0].copy()
        self.assertTrue(self.window.apply_gain_settings(GainParameters(),fixed_factor=5.,method='fixed'))
        self.app.processEvents()
        np.testing.assert_array_equal(self.window.waveform.preview.samples[0], data)
        self.window.move_record(1)
        self.wait_idle()
        self.assertEqual(self.window.selected.ffid, 10)
        self.window.search.setText('shot2')
        self.wait_idle()
        self.assertEqual(self.window.selected.ffid, 2)
        self.assertTrue(self.window.table.isRowHidden(1))
        self.window.add_paths(paths)
        self.assertEqual(len(self.window.entries), 2)
        self.assertEqual(before, [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths])

    def test_shot_list_drops_local_files_and_uses_copy(self):
        paths = [self.root/'shot10.SEGD', self.root/'shot2.sgd']
        for path, ffid in zip(paths, (10, 2)):
            path.write_bytes(record(ffid=ffid))
        window = self.window
        window.list_button.click()
        self.app.processEvents()
        self.assertTrue(window.table.isVisible())
        viewport = window.table.viewport()
        pos = QPointF(10, 15)
        buttons = Qt.MouseButton.LeftButton
        modifiers = Qt.KeyboardModifier.NoModifier
        actions = Qt.DropAction.CopyAction | Qt.DropAction.MoveAction

        remote = QMimeData()
        remote.setUrls([QUrl('https://example.invalid/shot.segd')])
        enter = QDragEnterEvent(pos, actions, remote, buttons, modifiers)
        self.app.sendEvent(viewport, enter)
        self.assertFalse(enter.isAccepted())

        mime = QMimeData()
        mime.setUrls([QUrl.fromLocalFile(str(path)) for path in paths])
        enter = QDragEnterEvent(pos, actions, mime, buttons, modifiers)
        move = QDragMoveEvent(pos, actions, mime, buttons, modifiers)
        drop = QDropEvent(pos, actions, mime, buttons, modifiers)
        for event in (enter, move, drop):
            self.app.sendEvent(viewport, event)
            self.assertTrue(event.isAccepted())
            self.assertEqual(event.dropAction(), Qt.DropAction.CopyAction)
        self.wait_idle()
        self.assertEqual([shot.ffid for shot in window.entries], [2, 10])
        self.assertTrue(all(path.is_file() for path in paths))

    def test_shot_list_removes_selected_records_and_can_restore_them(self):
        source = self.root/'multi.segd'
        raw = b''.join(record(ffid=i) for i in range(1, 4))
        source.write_bytes(raw)
        window = self.window
        window.list_button.click()
        self.assertFalse(window.list_remove_button.isEnabled())

        def add_source():
            with patch('segd_imager.ui.app.QFileDialog.getOpenFileNames', return_value=([str(source)], '')):
                window.list_add_button.click()
            self.wait_idle()

        add_source()
        table = window.table
        viewport = table.viewport()
        for row, modifiers in ((0, Qt.KeyboardModifier.NoModifier), (1, Qt.KeyboardModifier.ControlModifier)):
            point = table.visualItemRect(table.item(row, 0)).center()
            QTest.mouseClick(viewport, Qt.MouseButton.LeftButton, modifiers, point)
        self.assertEqual([shot.ffid for shot in window.selected_shots()], [1, 2])
        window.list_remove_button.click()
        self.wait_idle()
        self.assertEqual([shot.ffid for shot in window.entries], [3])
        self.assertEqual(window.selected.ffid, 3)
        self.assertEqual(window.waveform.preview.record_uid, window.selected.uid)
        self.assertEqual(source.read_bytes(), raw)

        window.reload_sources()
        self.wait_idle()
        self.assertEqual([shot.ffid for shot in window.entries], [3])
        window.list_remove_button.click()
        self.wait_idle()
        self.assertEqual(window.entries, [])
        self.assertIsNone(window.selected)
        self.assertIsNone(window.waveform.preview)
        self.assertFalse(window.list_remove_button.isEnabled())

        add_source()
        self.assertEqual([shot.ffid for shot in window.entries], [1, 2, 3])
        self.assertEqual(source.read_bytes(), raw)

    def test_unsupported_error_visible_report_protects_input(self):
        source = self.root/'bad.json'
        source.write_bytes(b'not-segd')
        self.window.add_paths([source])
        self.wait_idle()
        self.assertIsNone(self.window.selected)
        self.assertEqual(len(self.window.entries), 1)
        self.assertIn('TruncatedRecord', self.window.diagnostics.toPlainText())
        self.assertIsNone(self.window.waveform.preview)
        with self.assertRaises(ValueError):
            self.window.write_report(source)
        self.assertEqual(source.read_bytes(), b'not-segd')
        report = self.root/'report.json'
        self.window.write_report(report)
        result = json.loads(report.read_text(encoding='utf-8'))
        self.assertEqual(len(result['inspections'][0]['errors']), 1)
        self.assertFalse(result['samples_included'])

    def test_long_rev30_trace_is_visible_at_its_native_time_on_each_page(self):
        source = self.root/'long.segd'
        values = np.zeros(60_000)
        values[50_000], values[-1] = -8., 12.
        source.write_bytes(record(revision='3.0', channels=2, values=values))
        self.window.add_paths([source])
        self.wait_idle()
        wave = self.window.waveform
        self.assertEqual(wave.extent, (0., 119.998))
        self.assertFalse(wave.preview.truncated_samples)
        self.assertEqual(self.window.spectrum.report()['analysis']['sample_count'], 60_000)
        wave.set_view((99.5, 100.5))
        rect = wave.plot_rect()
        self.assertEqual(wave.sample_at(QPointF(rect.left() + rect.width()/4, rect.center().y())), (0, 50_000))
        self.assertEqual(wave.preview.samples[0][50_000], -8.)
        self.assertTrue(self.window.apply_gain_settings(GainParameters(curve_mode='power'), method='power'))
        self.assertEqual(wave.gain_status['per_trace'][0]['loaded_sample_count'], 60_000)
        self.window.load_trace_page(1)
        self.wait_idle()
        self.assertEqual(wave.preview.trace_start, 1)
        self.assertFalse(wave.preview.truncated_samples)
        self.assertEqual(wave.preview.samples[0][-1], 12.)

    def test_untimed_edited_trace_retains_its_slot_without_a_timed_value(self):
        source = self.root/'untimed.segd'
        source.write_bytes(rev3_optional_record(timestamps=(REV3_OPTIONAL_TIME_ZERO + 1125, 0), trace_edits=(0, 3)))
        self.window.add_paths([source])
        self.wait_idle()
        wave = self.window.waveform
        self.assertEqual(wave.extent[0], .001125)
        self.assertEqual(wave.trace_window, (0., 2.))
        self.assertEqual(wave.display_status['untimed_trace_positions'], [1])
        self.assertIn('Başlangıç zamanı bilinmeyen 1 iz', self.window.sample_info.text())
        self.assertEqual(wave.display_samples[1].size, 0)
        np.testing.assert_array_equal(wave.preview.samples[1], np.zeros(6))
        rect = wave.plot_rect()
        self.assertIsNone(wave.sample_at(QPointF(rect.left() + rect.width()*.75, rect.center().y())))
        self.window.spectrum.trace.setValue(2)
        self.assertIn('başlangıç zamanı bilinmiyor', self.window.spectrum.report()['error'])

    def test_trace_page_badge_reports_loaded_range_and_complete_zero_traces(self):
        source = self.root/'paged.segd'
        raw = bytearray(record(revision='3.0', channels=101))
        trace_size = 20 + 32 + 6 * 4
        for ordinal in range(96, 101):
            start = 192 + ordinal * trace_size
            raw[start + 11] = 3
            raw[start + 52:start + trace_size] = bytes(6 * 4)
        source.write_bytes(raw)
        self.window.add_paths([source])
        self.wait_idle()
        wave = self.window.waveform
        self.assertEqual(self.window.trace_page_info.text(), 'Sismik iz 1–96 / 101')
        self.assertIn('İz sayısı: 101 · Sismik: 101 · Sismik dışı: 0', self.window.info.toPlainText())
        self.assertIn('Düzenleme işaretli iz (kod 3): 5', self.window.info.toPlainText())
        wave.set_view(trace_window=(10, 20))
        self.assertIn('Kanallar 11–20 / 101', self.window.viewport_info.text())
        self.assertEqual(self.window.trace_page_info.text(), 'Sismik iz 1–96 / 101')

        self.window.page_next.click()
        self.assertFalse(self.window.page_next.isEnabled())
        self.wait_idle()
        self.assertEqual(self.window.trace_page_info.text(), 'Sismik iz 97–101 / 101 · 5 iz tümüyle sıfır')
        self.assertEqual([trace.number for trace in wave.preview.traces], list(range(97, 102)))
        self.assertEqual(wave.trace_window, (0., 5.))
        np.testing.assert_array_equal(wave.preview.samples, np.zeros((5, 6)))

        self.window.page_previous.click()
        self.wait_idle()
        self.assertEqual(self.window.trace_page_info.text(), 'Sismik iz 1–96 / 101')

        self.window.page_start.setValue(97)
        self.window.page_start.editingFinished.emit()
        self.wait_idle()
        self.assertEqual(wave.preview.trace_start, 96)
        self.window.page_previous.click()
        self.wait_idle()
        self.assertEqual(wave.preview.trace_start, 0)
        self.assertEqual(source.read_bytes(), raw)

    def test_default_full_record_view_shows_every_seismic_trace(self):
        source = self.root/'wide.segd'
        raw = rev3_wide_mixed_record()
        source.write_bytes(raw)
        self.window.close()
        self.window = MainWindow(fullscreen_on_load=False)
        self.window.set_display_preset('qc')
        self.window.show()
        self.window.add_paths([source])
        self.wait_idle()

        wave = self.window.waveform
        self.assertTrue(self.window.all_traces_action.isChecked())
        self.assertEqual(wave.trace_window, (0., 680.))
        self.assertEqual(wave.window, (0., 5.998))
        self.assertEqual(wave.mode, 'density')
        report = wave.viewport_report()
        self.assertEqual(report['horizontal_axis'], 'station')
        self.assertEqual(report['vertical_axis'], 'time_ms')
        self.assertEqual([trace.number for trace in wave.preview.traces], list(range(1, 681)))
        self.assertEqual([trace.receiver_station for trace in wave.preview.traces],
                         [station for station in range(1886, 2568) if station not in (2226, 2227)])
        self.assertEqual({trace.receiver_line for trace in wave.preview.traces}, {317.})
        self.assertEqual(wave.preview.total_traces, 680)
        self.assertFalse(wave.preview.truncated_samples)
        self.assertIn('1–680 / 680', self.window.trace_page_info.text())
        self.assertFalse(self.window.page_start.isEnabled())
        self.assertFalse(self.window.page_next.isEnabled())
        self.assertFalse(self.window.page_previous.isEnabled())
        self.assertFalse(wave.preview.samples[-1].flags.writeable)
        np.testing.assert_array_equal(wave.preview.samples[-1][[0, 1, -1]], [680., -680., 170.])

        rect = wave.plot_rect()
        last = QPointF(rect.right() - rect.width()/1360, rect.bottom())
        self.assertEqual(wave.sample_at(last), (679, 2999))

        drawing = self.window.display_mode
        preview = wave.preview
        self.assertTrue(drawing.isEnabled())
        for mode in ('wtva', 'density', 'wiggle'):
            with self.subTest(drawing_mode=mode):
                drawing.setCurrentIndex(drawing.findData(mode))
                self.assertEqual(wave.mode, mode)
                self.assertIs(wave.preview, preview)
                self.assertEqual(wave.trace_window, (0., 680.))
                self.assertEqual(wave.window, (0., 5.998))
                self.assertEqual(wave.sample_at(last), (679, 2999))

        self.window.all_traces_action.trigger()
        self.wait_idle()
        self.assertEqual(wave.preview.trace_start, 0)
        self.assertEqual(len(wave.preview.traces), 96)
        self.assertEqual(wave.mode, 'wiggle')
        self.window.page_next.click()
        self.wait_idle()
        self.assertEqual(wave.preview.trace_start, 96)

        self.window.all_traces_action.trigger()
        self.wait_idle()
        self.assertEqual(wave.trace_window, (0., 680.))
        self.assertEqual(wave.mode, 'wiggle')
        self.window.all_traces_action.trigger()
        self.wait_idle()
        self.assertEqual(wave.preview.trace_start, 96)
        self.assertEqual(len(wave.preview.traces), 96)

        second = self.root/'z_tiny.segd'
        second.write_bytes(record(revision='3.0', ffid=308, channels=2))
        self.window.add_paths([second])
        self.wait_idle()
        self.window.move_record(1)
        self.wait_idle()
        self.assertEqual(self.window.selected.ffid, 308)
        self.assertTrue(self.window.all_traces_action.isChecked())
        self.assertEqual(wave.trace_window, (0., 2.))
        self.assertEqual(wave.window, (0., .01))
        self.assertEqual(source.read_bytes(), raw)

    def test_rapid_selection_ignores_stale_previews(self):
        source = self.root/'multi.segd'
        source.write_bytes(b''.join(record(ffid=i) for i in range(1, 5)))
        self.window.add_paths([source])
        self.wait_idle()
        for i in (1, 3, 0, 2):
            self.window.table.setCurrentCell(i, 0)
        self.wait_idle()
        self.assertEqual(self.window.selected.ffid, 3)
        self.assertEqual(self.window.waveform.preview.record_uid, self.window.selected.uid)

    def test_reload_changed_file(self):
        source = self.root/'changing.segd'
        source.write_bytes(record(ffid=1))
        self.window.add_paths([source])
        self.wait_idle()
        source.write_bytes(record(ffid=99, channels=1))
        self.window.reload_sources()
        self.wait_idle()
        self.assertEqual(len(self.window.entries), 1)
        self.assertEqual(self.window.entries[0].ffid, 99)
        self.assertEqual(self.window.selected.ffid, 99)
        self.assertEqual(self.window.waveform.preview.record_uid, self.window.selected.uid)

    def test_rev1_profile_change_retries_and_display_centering_is_readonly(self):
        source = self.root/'aa.sgd'
        values = (100.,101.,98.,103.5,99.,100.)
        source.write_bytes(aa_record(channels=2, values=values))
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        self.window.add_paths([source])
        self.wait_idle()
        self.assertIsNone(self.window.selected)
        self.assertIn('ProfileRequired',self.window.diagnostics.toPlainText())
        self.window.set_reader_profile('aa-rev1-8058')
        self.wait_idle()
        self.assertEqual(self.window.selected.revision,'1.0')
        self.assertIn('Deniz',self.window.notice.text())
        preview = self.window.waveform.preview
        np.testing.assert_array_equal(preview.samples[0],values)
        self.assertAlmostEqual(self.window.waveform.centers[0],sum(values)/len(values))
        centered_scale = self.window.waveform.scale
        self.assertTrue(self.window.apply_filter_recipe(FilterRecipe(None, None)))
        self.assertEqual(self.window.waveform.centers,[0.,0.])
        self.assertGreater(self.window.waveform.scale,centered_scale*10)
        self.assertTrue(self.window.apply_filter_recipe(FilterRecipe()))
        np.testing.assert_array_equal(self.window.waveform.preview.samples[0],values)
        self.assertEqual(digest,hashlib.sha256(source.read_bytes()).hexdigest())
        self.window.set_reader_profile('auto')
        self.wait_idle()
        self.assertIsNone(self.window.waveform.preview)

    def test_display_envelope_preserves_impulses_and_nan_gap(self):
        a = np.zeros(1000)
        a[9], a[777], a[500] = 9., -7., np.nan
        before = a.copy()
        bins = envelope(a, 10)
        self.assertEqual(max(b[3] for b in bins), 9.)
        self.assertEqual(min(b[2] for b in bins), -7.)
        np.testing.assert_array_equal(a, before)

    def test_demo_and_screenshot(self):
        self.window.load_demo()
        self.wait_idle()
        self.assertEqual(len(self.window.entries), 3)
        self.assertIn('SENTETİK', self.window.notice.text())
        self.assertEqual(len(self.window.waveform.preview.samples), 36)
        self.app.processEvents()
        output = Path(__file__).resolve().parents[1]/'docs/milestones/M2-context-panel'
        output.mkdir(parents=True, exist_ok=True)
        self.assertTrue(self.window.grab().save(str(output/'GUI_SINGLE_SYNTHETIC.png')))

    def test_inspection_preset_spectrum_zoom_and_report_provenance(self):
        t=np.arange(2000)*.001
        a=100+10*np.sin(2*np.pi*2*t)+np.sin(2*np.pi*60*t)
        source=self.root/'aa.sgd'
        source.write_bytes(aa_record(channels=2,values=tuple(a)))
        digest=hashlib.sha256(source.read_bytes()).hexdigest()
        self.window.set_reader_profile('aa-rev1-8058')
        self.window.add_paths([source])
        self.wait_idle()
        before=self.window.waveform.preview.samples[0].copy()
        self.window.set_display_preset('inspection')
        self.app.processEvents()
        self.assertEqual(self.window.waveform.mode,'density')
        self.assertFalse(self.window.waveform.per_trace)
        self.assertEqual(self.window._applied_gain_method,'off')
        self.assertIsNone(self.window.waveform.display_status['error'])
        self.assertIsNotNone(self.window.spectrum.plot.curves)
        self.assertGreater(self.window.waveform.display_status['edge_samples'],0)
        self.window.show_first_second()
        self.assertAlmostEqual(self.window.waveform.window[1]-self.window.waveform.window[0],1.)
        report=self.root/'display_report.json'
        self.window.write_report(report)
        provenance=json.loads(report.read_text(encoding='utf-8'))['display']
        self.assertEqual(provenance['corners_hz'],[10.,15.,180.,240.])
        self.assertFalse(provenance['processing_applied'])
        filters = self.window.filter_controls
        previous = self.window.waveform.display_samples[0]
        filters.first.cosine_corners[-1].setValue(600.)
        filters.apply_button.click()
        self.assertIn('Nyquist', filters.feedback.text())
        self.assertIs(self.window.waveform.display_samples[0], previous)
        self.window.set_display_preset('raw')
        np.testing.assert_array_equal(self.window.waveform.preview.samples[0],before)
        np.testing.assert_array_equal(self.window.waveform.display_samples[0],before)
        self.assertEqual(digest,hashlib.sha256(source.read_bytes()).hexdigest())

    def test_compact_layout_focus_panels_and_scroll_extents(self):
        self.window.single_trace_pitch.setCurrentIndex(self.window.single_trace_pitch.findData(None))
        self.window.resize(1366,768)
        buttons = self.window.navigation_toolbar.findChildren(QAbstractButton)
        self.assertTrue({'Tüm izler', '+', '−'}.isdisjoint(button.text() for button in buttons))
        action = self.window.all_traces_action
        self.assertNotIn(action, self.window.navigation_toolbar.actions())
        self.assertIn(action, self.window.application_menus['gorunum'].actions())
        self.assertFalse(action.isEnabled())
        self.window.load_demo()
        self.wait_idle()
        wave = self.window.waveform
        self.assertEqual(self.window.size().toTuple(),(1366,768))
        self.assertGreaterEqual(wave.plot_rect().height(),400)
        self.assertGreaterEqual(wave.plot_rect().width(),850)
        self.assertFalse(self.window.settings_panel.isVisible())
        self.assertFalse(self.window.navigator.isVisible())
        self.assertFalse(self.window.tabs.isVisible())
        self.assertTrue(action.isEnabled())
        time_window, trace_window = wave.window, wave.trace_window
        center = wave.plot_rect().center()

        def wheel(delta):
            self.app.sendEvent(wave, QWheelEvent(center, center, QPoint(), QPoint(0, delta),
                                                Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
                                                Qt.ScrollPhase.NoScrollPhase, False))

        wheel(120)
        self.assertLess(wave.window[1] - wave.window[0], time_window[1] - time_window[0])
        self.assertLess(wave.trace_window[1] - wave.trace_window[0], trace_window[1] - trace_window[0])
        wheel(-120)
        np.testing.assert_allclose(wave.window, time_window, rtol=0, atol=1e-12)
        np.testing.assert_allclose(wave.trace_window, trace_window, rtol=0, atol=1e-12)
        selected = self.window.selected.uid
        self.window.settings_button.setChecked(True)
        self.window.details_button.setChecked(True)
        self.app.processEvents()
        self.window.focus_button.setChecked(True)
        self.app.processEvents()
        self.assertFalse(self.window.navigator.isVisible())
        self.assertTrue(self.window.settings_panel.isVisible())
        self.assertTrue(self.window.tabs.isVisible())
        self.assertTrue(self.window.isFullScreen())
        # Offscreen Qt can expose an 800 px primary screen. Full screen is a
        # window state, and the plot must use the available width rather than
        # requiring a physical monitor wider than 1100 px.
        self.assertGreater(wave.plot_rect().width(),self.window.width()*.45)
        self.window.focus_button.setChecked(False)
        self.app.processEvents()
        self.assertTrue(self.window.settings_panel.isVisible())
        self.assertTrue(self.window.tabs.isVisible())
        self.assertEqual(self.window.selected.uid,selected)
        self.window.settings_button.setChecked(False)
        self.window.details_button.setChecked(False)
        self.app.processEvents()
        wave.set_view((.2,.8),(3.25,15.25))
        self.window.time_scroll.setValue(100000)
        self.window.trace_scroll.setValue(100000)
        self.assertAlmostEqual(wave.window[1],wave.extent[1])
        self.assertAlmostEqual(wave.trace_window[1],len(wave.preview.samples))
        self.window.time_scroll.setValue(0)
        self.window.trace_scroll.setValue(0)
        self.assertAlmostEqual(wave.window[0],wave.extent[0])
        self.assertEqual(wave.trace_window[0],0.)
        self.window.aspect_lock.setChecked(True)
        report = self.root/'viewport.json'
        self.window.write_report(report)
        view = json.loads(report.read_text(encoding='utf-8'))['display']['viewport']
        self.assertTrue(view['aspect_locked'])
        self.assertEqual(view['trace_edge_indices'],list(wave.trace_window))
        self.assertEqual(view['horizontal_unit'],'ordinal_trace_cell_not_distance')
        wave.aspect_limited = True
        self.window.aspect_lock.setChecked(False)
        self.assertFalse(wave.aspect_limited)
        self.assertNotIn('Oran: veri sınırında',self.window.viewport_info.text())

    def test_fullscreen_toolbars_escape_and_floating_window_state(self):
        self.window.resize(1366,768)
        self.window.load_demo()
        self.wait_idle()
        self.window.settings_button.setChecked(True)
        self.app.processEvents()
        original_size=self.window.size()
        self.assertFalse(self.window.isFullScreen())
        self.assertFalse(self.window.navigator.isVisible())
        self.assertFalse(self.window.tabs.isVisible())
        self.window.activateWindow()
        self.window.setFocus()
        self.app.processEvents()

        QTest.keyClick(self.window,Qt.Key.Key_F11)
        self.app.processEvents()
        self.assertTrue(self.window.isFullScreen())
        self.assertTrue(self.window.focus_button.isChecked())
        self.assertFalse(self.window.navigator.isVisible())
        self.assertTrue(self.window.settings_panel.isVisible())
        self.assertFalse(self.window.tabs.isVisible())
        self.assertTrue(self.window.heading.isVisible())
        self.assertIn(str(self.window.selected.ffid),self.window.heading.text())
        toolbar = self.window.navigation_toolbar
        self.assertIsInstance(toolbar, QToolBar)
        self.assertTrue(toolbar.isVisible())
        self.assertEqual(self.window.toolBarArea(toolbar), Qt.ToolBarArea.TopToolBarArea)
        self.assertIsNone(self.window.findChild(QToolBar, 'shotRecordInfo'))
        self.assertLessEqual(self.window.centralWidget().geometry().top() - toolbar.geometry().bottom(), 2)

        # Categories remain above the plot and controls open in the tool window.
        for toolbar,controls in ((self.window.filter_toolbar,
                                  (self.window.filter_controls.first.mode, self.window.filter_controls.second.mode)),
                                 (self.window.gain_toolbar,(self.window.gain,self.window.clip_spin))):
            self.select_control_toolbar(toolbar)
            self.assertTrue(toolbar.isVisible())
            for control in controls:
                self.assertTrue(toolbar.isAncestorOf(control))
                self.assertTrue(control.isEnabled())
        for control in (self.window.list_button,self.window.shot_previous,self.window.shot_next):
            self.assertTrue(self.window.navigation_toolbar.isAncestorOf(control))

        self.window.list_button.setChecked(True)
        self.window.details_button.setChecked(True)
        self.app.processEvents()
        self.assertTrue(self.window.navigator.isVisible())
        self.assertTrue(self.window.tabs.isVisible())
        self.window.list_button.setChecked(False)
        self.app.processEvents()
        self.assertFalse(self.window.navigator.isVisible())

        self.window.activateWindow()
        self.window.setFocus()
        self.app.processEvents()
        QTest.keyClick(self.window,Qt.Key.Key_Escape)
        self.app.processEvents()
        self.assertFalse(self.window.isFullScreen())
        self.assertFalse(self.window.focus_button.isChecked())
        self.assertEqual(self.window.size(),original_size)
        self.assertFalse(self.window.navigator.isVisible())
        self.assertFalse(self.window.list_button.isChecked())
        self.assertFalse(self.window.settings_panel.isVisible())
        self.assertFalse(self.window.settings_button.isChecked())
        self.assertTrue(self.window.tabs.isVisible())
        self.assertTrue(self.window.details_button.isChecked())

    def select_control_toolbar(self, toolbar):
        for key,page in self.window.context_pages.items():
            if page is toolbar or page.isAncestorOf(toolbar):
                self.window.open_context(key)
                self.app.processEvents()
                return
        self.fail(f'No context category contains {toolbar.objectName()}')

    def test_grouped_categories_default_canvas_and_tool_window_ownership(self):
        window=self.window
        self.assertIsInstance(window.menuBar(),QMenuBar)
        labels=[action.text().replace('&','') for action in window.menuBar().actions()]
        self.assertEqual(len(set(labels)),8)
        self.assertIn('Sensör QC', labels)
        self.assertEqual(labels.count('Gain'),1)
        self.assertNotIn('AGC',labels)
        self.assertTrue(all(label.strip() for label in labels))
        self.assertIs(window.settings_panel,window.context_sidebar)
        self.assertEqual(window.settings_button.text(),'Parametreler')
        self.assertFalse(window.settings_button.isChecked())
        self.assertFalse(window.context_sidebar.isVisible())
        self.assertFalse(window.navigator.isVisible())
        self.assertFalse(window.list_button.isChecked())
        self.assertFalse(window.tabs.isVisible())
        groups=(
            (window.data_toolbar, (window.reader_profile, window.notice)),
            (window.display_toolbar, (window.time_start, window.time_span, window.single_trace_pitch,
                                      window.page_previous, window.page_start, window.page_next,
                                      window.trace_page_info, window.view_status)),
            (window.filter_toolbar,(window.filter_controls.first.mode, window.filter_controls.second.mode)),
            (window.gain_toolbar,(window.gain,window.clip_spin,window.normalization,window.reference_lock)),
            (window.comparison_toolbar,(window.compare_button,window.amplitude_mode,window.panel_aspect,window.panel_share)),
        )
        for toolbar,controls in groups:
            self.assertTrue(window.context_sidebar.isAncestorOf(toolbar))
            self.assertFalse(window.navigation_toolbar.isAncestorOf(toolbar))
            self.select_control_toolbar(toolbar)
            self.assertTrue(toolbar.isVisible())
            for control in controls:
                self.assertTrue(toolbar.isAncestorOf(control),control.objectName())
        data_buttons={button.text() for button in window.data_toolbar.findChildren(QPushButton)}
        self.assertFalse({'Dosya ekle…','Klasör ekle…','Yenile','Tanı raporu…'} & data_buttons)
        self.assertIn(window.command_actions.open_files, window.application_menus['dosya'].actions())
        self.assertIn(window.command_actions.save_report, window.application_menus['raporlar'].actions())
        self.assertFalse(window.compare_button.isChecked())
        for control in (window.amplitude_mode,window.panel_aspect,window.panel_share):
            self.assertFalse(control.isEnabled())
        window.close_context()
        self.app.processEvents()
        self.assertFalse(window.context_sidebar.isVisible())
        self.assertTrue(window.menuBar().isVisible())
        self.assertIsNone(window.findChild(QToolBar, 'shotRecordInfo'))
        for control in (window.notice, window.trace_page_info, window.view_status,
                        window.page_previous, window.page_start, window.page_next):
            self.assertFalse(control.isVisible())
            self.assertFalse(window.navigation_toolbar.isAncestorOf(control))
        self.assertTrue(window.waveform.isVisible())
        window.settings_button.click()
        self.app.processEvents()
        self.assertTrue(window.context_sidebar.isVisible())

    def test_switching_control_categories_is_display_only_and_retains_view(self):
        t=np.arange(2000)*.001
        source=self.root/'shot.sgd'
        source.write_bytes(record(ffid=1,channels=48,
            values=tuple(10*np.sin(2*np.pi*2*t)+np.sin(2*np.pi*60*t)),dt_us=1000))
        digest=hashlib.sha256(source.read_bytes()).hexdigest()
        self.window.set_display_preset('qc')
        self.window.add_paths([source])
        self.wait_idle()
        wave=self.window.waveform
        wave.set_view((.4,1.05),(1.,25.))
        preview=wave.preview
        raw_arrays=list(preview.samples)
        display_arrays=list(wave.display_samples)
        viewport=(wave.window,wave.trace_window)
        scale=wave.scale
        with patch('numpy.fft.rfft',side_effect=AssertionError('Category navigation repeated FFT')) as fft, \
             patch('segd_imager.ui.waveform.bandpass_display',
                   side_effect=AssertionError('Category navigation repeated band DSP')) as band:
            for toolbar in (self.window.data_toolbar,self.window.display_toolbar,self.window.filter_toolbar,
                            self.window.gain_toolbar,self.window.comparison_toolbar):
                self.select_control_toolbar(toolbar)
            self.window.settings_button.click()
            self.app.processEvents()
            self.window.settings_button.click()
            self.app.processEvents()
            fft.assert_not_called()
            band.assert_not_called()
        self.assertIs(wave.preview,preview)
        self.assertEqual((wave.window,wave.trace_window),viewport)
        self.assertEqual(wave.scale,scale)
        for actual,expected in zip(preview.samples,raw_arrays):
            self.assertIs(actual,expected)
            self.assertFalse(actual.flags.writeable)
        for actual,expected in zip(wave.display_samples,display_arrays):
            self.assertIs(actual,expected)
        self.assertEqual(digest,hashlib.sha256(source.read_bytes()).hexdigest())

    def test_fullscreen_hidden_list_shot_navigation_time_and_raw_reference(self):
        t=np.arange(2000)*.001
        values=10*np.sin(2*np.pi*2*t)+np.sin(2*np.pi*45*t)
        paths=[self.root/f'shot{i}.sgd' for i in (1,2)]
        for i,path in enumerate(paths):
            path.write_bytes(record(ffid=i+1,channels=4,values=tuple(values/(i+1)),dt_us=1000))
        digests=[hashlib.sha256(path.read_bytes()).hexdigest() for path in paths]
        self.window.set_display_preset('qc')
        self.window.add_paths(paths)
        self.wait_idle()
        wave=self.window.waveform
        first_raw=[a.copy() for a in wave.preview.samples]
        reference,reference_source=wave.scale,wave.reference_source
        self.window.focus_button.setChecked(True)
        self.app.processEvents()
        self.assertFalse(self.window.navigator.isVisible())
        self.window.time_span.setValue(.65)
        self.window.time_start.setValue(.4)
        self.app.processEvents()
        np.testing.assert_allclose(wave.window,(.4,1.05),atol=1e-6)
        for actual,expected in zip(wave.preview.samples,first_raw):
            np.testing.assert_array_equal(actual,expected)
            self.assertFalse(actual.flags.writeable)

        self.window.shot_next.click()
        self.wait_idle()
        self.assertEqual(self.window.selected.ffid,2)
        self.assertFalse(self.window.navigator.isVisible())
        np.testing.assert_allclose(wave.window,(.4,1.05),atol=1e-6)
        self.assertAlmostEqual(self.window.time_start.value(),.4,places=6)
        self.assertEqual(wave.scale,reference)
        self.assertEqual(wave.reference_source,reference_source)
        self.assertTrue(self.window.apply_gain_settings(GainParameters(),fixed_factor=2.,method='fixed'))
        self.app.processEvents()
        self.assertEqual(wave.scale,reference)
        self.window.shot_previous.click()
        self.wait_idle()
        self.assertEqual(self.window.selected.ffid,1)
        self.assertEqual(wave.scale,reference)
        np.testing.assert_allclose(wave.window,(.4,1.05),atol=1e-6)
        for actual,expected in zip(wave.preview.samples,first_raw):
            np.testing.assert_array_equal(actual,expected)
        self.assertEqual(digests,[hashlib.sha256(path.read_bytes()).hexdigest() for path in paths])

    def test_qc_pages_fixed_reference_next_shot_and_trace_spectrum_link(self):
        t=np.arange(1000)*.001
        values=np.sin(2*np.pi*45*t)
        first=self.root/'shot1.sgd'
        second=self.root/'shot2.sgd'
        first.write_bytes(record(ffid=1,channels=205,values=tuple(values),dt_us=1000))
        second.write_bytes(record(ffid=2,channels=205,values=tuple(values*.1),dt_us=1000))
        self.window.set_display_preset('qc')
        self.window.add_paths([first,second])
        self.wait_idle()
        wave=self.window.waveform
        self.assertEqual(wave.mode,'wtva')
        self.assertFalse(wave.per_trace)
        self.assertTrue(wave.reference_locked)
        self.assertAlmostEqual(wave.window[1]-wave.window[0],.5)
        reference,uid=wave.scale,wave.reference_source
        self.assertEqual([t.number for t in wave.preview.traces],list(range(1,97)))
        self.window.page_next.click()
        self.wait_idle()
        self.assertEqual([t.number for t in wave.preview.traces],list(range(97,193)))
        self.window.page_next.click()
        self.wait_idle()
        self.assertEqual([t.number for t in wave.preview.traces],list(range(193,206)))
        self.assertFalse(self.window.page_next.isEnabled())
        self.window.page_previous.click()
        self.wait_idle()
        self.assertEqual(wave.preview.trace_start,96)
        self.assertEqual(wave.trace_window,(0.,96.))
        self.assertEqual(wave.scale,reference)
        self.window.pan_time(1)
        window=wave.window
        self.window.move_record(1)
        self.wait_idle()
        self.assertEqual(wave.preview.trace_start,96)
        self.assertEqual(wave.window,window)
        self.assertEqual(wave.scale,reference)
        self.assertEqual(wave.reference_source,uid)
        wave.set_selected_trace(3)
        self.assertEqual(self.window.spectrum.trace.value(),4)
        self.assertIn('İz 100',self.window.spectrum.caption.text())
        self.window.spectrum.trace.setValue(6)
        self.assertEqual(wave.selected_trace,5)
        self.window.focus_button.setChecked(True)
        self.app.processEvents()
        self.assertIn('/ 205',self.window.viewport_info.text())
        self.assertIn('SABİT',self.window.view_status.text())


if __name__ == '__main__':
    unittest.main()
