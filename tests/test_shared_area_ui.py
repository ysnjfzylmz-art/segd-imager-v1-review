"""Shared shot-coordinate ROI, stable tool layout and receiver-line identity."""
from dataclasses import asdict
import hashlib
import json
import time
from unittest.mock import patch

import numpy as np
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QStyle, QStyleOptionSlider

from segd_imager.render.region_spectrum import RegionSelection
from tests.fixture_factory import record
from tests.test_comparison_ui import MainViewFixtureCase


def land_lines(ffid, lines):
    # Literal Rev 3.x THE1 receiver line/station, using the independently built
    # standard fixture. 96-byte GH + 96-byte set; 20+32-byte trace header.
    signal = tuple(np.sin(np.arange(256) * .23))
    raw = bytearray(record('3.1', ffid=ffid, channels=8 * len(lines), values=signal))
    for j in range(8 * len(lines)):
        offset = 192 + j * (52 + 4 * len(signal))
        raw[offset + 20:offset + 23] = lines[j // 8].to_bytes(3, 'big')
        raw[offset + 23:offset + 26] = (1000 + j % 8).to_bytes(3, 'big')
    return bytes(raw)


class SharedAreaUITests(MainViewFixtureCase):
    def wait_idle(self):
        deadline = time.monotonic() + 20
        while self.window._workers or self.window._pending_paths:
            self.app.processEvents(); time.sleep(.001)
            self.assertLess(time.monotonic(), deadline, 'Shared area worker timeout')
        self.app.processEvents()

    def geometry(self):
        wave = self.window.waveform
        return wave.size(), wave.mapToGlobal(QPoint()), wave.window, wave.trace_window

    def test_tool_windows_keep_canvas_pixels_and_zoom_with_aspect_lock(self):
        self.add_records()
        w = self.window
        w.aspect_lock.setChecked(True)
        w.waveform.set_view((.3, 1.4), (1., 10.))
        self.app.processEvents()
        geometry, image = self.geometry(), w.waveform.grab().toImage()
        for section in ('veri', 'gorunum', 'filtre', 'kazanc', 'cizgisel', 'inceleme', 'liste'):
            w.open_context(section); self.app.processEvents()
            self.assertEqual(self.geometry(), geometry, section)
            self.assertEqual(w.waveform.grab().toImage(), image, section)
            w.close_context(); self.app.processEvents()
        w.show_region_spectrum(); self.app.processEvents()
        self.assertEqual(self.geometry(), geometry)
        w.details_button.setChecked(False)
        w.open_fk_filter(); self.app.processEvents()
        self.assertEqual(self.geometry(), geometry)
        w.fk_window.close()

    def test_three_modules_share_one_region_and_fk_change_invalidates_old_transform(self):
        self.add_records()
        w, wave = self.window, self.window.waveform
        wave.set_view((.2, 1.5), (0., 12.))
        w.open_fk_filter()
        before = self.geometry()
        hashes = [hashlib.sha256(a.tobytes()).hexdigest() for a in wave.preview.samples]
        w.fk_window.draw.click()
        self.assertTrue(w.area_selection.active)
        self.assertTrue(wave.region_mode)
        self.assertFalse(w.fk_window.isVisible())
        first = RegionSelection(.5, 1., 1, 11)
        wave.set_region(first); self.wait_idle()
        self.assertEqual(self.geometry(), before)
        self.assertEqual(w.fk_window.shared_region, first)
        self.assertIsNotNone(w.fk_window.spectrum, w.fk_window.status.text())
        self.assertEqual(w.fk_window.spectrum.metadata['region'], asdict(first))
        self.assertEqual(w.spectrum.report()['region'], asdict(first))
        self.assertFalse(w.details_window.isVisible())
        c = w.linear_noise_controls
        self.assertEqual((c.first.value(), c.last.value(), c.start.value(), c.end.value()), (2, 11, 500., 1000.))
        w.fk_window.close()
        w.open_context('cizgisel'); c.draw.click()
        second = RegionSelection(.6, 1.1, 2, 10)
        wave.set_region(second); self.app.processEvents()
        self.assertEqual(w.fk_window.shared_region, second)
        self.assertIsNone(w.fk_window.spectrum)
        self.assertEqual(w.spectrum.report()['region'], asdict(second))
        self.assertEqual((c.first.value(), c.last.value()), (3, 10))
        self.assertFalse(w.details_window.isVisible())
        self.assertEqual(w._context_key, 'cizgisel')
        self.assertFalse(wave.region_mode)
        self.assertEqual(self.geometry(), before)
        self.assertEqual(hashes, [hashlib.sha256(a.tobytes()).hexdigest() for a in wave.preview.samples])

    def test_global_area_tool_opens_only_spectrum_and_escape_clears_existing_region(self):
        self.add_records()
        w = self.window
        w.close_context(); self.app.processEvents()
        before = self.geometry()
        self.assertTrue(w.navigation_toolbar.isAncestorOf(w.region_mode_button))
        w.region_mode_button.click()
        region = RegionSelection(.5, 1., 2, 8)
        w.waveform.set_region(region); self.app.processEvents()
        self.assertTrue(w.details_window.isVisible())
        self.assertFalse(w.context_sidebar.isVisible())
        self.assertEqual(self.geometry(), before)
        w.area_selection.begin('spectrum')
        self.assertFalse(w.details_window.isVisible())
        w.escape_view(); self.app.processEvents()
        self.assertIsNone(w.waveform.region)
        self.assertFalse(w.waveform.region_mode)
        self.assertTrue(w.details_window.isVisible())
        self.assertEqual(self.geometry(), before)

    def test_linear_numeric_bounds_publish_to_common_region(self):
        self.add_records()
        w, c = self.window, self.window.linear_noise_controls
        c.start.setValue(400.); c.end.setValue(1000.); c.first.setValue(3); c.last.setValue(9)
        c.publish_bounds()
        expected = RegionSelection(.4, 1., 2, 9)
        self.assertEqual(w.waveform.region, expected)
        self.assertEqual(w.spectrum.report()['region'], asdict(expected))
        self.assertFalse(w.details_window.isVisible())
        path = self.root/'selection.json'; w.write_report(path)
        scope = json.loads(path.read_text(encoding='utf-8'))['display']['area_selection']
        self.assertEqual(scope['region'], asdict(expected))
        self.assertFalse(scope['processing_mask'])

    def test_linear_selection_defers_hidden_spectrum_until_requested(self):
        self.add_records()
        w = self.window
        w.area_selection.begin('linear')
        with patch('numpy.fft.rfft', side_effect=AssertionError('Unrequested hidden spectrum')):
            w.waveform.set_region(RegionSelection(.5, 1., 2, 8))
        self.assertEqual(w.spectrum.report()['status'], 'waiting')
        self.assertIsNone(w.spectrum.region_result)
        w.show_region_spectrum()
        self.assertIsNotNone(w.spectrum.region_result)
        self.assertEqual(w.spectrum.report()['region'], asdict(w.waveform.region))

    def test_ffid_change_cancels_pending_selection_and_clears_old_region(self):
        self.add_records(count=2)
        w = self.window
        w.open_fk_filter(); w.fk_window.begin_drawing()
        self.assertTrue(w.area_selection.active)
        w.move_record(1); self.wait_idle()
        self.assertFalse(w.area_selection.active)
        self.assertFalse(w.region_mode_button.isChecked())
        self.assertIsNone(w.waveform.region)
        self.assertIsNone(w.fk_window.spectrum)
        self.assertIs(w.fk_window.source, w.waveform.preview)

    def add_line_shots(self, groups):
        self.window._all_traces_on_load = True
        self.window.set_display_preset('raw')
        paths = []
        for j, lines in enumerate(groups, 1):
            path = self.root/f'{j}.segd'; path.write_bytes(land_lines(j, lines)); paths.append(path)
        self.window.add_paths(paths); self.wait_idle(); self.window._prefetch_timer.stop()

    def select_second_line(self):
        self.window.line_count.setValue(1)
        self.wait_idle()
        self.window.line_start.setValue(2)
        self.wait_idle(); self.window._prefetch_timer.stop()

    def test_page_keys_move_by_the_selected_line_count_and_keep_the_view_width(self):
        self.add_line_shots(((100, 200, 300, 400, 500),))
        window, wave = self.window, self.window.waveform
        window.line_count.setValue(2)
        self.wait_idle()
        self.assertEqual(wave.preview.receiver_lines, (100., 200.))
        wave.set_view((.06, .28), (0., 7.))
        viewport = wave.window, wave.trace_window
        window.activateWindow()
        self.app.processEvents()
        QTest.mouseClick(wave, Qt.MouseButton.LeftButton, pos=wave.plot_rect().center().toPoint())

        for key, expected in ((Qt.Key.Key_PageDown, (300., 400.)),
                              (Qt.Key.Key_PageDown, (500.,)),
                              (Qt.Key.Key_PageDown, (500.,)),
                              (Qt.Key.Key_PageUp, (300., 400.)),
                              (Qt.Key.Key_PageUp, (100., 200.))):
            QTest.keyClick(wave, key)
            self.wait_idle()
            self.assertEqual(wave.preview.receiver_lines, expected)
            self.assertEqual(window.line_count.value(), 2)
            self.assertEqual((wave.window, wave.trace_window), viewport)

        QTest.keyClick(wave, Qt.Key.Key_PageDown)
        QTest.keyClick(wave, Qt.Key.Key_PageDown)
        self.wait_idle()
        self.assertEqual(wave.preview.receiver_lines, (500.,))
        self.assertEqual((wave.window, wave.trace_window), viewport)

    def test_bottom_navigator_drag_commits_whole_line_groups_on_release(self):
        self.add_line_shots(((100, 215, 340, 900, 1070),))
        window = self.window
        window.line_count.setValue(2)
        window.line_start.setValue(2)
        self.wait_idle()
        scroll = window.trace_scroll
        self.assertEqual(window.waveform.preview.receiver_lines, (215., 340.))
        self.assertEqual(window.waveform.trace_window, (0., 16.))
        self.assertTrue(scroll.isEnabled())
        self.assertFalse(scroll.hasTracking())
        self.assertEqual((scroll.value(), scroll.maximum()), (1, 2))

        for to_end, expected in ((True, (900., 1070.)), (False, (100.,))):
            with self.subTest(to_end=to_end):
                options = QStyleOptionSlider()
                scroll.initStyleOption(options)
                style = scroll.style()
                control = QStyle.ComplexControl.CC_ScrollBar
                handle = style.subControlRect(control, options, QStyle.SubControl.SC_ScrollBarSlider, scroll)
                groove = style.subControlRect(control, options, QStyle.SubControl.SC_ScrollBarGroove, scroll)
                destination = QPoint(groove.right() if to_end else groove.left(), handle.center().y())
                value_before = scroll.value()
                QTest.mousePress(scroll, Qt.MouseButton.LeftButton, pos=handle.center())
                QTest.mouseMove(scroll, destination)
                self.assertEqual(scroll.value(), value_before)
                self.assertEqual(scroll.sliderPosition(), scroll.maximum() if to_end else scroll.minimum())
                QTest.mouseRelease(scroll, Qt.MouseButton.LeftButton, pos=destination)
                self.wait_idle()
                self.assertEqual(window.waveform.preview.receiver_lines, expected)
                self.assertEqual(window.line_count.value(), 2)

        scroll.setValue(1)
        self.wait_idle()
        self.assertEqual(window.waveform.preview.receiver_lines, (215., 340.))

    def test_3d_selection_keeps_line_id_when_ordinal_changes_and_missing_line_returns(self):
        self.add_line_shots(((100, 200, 300), (50, 100, 200, 300), (100, 300)))
        w = self.window
        self.select_second_line()
        self.assertEqual(w._selected_line_ids, (200.,))
        w.table.setCurrentCell(1, 0); self.wait_idle()
        self.assertEqual(w.line_start.value(), 3)
        self.assertEqual(w.waveform.preview.receiver_lines, (200.,))
        self.assertEqual({t.receiver_line for t in w.waveform.preview.traces}, {200.})
        self.assertEqual(w.waveform.preview.traces[0].record_trace_index, 16)
        w.table.setCurrentCell(2, 0); self.wait_idle()
        self.assertEqual(w._selected_line_ids, (200.,))
        self.assertEqual(w._receiver_lines, ())
        self.assertFalse(w.waveform.preview.samples)
        self.assertIn('200', w.waveform.message)
        self.assertIn('Bulunmayan', w.line_info.text())
        w.table.setCurrentCell(0, 0); self.wait_idle()
        self.assertEqual({t.receiver_line for t in w.waveform.preview.traces}, {200.})
        w.all_lines_button.click(); self.wait_idle()
        self.assertIsNone(w._selected_line_ids)
        self.assertEqual(len(w.waveform.preview.samples), 24)
        w.table.setCurrentCell(1, 0); self.wait_idle()
        self.assertEqual(len(w.waveform.preview.samples), 32)

    def test_multiple_preserved_lines_exclude_new_intermediate_line(self):
        self.add_line_shots(((100, 200, 300), (100, 200, 250, 300)))
        w = self.window
        w.line_start.setValue(2); self.wait_idle()
        self.assertEqual(w._selected_line_ids, (200., 300.))
        w.table.setCurrentCell(1, 0); self.wait_idle()
        self.assertEqual(w._receiver_lines, (200., 300.))
        self.assertEqual({t.receiver_line for t in w.waveform.preview.traces}, {200., 300.})

    def test_neighbor_preparation_respects_preserved_line_scope(self):
        self.add_line_shots(((100, 200, 300), (50, 100, 200, 300)))
        w = self.window
        self.select_second_line()
        w.prefetch_neighbor(); self.wait_idle(); w._prefetch_timer.stop()
        key = w.preview_key(w.entries[1], w.trace_page_limits(), 0, (200.,))
        self.assertIn(key, w._preview_cache)
        page = w._preview_cache[key]
        self.assertEqual({t.receiver_line for t in page[0].traces}, {200.})
        with patch('segd_imager.ui.app.read_preview', side_effect=AssertionError('Repeated scoped read')):
            w.move_record(1); self.wait_idle()
        self.assertEqual({t.receiver_line for t in w.waveform.preview.traces}, {200.})
