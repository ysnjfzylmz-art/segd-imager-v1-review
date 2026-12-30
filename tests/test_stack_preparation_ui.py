"""Deferred Stack component in an explicit test-only host, absent from the v1 UI."""
import csv
import hashlib
import json
from threading import Event, get_ident
import time
from unittest.mock import patch

import numpy as np
from PySide6.QtCore import QItemSelectionModel, QThread
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QDoubleSpinBox, QPushButton

from segd_imager.geometry.csv_geometry import GeometryFrame, load_geometry_csv
from tests.fixture_factory import record
from tests.test_comparison_ui import MainViewFixtureCase
from segd_imager.ui.stacktools import StackPreparationControls
from segd_imager.ui.toolpanels import ToolPage


class StackPreparationUITests(MainViewFixtureCase):
    def setUp(self):
        super().setUp()
        # Legacy metadata pilot is mounted only by this test harness. Production
        # MainWindow neither imports nor constructs it in the v1 release.
        window = self.window
        window.stack_toolbar = page = ToolPage('Stack · component test host')
        window.context_pages['stack'] = page
        window.context_stack.addWidget(page)
        window.stack_preparation = StackPreparationControls(window, page)
        window.stack_velocity = QDoubleSpinBox()
        window.stack_bin_size = QDoubleSpinBox()
        window.stack_apply = QPushButton('Stack · unavailable')
        for control in (window.stack_velocity, window.stack_bin_size, window.stack_apply):
            control.setEnabled(False)
            page.addWidget(control)

    def settle(self):
        for _ in range(4):
            self.app.processEvents()
            QTest.qWait(1)

    def synthetic_geometry(self, name='synthetic_geometry.csv'):
        """Coordinates belong only to the independent byte fixture in this test."""
        tools = self.window.stack_preparation
        template = self.root / ('template_' + name)
        target = self.root / name
        tools.write_template(template)
        with template.open(newline='', encoding='utf-8-sig') as handle:
            reader = csv.DictReader(handle)
            fieldnames = reader.fieldnames
            rows = list(reader)
        for row in rows:
            index = int(row['trace_index'])
            row.update(source_id='SYNTHETIC-SOURCE-' + row['record_uid'],
                       receiver_id=f'SYNTHETIC-RECEIVER-{index}',
                       sx_m='0', sy_m='0', rx_m=str(100 + index * 25), ry_m='0')
        with target.open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        return target

    def test_selection_uses_resolved_uids_and_survives_navigator_filter(self):
        self.add_records(channels=3, count=3)
        window = self.window
        tools = window.stack_preparation
        first_uid = window.selected.uid
        table = window.table
        flags = QItemSelectionModel.SelectionFlag
        table.selectionModel().select(table.model().index(1, 0), flags.Select | flags.Rows)
        self.assertEqual(len(table.selectionModel().selectedRows()), 2)
        self.assertEqual(window.selected.uid, first_uid)
        self.assertEqual(tools.selection, {})
        tools.add_current()
        self.assertEqual(set(tools.selection), {first_uid})
        window.search.setText('shot2.sgd')
        self.wait_idle()
        tools.add_visible()
        second_uid = window.selected.uid
        self.assertNotEqual(first_uid, second_uid)
        self.assertEqual(set(tools.selection), {first_uid, second_uid})
        window.search.clear()
        window.refresh_table()
        self.wait_idle()
        self.assertEqual(set(tools.selection), {first_uid, second_uid})
        tools.add_visible()
        self.assertEqual(len(tools.selection), 3)
        tools.add_visible()
        self.assertEqual(len(tools.selection), 3)
        tools.remove_current()
        self.assertEqual(len(tools.selection), 2)
        tools.clear_selection()
        self.assertEqual(tools.selection, {})

    def test_duplicate_ffid_does_not_collapse_events_and_diagnostics_are_not_selected(self):
        paths = [self.root / 'same_ffid_a.sgd', self.root / 'same_ffid_b.sgd']
        for path in paths:
            path.write_bytes(record(ffid=51, channels=3))
        invalid = self.root / 'invalid.sgd'
        invalid.write_bytes(b'not a SEG-D record')
        self.window.add_paths([*paths, invalid])
        self.wait_idle()
        tools = self.window.stack_preparation
        tools.add_visible()
        self.assertEqual(len(tools.selection), 2)
        self.assertEqual({item.ffid for item in tools.selection.values()}, {51})
        self.assertEqual(len({item.uid for item in tools.selection.values()}), 2)
        self.assertTrue(any(isinstance(item, dict) for item in self.window.entries))

    def test_stack_sidebar_controls_do_not_recompute_or_mutate_raw(self):
        paths = self.add_records(channels=6, count=2)
        window, wave = self.window, self.window.waveform
        tools = window.stack_preparation
        preview = wave.preview
        raw = tuple(preview.samples)
        values = tuple(a.copy() for a in raw)
        display = tuple(wave.display_samples)
        wave.set_view((.4, 1.05), (.5, 5.5))
        view = wave.window, wave.trace_window
        with patch('numpy.fft.rfft', side_effect=AssertionError('Stack preparation repeated FFT')):
            window.open_context('stack')
            tools.add_current_button.click()
            tools.add_visible_button.click()
            tools.show_report()
            self.settle()
            self.assertTrue(window.tabs.isVisible())
            self.assertEqual(window.tabs.tabText(window.tabs.currentIndex()), 'Stack hazırlık')
            window.details_button.setChecked(False)
            window.close_context()
            self.settle()
        self.assertIs(wave.preview, preview)
        self.assertEqual((wave.window, wave.trace_window), view)
        for actual, original in zip(raw, values):
            self.assertFalse(actual.flags.writeable)
            np.testing.assert_array_equal(actual, original)
        self.assertTrue(all(a is b for a, b in zip(display, wave.display_samples)))
        for path in paths:
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), self.source_digests[path])
        self.assertFalse(window.stack_apply.isEnabled())
        self.assertFalse(window.stack_velocity.isEnabled())
        self.assertFalse(window.stack_bin_size.isEnabled())
        self.assertFalse(tools.report()['can_generate_stack'])

    def test_geometry_template_is_exact_trace_join_with_blank_spatial_fields(self):
        self.add_records(channels=4, count=2)
        tools = self.window.stack_preparation
        tools.add_visible()
        target = self.root / 'geometry_template.csv'
        tools.write_template(target)
        with target.open(newline='', encoding='utf-8-sig') as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
            self.assertEqual(reader.fieldnames, ['record_uid', 'trace_index', 'trace_number', 'channel_set',
                                               'source_id', 'receiver_id', 'sx_m', 'sy_m', 'rx_m', 'ry_m'])
        self.assertEqual(len(rows), 8)
        self.assertEqual({row['record_uid'] for row in rows}, set(tools.selection))
        self.assertEqual(len({(row['record_uid'], row['trace_index']) for row in rows}), 8)
        for row in rows:
            for field in ('source_id', 'receiver_id', 'sx_m', 'sy_m', 'rx_m', 'ry_m'):
                self.assertEqual(row[field], '', field)
        self.assertFalse(tools.report()['can_generate_stack'])

    def test_report_json_contains_preparation_without_samples_or_stack_product(self):
        self.add_records(channels=3, count=2)
        tools = self.window.stack_preparation
        tools.add_visible()
        path = self.root / 'preparation.json'
        self.window.write_report(path)
        report = json.loads(path.read_text(encoding='utf-8'))
        self.assertFalse(report['samples_included'])
        self.assertNotIn('stack_preparation', report)
        self.assertFalse(report['available_features']['stack'])
        self.assertFalse(tools.report()['can_generate_stack'])
        checks = tools.report()['checks']
        self.assertTrue(checks)
        for check in checks:
            self.assertIn(check['status'], {'ready', 'blocked', 'unknown', 'not_applicable'})
            self.assertIsInstance(check['blocking'], bool)
            self.assertIsInstance(check['reasons'], list)

    def test_synthetic_geometry_import_completes_join_but_does_not_enable_engine(self):
        self.add_records(channels=4, count=2)
        tools = self.window.stack_preparation
        tools.add_visible()
        target = self.synthetic_geometry()
        frame = GeometryFrame('SYNTHETIC-EAST-NORTH-METRE-GRID', 'local_metric')
        tools.import_geometry(target, frame)
        report = tools.report()
        self.assertEqual(len(tools.geometry.rows), 8)
        self.assertTrue(report['geometry_ready'])
        self.assertEqual(report['geometry']['matched_trace_count'], 8)
        self.assertEqual(report['geometry']['missing_trace_count'], 0)
        self.assertEqual(report['geometry']['conflict_count'], 0)
        self.assertFalse(report['field_verified'])
        self.assertFalse(report['can_generate_stack'])
        checks = {check['id']: check for check in report['checks']}
        self.assertEqual(checks['geometry']['status'], 'ready')
        self.assertEqual(checks['engine']['status'], 'blocked')
        self.assertEqual(checks['correlation']['status'], 'unknown')
        self.assertFalse(self.window.stack_apply.isEnabled())
        tools.show_report()
        self.assertIn('tam yatay offset=',tools.report_view.toPlainText())
        self.assertIn(report['geometry']['source_sha256'],tools.report_view.toPlainText())
        tools.clear_geometry()
        self.assertIsNone(tools.geometry)
        self.assertEqual({c['id']: c for c in tools.report()['checks']}['geometry']['status'], 'unknown')

    def test_invalid_geometry_preserves_previous_table_and_requires_explicit_frame(self):
        self.add_records(channels=3)
        tools = self.window.stack_preparation
        tools.add_visible()
        self.assertIsNone(tools.frame_kind.currentData())
        self.assertFalse(tools.frame_confirm.isChecked())
        with self.assertRaises(ValueError):
            tools._declared_frame()
        tools.frame_confirm.setChecked(True)
        with self.assertRaises(ValueError):
            tools._declared_frame()
        tools.frame_kind.setCurrentIndex(tools.frame_kind.findData('local_metric'))
        tools.frame_id.setText('SYNTHETIC-EXPLICIT-METRIC-GRID')
        frame = tools._declared_frame()
        tools.import_geometry(self.synthetic_geometry(), frame)
        previous = tools.geometry
        report_before = tools.report()
        invalid = self.root / 'invalid_geometry.csv'
        invalid.write_text('record_uid,trace_index\ninvalid,0\n', encoding='utf-8')
        with self.assertRaises(ValueError):
            tools.import_geometry(invalid, frame)
        self.assertIs(tools.geometry, previous)
        self.assertEqual(tools.report(), report_before)
        self.assertFalse(tools.frame_id.isEnabled())
        self.assertFalse(tools.frame_kind.isEnabled())
        self.assertFalse(tools.frame_confirm.isEnabled())

    def test_changed_source_and_removed_index_are_independent_blockers(self):
        paths = self.add_records(channels=3, count=2)
        tools = self.window.stack_preparation
        tools.add_visible()
        initial_uids = set(tools.selection)
        initial_report=tools.show_report()
        self.assertIn(initial_report['selection_hash'],tools.report_view.toPlainText())
        paths[0].write_bytes(paths[0].read_bytes() + b'\0')
        self.window.refresh_table()
        tools.on_index_changed()
        self.assertIn('değişti',tools.report_view.toPlainText())
        checks = {item['id']: item for item in tools.report()['checks']}
        self.assertEqual(checks['selection']['status'], 'ready')
        self.assertEqual(checks['source_integrity']['status'], 'blocked')
        self.assertFalse(tools.report()['can_generate_stack'])
        self.window.entries = []
        checks = {item['id']: item for item in tools.report()['checks']}
        self.assertEqual(checks['selection']['status'], 'blocked')
        self.assertEqual(checks['source_integrity']['status'], 'blocked')
        self.assertEqual(set(tools.selection), initial_uids)

    def test_async_geometry_commit_has_gui_affinity_and_transactional_busy_gate(self):
        self.add_records(channels=3)
        tools = self.window.stack_preparation
        tools.add_visible()
        previous_frame = GeometryFrame('SYNTHETIC-PREVIOUS-GRID', 'local_metric')
        tools.import_geometry(self.synthetic_geometry('previous.csv'), previous_frame)
        previous = tools.geometry
        target = self.synthetic_geometry('async.csv')
        replacement_frame = GeometryFrame('SYNTHETIC-REPLACEMENT-GRID', 'local_metric')
        started, release = Event(), Event()
        self.addCleanup(release.set)
        gui_python_thread = get_ident()
        worker_threads, completion_threads = [], []

        def load():
            worker_threads.append((get_ident(), QThread.currentThread()))
            started.set()
            if not release.wait(5):
                raise TimeoutError('Test did not release the geometry worker')
            return load_geometry_csv(target, replacement_frame)

        def commit(table):
            completion_threads.append((get_ident(), QThread.currentThread()))
            tools._commit_geometry(table)

        with patch('segd_imager.ui.stacktools.QMessageBox.warning') as warning:
            tools._submit(load, commit, 'Synthetic geometry loading')
            deadline = time.monotonic() + 3
            while not started.is_set():
                self.app.processEvents()
                QTest.qWait(1)
                self.assertLess(time.monotonic(), deadline, 'Geometry worker did not start')
            self.assertTrue(tools.busy)
            self.assertIs(tools.geometry, previous)
            self.assertFalse(completion_threads)
            for button in (tools.add_current_button, tools.add_visible_button,
                           tools.remove_current_button, tools.clear_selection_button,
                           tools.template_button, tools.geometry_import_button,
                           tools.geometry_clear_button):
                self.assertFalse(button.isEnabled())
            with self.assertRaises(ValueError):
                tools.clear_selection()
            self.assertIs(tools.geometry, previous)
            release.set()
            self.wait_idle()
            self.settle()
            warning.assert_not_called()
        self.assertFalse(tools.busy)
        self.assertEqual(len(worker_threads), 1)
        self.assertNotEqual(worker_threads[0][0], gui_python_thread)
        self.assertIsNot(worker_threads[0][1], self.window.thread())
        self.assertEqual(len(completion_threads), 1)
        self.assertEqual(completion_threads[0][0], gui_python_thread)
        self.assertIs(completion_threads[0][1], self.window.thread())
        self.assertIsNot(tools.geometry, previous)
        self.assertEqual(tools.geometry.frame, replacement_frame)
        self.assertTrue(tools.report()['geometry_ready'])
        self.assertFalse(self.qt_errors)

