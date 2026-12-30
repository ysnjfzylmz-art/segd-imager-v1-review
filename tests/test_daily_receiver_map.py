"""Daily QC maps active observations of completely verified shots."""
import csv
from dataclasses import replace
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

from PySide6.QtGui import QTextTable
from PySide6.QtTest import QTest

from segd_imager.io.segd.position import ReceiverPosition
from segd_imager.export.sensor_fault_points import fault_export_rows
from segd_imager.io.segd.reader import inspect_file
from segd_imager.qc.daily_sensor_qc import evaluate_daily
from segd_imager.ui.receiver_map import receiver_map_section
from segd_imager.ui.sensorqcratios import save_report_pdf
from tests.test_comparison_ui import MainViewFixtureCase
from tests.test_fk_geometry import positioned_record
from tests.test_sensor_qc_ui import wired_record


def positioned_wired_record(ffid, *, resistance=800., leakage=0., tilt=16., third_leakage=.5e6,
                            timestamp_us=0):
    """Combine the wired test blocks with projected positions from the geometry fixture."""
    wired = wired_record(ffid, leakage_at_third=third_leakage)
    geometry = positioned_record(revision='3.0', position_type=1)
    geometry_start = int.from_bytes(geometry[88:92], 'big')
    general = bytearray(wired[:96])
    general[11] = 0xf0
    general[54:56] = geometry[54:56]
    if timestamp_us:
        struct.pack_into('>q', general, 64, timestamp_us)
        general[93] = 0  # GH3 absolute time mode.
    channel_set = bytearray(wired[96:192])
    channel_set[27] = 7
    header = general + geometry[96:geometry_start-96] + channel_set
    body = bytearray()
    for index in range(4):
        source_start = 192 + index * 172
        trace = bytearray(wired[source_start:source_start + 172])
        geo_start = geometry_start + index * (52 + 96 + 256 * 4)
        trace[9] = 7
        trace[20:26] = geometry[geo_start + 20:geo_start + 26]
        if index == 1:
            for extension, value in enumerate((resistance, leakage, tilt)):
                struct.pack_into('>f', trace, 52 + 32 * extension + 8, value)
        body += trace[:52] + geometry[geo_start + 52:geo_start + 148] + trace[52:]
    length = len(header) + len(body)
    header[72:88] = length.to_bytes(8, 'big') * 2
    header[88:92] = len(header).to_bytes(4, 'big')
    return bytes(header + body)


def shot_table_rows(document):
    """Inspect the logical shot table in the active document or PDF snapshot."""
    def cell_text(cell):
        cursor = cell.firstCursorPosition()
        cursor.setPosition(cell.lastCursorPosition().position(), cursor.MoveMode.KeepAnchor)
        return ' '.join(cursor.selectedText().split())

    table, = (frame for frame in document.rootFrame().childFrames()
              if isinstance(frame, QTextTable) and 'FFID' in cell_text(frame.cellAt(0, 0)))
    return [[cell_text(table.cellAt(row, column)) for column in range(table.columns())]
            for row in range(table.rows())]


class DailyReceiverMapTests(unittest.TestCase):
    def test_only_a_later_pass_in_the_same_position_layer_resolves_a_fault(self):
        with TemporaryDirectory() as directory:
            records = []
            for ffid, kind, tilt in ((1, 1, 16.), (2, 2, 0.), (3, 1, 0.)):
                path = Path(directory) / f'{ffid}.segd'
                path.write_bytes(positioned_wired_record(ffid, tilt=tilt))
                record, = inspect_file(path).records
                traces = [replace(t, receiver_position=replace(t.receiver_position, position_type=kind))
                          for t in record.traces]
                records.append(replace(record, traces=traces))
                report = evaluate_daily(records, {'tilt_pct': (-10., 10.)}, {}, {}, {}, Event(), lambda *_: None)
                faults = fault_export_rows(report, 'tilt_pct')
                self.assertEqual([row['ffid'] for row in faults], [1] if ffid < 3 else [])

    def test_daily_map_records_eligible_traces_even_when_a_sensor_limit_fails(self):
        with TemporaryDirectory() as directory:
            records = []
            for ffid in (701, 702):
                path = Path(directory) / f'{ffid}.segd'
                path.write_bytes(wired_record(ffid))
                result = inspect_file(path)
                self.assertFalse(result.errors)
                record, = result.records
                records.append(record)
            first, second = records
            incomplete = {second.uid: (frozenset(), 3, 4)}
            with patch('segd_imager.qc.daily_sensor_qc.ReceiverMapBuilder') as builder_class:
                report = evaluate_daily(records, {'tilt_pct': (-10, 10)}, {},
                                        {}, incomplete, Event(), lambda *_: None)

        builder = builder_class.return_value
        called = [args for args, _ in builder.add.call_args_list]
        builder_class.assert_called_once_with({'tilt_pct': (-10, 10)},
                                              metrics=('leakage_mohm', 'resistance_ohm', 'tilt_pct'))
        # The first trace in the fixture is raw-zero. The second exceeds the
        # tilt limit but is still active. The second shot failed the raw check.
        self.assertEqual([(record, trace) for record, trace, _ in called],
                         [(first, trace) for trace in first.traces[1:]])
        self.assertEqual([values['tilt_pct'] for _, _, values in called], [16., 0., 0.])
        builder.finish.assert_called_once_with(complete=False)
        self.assertIs(report['receiver_map'], builder.finish.return_value)
        self.assertEqual([shot['fault_counts'] for shot in report['shots']],
                         [{'tilt_pct': 1, 'all_sensor_faults': 1}, {}])
        self.assertEqual(report['fault_rows'], [])

    def test_daily_map_uses_observed_wired_measurements_across_repeated_receivers(self):
        with TemporaryDirectory() as directory:
            records = []
            for ffid, leakage, missing_tilt in ((701, .5e6, ()), (702, 3e6, (4,))):
                path = Path(directory) / f'{ffid}.segd'
                path.write_bytes(wired_record(ffid, leakage_at_third=leakage, missing_tilt_at=missing_tilt))
                record, = inspect_file(path).records
                traces = [
                    replace(trace, receiver_position=ReceiverPosition(float(ordinal), 100., 1, 'test', 100, 1))
                    for ordinal, trace in enumerate(record.traces, 1)
                ]
                records.append(replace(record, traces=traces))
            rules = {'tilt_pct': (-10, 10), 'leakage_mohm': (1, None), 'resistance_ohm': (900, 1250)}
            report = evaluate_daily(records, rules, {}, {}, {}, Event(), lambda *_: None)

        result = report['receiver_map']
        self.assertEqual(result['active_observations'], 6)
        layer, = result['layers']
        self.assertEqual(layer['positions'], [(2., 100.), (3., 100.), (4., 100.)])
        self.assertEqual(layer['outcomes']['tilt_resistance'], ['fail', 'pass', 'unknown'])
        self.assertEqual(layer['outcomes']['tilt_leakage'], ['fail', 'fail', 'unknown'])
        rows = report['fault_rows']
        self.assertEqual([(row['ffid'], row['trace_index'], row['easting_m']) for row in rows],
                         [(701, 2, 2.), (701, 3, 3.), (702, 2, 2.)])
        self.assertIn('tilt_leakage_resistance', rows[0]['criteria'])
        self.assertEqual(rows[1]['criteria'], ('leakage_mohm',))


class DailyReceiverMapUITests(MainViewFixtureCase):
    def test_fault_selection_filters_shot_table_pdf_and_txt_without_reanalysis(self):
        missing = float('nan')
        cases = [(701, {}), (702, dict(resistance=1000., tilt=missing, third_leakage=missing)),
                 (703, dict(resistance=1000., leakage=2e6, tilt=missing, third_leakage=missing))]
        paths = []
        for ffid, faults in cases:
            path = self.root / f'{ffid}.segd'
            path.write_bytes(positioned_wired_record(ffid, **faults))
            paths.append(path)
        self.window.add_paths(paths)
        self.wait_idle()
        self.window.open_context('dailyqc')
        daily = self.window.sensor_qc.daily_window
        for key, limits in {'tilt_pct': ('-10', '10'), 'resistance_ohm': ('900', '1250'),
                            'leakage_mohm': ('1', '')}.items():
            for field, limit in zip(daily.measurement_limits[key], limits, strict=True):
                field.setText(limit)
        daily.run_button.click()
        self.wait_idle()
        report = daily.report
        rows = shot_table_rows(daily.body.document())
        self.assertEqual(len(rows), 4)
        self.assertTrue(all(f'{ffid}.segd' in row[0] for (ffid, _), row in zip(cases, rows[1:], strict=True)))
        self.assertTrue(all(any(name in heading for heading in rows[0])
                            for name in ('Tilt', 'Resistance', 'Leakage')))
        self.assertNotIn('Atış bazında kombinasyonlar', daily.body.toPlainText())
        with patch('segd_imager.ui.dailysensorqc.choose_fault_txt_file') as chooser:
            daily.save_txt_button.click()
        chooser.assert_not_called()
        self.assertIn('tek bir sensör hatası veya ortak hata seçin', daily.feedback.text())

        daily.map_inspect_button.click()
        inspector = daily.map_dialog.criterion_choice
        self.assertIsNone(inspector.currentData())
        pair = 'tilt_resistance'
        option = inspector.findData(pair)
        self.assertGreaterEqual(option, 0)
        inspector.setCurrentIndex(option)
        self.assertEqual(daily.map_criterion.currentData(), pair)
        self.assertIs(daily.report, report)
        selected = shot_table_rows(daily.body.document())
        self.assertEqual(len(selected), 2)
        self.assertIn('701.segd', selected[1][0])
        self.assertNotIn('Leakage', ' '.join(selected[0]))
        self.assertIn('%33,33', ' '.join(selected[1]))

        pdf = self.root / 'selected-faults.pdf'
        written_tables = []

        def write_pdf(path, title, document):
            written_tables.append(shot_table_rows(document))
            return save_report_pdf(path, title, document)

        with (patch('segd_imager.ui.dailysensorqc.choose_pdf_file', return_value=pdf),
              patch('segd_imager.ui.dailysensorqc.save_report_pdf', side_effect=write_pdf)):
            daily.save_button.click()
        self.assertEqual(written_tables, [selected])
        self.assertTrue(pdf.read_bytes().startswith(b'%PDF-'))

        export = self.root / 'selected-faults.txt'
        self.assertTrue(daily.save_txt_button.isEnabled())
        with patch('segd_imager.ui.dailysensorqc.choose_fault_txt_file', return_value=export):
            daily.save_txt_button.click()
        with export.open(encoding='utf-8-sig', newline='') as stream:
            row, = csv.DictReader(stream, delimiter='\t')
        self.assertEqual(tuple(row), ('ffid', 'easting_m', 'northing_m', 'fault_name'))
        self.assertEqual((row['ffid'], row['fault_name']), ('701', 'Tilt & Resistance'))
        self.assertEqual((float(row['easting_m']), float(row['northing_m'])), (500005., 4000000.))

        daily.map_criterion.setCurrentIndex(daily.map_criterion.findData('leakage_mohm'))
        self.assertEqual(inspector.currentData(), 'leakage_mohm')
        self.assertIs(daily.report, report)
        leakage_rows = shot_table_rows(daily.body.document())
        self.assertEqual(len(leakage_rows), 3)
        self.assertIn('701.segd', leakage_rows[1][0])
        self.assertIn('702.segd', leakage_rows[2][0])
        leakage_export = self.root / 'leakage-faults.txt'
        with patch('segd_imager.ui.dailysensorqc.choose_fault_txt_file', return_value=leakage_export):
            daily.save_txt_button.click()
        with leakage_export.open(encoding='utf-8', newline='') as stream:
            exported_points = [
                (row['ffid'], float(row['easting_m']), float(row['northing_m']), row['fault_name'])
                for row in csv.DictReader(stream, delimiter='\t')
            ]
        self.assertEqual(exported_points, [('701', 500010., 4000000., 'Leakage')])
        self.assertIn('1 benzersiz hatalı alıcı noktası kaydedildi', daily.feedback.text())
        self.assertIn('daha sonraki atışlarda limit içine döndü', daily.feedback.text())
        self.assertNotIn('tekrarlı gözlem', daily.feedback.text())
        inspector.setCurrentIndex(inspector.findData('all_sensor_faults'))
        self.assertEqual(daily.map_criterion.currentData(), 'all_sensor_faults')
        all_rows = shot_table_rows(daily.body.document())
        self.assertEqual(len(all_rows), 3)
        self.assertIn('%66,67', ' '.join(all_rows[1]))
        self.assertIn('%33,33', ' '.join(all_rows[2]))
        with patch('segd_imager.ui.dailysensorqc.choose_fault_txt_file') as chooser:
            daily.save_txt_button.click()
        chooser.assert_not_called()
        inspector.setCurrentIndex(0)
        self.assertIsNone(daily.map_criterion.currentData())
        self.assertEqual(shot_table_rows(daily.body.document()), rows)
        daily.measurement_limits['leakage_mohm'][0].setText('2')
        self.assertFalse(daily.save_txt_button.isEnabled())
        self.assertFalse(daily.save_button.isEnabled())

    def test_txt_uses_acquisition_order_and_keeps_failures_at_the_same_instant(self):
        base_time = 1_400_000_000_000_000
        missing = float('nan')
        # At station 201 the failure recurs after a valid pass. Station 202 has
        # only older failures and stays resolved when the input order is rearranged.
        cases = [
            (701, 1, .5e6, .5e6),
            (702, 3, 3e6, 3e6),
            (703, 5, .5e6, missing),
            (801, 4, missing, missing),
            (802, 2, .5e6, .5e6),
            (803, 5, 3e6, 3e6),
        ]
        paths = []
        for ffid, order, leakage, third_leakage in cases:
            path = self.root / f'{ffid}.segd'
            self.assertFalse(path.exists(), 'Each synthetic shot needs a unique filename')
            path.write_bytes(positioned_wired_record(
                ffid, resistance=1000., tilt=0., leakage=leakage, third_leakage=third_leakage,
                timestamp_us=base_time + order * 1_000_000))
            paths.append(path)
        self.window.add_paths(paths)
        self.wait_idle()
        self.window.open_context('dailyqc')
        daily = self.window.sensor_qc.daily_window
        low, high = daily.measurement_limits['leakage_mohm']
        low.setText('1')
        high.setText('5')
        daily.run_button.click()
        self.wait_idle()
        daily.map_criterion.setCurrentIndex(daily.map_criterion.findData('leakage_mohm'))

        output = self.root / 'latest-leakage.txt'
        with patch('segd_imager.ui.dailysensorqc.choose_fault_txt_file', return_value=output):
            daily.save_txt_button.click()
        with output.open(encoding='utf-8', newline='') as stream:
            row, = csv.DictReader(stream, delimiter='\t')
        self.assertEqual((row['ffid'], row['fault_name']), ('703', 'Leakage'))
        self.assertEqual((float(row['easting_m']), float(row['northing_m'])), (500005., 4000000.))

        last = self.root / '901.segd'
        last.write_bytes(positioned_wired_record(901, resistance=1000., tilt=0., leakage=3e6,
                                                 third_leakage=3e6, timestamp_us=base_time + 6_000_000))
        self.window.add_paths([last])
        self.wait_idle()
        daily.run_button.click()
        self.wait_idle()
        self.assertEqual(daily.map_criterion.currentData(), 'leakage_mohm')
        self.assertEqual(len(shot_table_rows(daily.body.document())), 4)
        with patch('segd_imager.ui.dailysensorqc.choose_fault_txt_file') as chooser:
            daily.save_txt_button.click()
        chooser.assert_not_called()
        self.assertIn('daha sonraki atışlarda limit içine döndü', daily.feedback.text())

    def test_daily_screen_and_pdf_use_the_same_receiver_map_snapshot(self):
        data = self.root / 'source.segd'
        data.write_bytes(positioned_record(position_type=1))
        self.window.add_paths([data])
        self.wait_idle()
        self.window.open_context('dailyqc')
        daily = self.window.sensor_qc.daily_window
        self.assertFalse(daily.map_inspect_button.isEnabled())
        low, high = daily.measurement_limits['tilt_pct']
        low.setText('-10')
        high.setText('10')

        export = self.root / 'active-receivers.pdf'
        with (patch('segd_imager.ui.dailysensorqc.receiver_map_section', wraps=receiver_map_section) as section,
              patch('segd_imager.ui.dailysensorqc.choose_pdf_file', return_value=export)):
            daily.run_button.click()
            self.wait_idle()
            self.assertEqual(daily.report['eligible_traces'], 32)
            self.assertTrue(daily.save_button.isEnabled())
            report = daily.report
            self.assertTrue(daily.map_inspect_button.isEnabled())
            daily.map_inspect_button.click()
            self.assertTrue(daily.map_dialog.isVisible())
            daily.map_dialog.zoom_in_button.click()
            self.assertEqual(daily.map_dialog.zoom_label.text(), '%130')
            tilt = daily.map_criterion.findData('tilt_pct')
            self.assertGreaterEqual(tilt, 0)
            with patch.object(daily.map_dialog, 'set_map', wraps=daily.map_dialog.set_map) as update_map:
                daily.map_criterion.setCurrentIndex(tilt)
                update_map.assert_called_once_with(report['receiver_map'], 'tilt_pct')
            self.assertEqual(daily.map_dialog.zoom_label.text(), '%130')
            self.assertIs(daily.report, report)
            self.assertTrue(daily.save_button.isEnabled())
            daily.fullscreen_button.click()
            QTest.qWait(150)
            self.assertTrue(daily.isFullScreen())
            self.assertIs(daily.report, report)
            self.assertEqual(daily.map_criterion.currentData(), 'tilt_pct')
            daily.save_button.click()
            baseline = section.call_args_list[0]
            screen, pdf = section.call_args_list[-2:]
            self.assertIsNone(baseline.kwargs['criterion'])
            self.assertEqual(screen.kwargs, {'criterion': 'tilt_pct', 'daily': True, 'map_width': daily._map_width()})
            self.assertEqual(pdf.kwargs, {'criterion': 'tilt_pct', 'daily': True, 'map_width': None})
        self.assertIs(screen.args[0], daily.body.document())
        self.assertIs(screen.args[1], daily.report['receiver_map'])
        self.assertIs(pdf.args[1], screen.args[1])
        self.assertTrue(export.read_bytes().startswith(b'%PDF-'))
        daily.fullscreen_button.click()
        self.assertFalse(daily.isFullScreen())

        high.setText('12')
        self.assertFalse(daily.save_button.isEnabled())
        daily.run_button.click()
        self.wait_idle()
        self.assertEqual(daily.map_criterion.currentData(), 'tilt_pct')
        self.assertTrue(daily.save_button.isEnabled())
        self.assertEqual(daily.map_dialog.zoom_label.text(), '%100')
        daily.close()
        self.assertFalse(daily.map_dialog.isVisible())
