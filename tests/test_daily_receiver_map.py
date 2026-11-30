"""Daily QC maps active observations of completely verified shots."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

from PySide6.QtTest import QTest

from segd_imager.io.segd.position import ReceiverPosition
from segd_imager.io.segd.reader import inspect_file
from segd_imager.qc.daily_sensor_qc import evaluate_daily
from segd_imager.ui.receiver_map import receiver_map_section
from tests.test_comparison_ui import MainViewFixtureCase
from tests.test_fk_geometry import positioned_record
from tests.test_sensor_qc_ui import wired_record


class DailyReceiverMapTests(unittest.TestCase):
    def test_daily_map_records_eligible_traces_even_when_a_sensor_limit_fails(self):
        with TemporaryDirectory() as directory:
            records = []
            for ffid in (307, 504):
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

    def test_daily_map_uses_observed_wired_measurements_across_repeated_receivers(self):
        with TemporaryDirectory() as directory:
            records = []
            for ffid, leakage, missing_tilt in ((307, .5e6, ()), (504, 3e6, (4,))):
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


class DailyReceiverMapUITests(MainViewFixtureCase):
    def test_daily_screen_and_pdf_use_the_same_receiver_map_snapshot(self):
        data = self.root / 'source.segd'
        data.write_bytes(positioned_record(position_type=1))
        self.window.add_paths([data])
        self.wait_idle()
        self.window.open_context('dailyqc')
        daily = self.window.sensor_qc.daily_window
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
            tilt = daily.map_criterion.findData('tilt_pct')
            self.assertGreaterEqual(tilt, 0)
            daily.map_criterion.setCurrentIndex(tilt)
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
