"""Joint daily QC uses per-channel outcomes and exposes both daily denominators."""
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

from segd_imager.io.segd.reader import inspect_file
from segd_imager.qc.daily_sensor_qc import evaluate_daily
from tests.test_comparison_ui import MainViewFixtureCase
from tests.test_sensor_qc_ui import wired_record


RULES = {'tilt_pct': (-10., 10.), 'leakage_mohm': (1., None), 'resistance_ohm': (900., 1250.)}


class DailyCombinationTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.records = []
        for ffid in (701, 702):
            path = self.root / f'{ffid}.segd'
            path.write_bytes(wired_record(ffid, leakage_at_third=3e6 if ffid == 702 else .5e6))
            record, = inspect_file(path).records
            self.records.append(record)

    @staticmethod
    def analyze(records, rules, signal_checks=None):
        return evaluate_daily(records, rules, {}, {}, signal_checks or {}, Event(),
                              lambda _done, _total: None)

    def test_pooled_channel_rates_differ_from_equal_weight_shot_rates(self):
        first, second = self.records
        pair_only = replace(second.traces[1], sensor_measurements=tuple(
            replace(measurement, value=3.) if measurement.key == 'leakage_mohm' else measurement
            for measurement in second.traces[1].sensor_measurements))
        partial = replace(second.traces[2],
                          sensor_measurements=tuple(m for m in second.traces[2].sensor_measurements
                                                    if m.key != 'tilt_pct'))
        second = replace(second, traces=[second.traces[0], pair_only, partial])
        signal = {record.uid: (frozenset((record.traces[0].header_offset,)), len(record.traces), len(record.traces))
                  for record in (first, second)}
        report = self.analyze([first, second], RULES, signal)
        expected = {
            'tilt_resistance': (2, 2, 1, 2, (40, 60), (Fraction(100, 3), Fraction(175, 3))),
            'tilt_leakage': (1, 3, 1, 1, (20, 40), (Fraction(50, 3), Fraction(125, 3))),
            'leakage_resistance': (2, 3, 0, 1, (40, 40), (Fraction(125, 3), Fraction(125, 3))),
            'tilt_leakage_resistance': (1, 3, 1, 1, (20, 40), (Fraction(50, 3), Fraction(125, 3))),
        }
        for key, values in expected.items():
            with self.subTest(combination=key):
                row = report['combinations'][key]
                self.assertTrue(row['configured'])
                self.assertEqual(row['eligible'], 5)
                fields = ('pass', 'fail', 'unknown', 'common_fail', 'pooled', 'average')
                self.assertEqual(tuple(row[k] for k in fields), values)
        self.assertEqual([shot['combinations']['tilt_resistance']['common_fail'] for shot in report['shots']], [1, 1])
        self.assertEqual([shot['combinations']['tilt_leakage_resistance']['common_fail'] for shot in report['shots']], [1, 0])
        self.assertEqual([shot['excluded'] for shot in report['shots']], [1, 1])

    def test_unchecked_shot_has_no_channel_denominator_and_limited_pairs_remain_visible(self):
        first, second = self.records
        rules = {key: RULES[key] for key in ('tilt_pct', 'resistance_ohm')}
        report = self.analyze([first, second], rules, {second.uid: (frozenset(), 0, 4)})
        self.assertTrue(report['coverage_incomplete'])
        self.assertIsNone(report['shots'][1]['eligible'])
        row = report['combinations']['tilt_resistance']
        self.assertEqual((row['pass'], row['eligible'], row['common_fail']), (2, 3, 1))
        self.assertEqual(row['pooled'], (Fraction(200, 3), Fraction(200, 3)))
        self.assertEqual(row['average'], (Fraction(100, 3), Fraction(250, 3)))
        self.assertFalse(report['combinations']['tilt_leakage']['configured'])
        self.assertIsNone(report['combinations']['tilt_leakage']['pooled'])


class DailyCombinationUITests(MainViewFixtureCase):
    def test_daily_document_keeps_combination_summary_without_a_second_shot_table(self):
        path = self.root / '701.segd'
        path.write_bytes(wired_record(701))
        window = self.window
        window.add_paths([path])
        self.wait_idle()
        window.open_context('dailyqc')
        daily = window.sensor_qc.daily_window
        for key, bounds in RULES.items():
            for field, value in zip(daily.measurement_limits[key], bounds, strict=True):
                field.setText('' if value is None else str(value))
        daily.run_button.click()
        self.wait_idle()
        text = daily.body.toPlainText()
        self.assertIn('Ölçüm kombinasyonları ve ortak hatalar', text)
        self.assertIn('Tilt & Leakage & Resistance', text)
        self.assertIn('Atış bazında sağlıklı kanal oranları', text)
        self.assertNotIn('Atış bazında kombinasyonlar', text)
        self.assertIn('Ortak hata', text)
        self.assertIn('1 (%33,33)', text)
        self.assertIn('Üçlü hata ilgili üç ikili sayımda da yer alır.', text)
        self.assertTrue(daily.save_button.isEnabled())
        export = self.root / 'joint-qc.pdf'
        with patch('segd_imager.ui.dailysensorqc.choose_pdf_file', return_value=export):
            daily.save_button.click()
        self.assertTrue(export.read_bytes().startswith(b'%PDF-'))
