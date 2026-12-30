import csv
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from segd_imager.export.sensor_fault_points import fault_export_rows, write_fault_points


class SensorFaultPointsExportTest(unittest.TestCase):
    def setUp(self):
        self.pair = 'tilt_resistance'
        self.first = dict(
            easting_m=531234.125, northing_m=4398123.375, ffid=101,
            trace_index=5, trace_number=2, crs_signature='crs-a',
            criteria=('tilt_pct', 'resistance_ohm', self.pair),
        )
        self.second = dict(self.first, ffid=102, criteria=('leakage_mohm',))
        self.third = dict(self.first, ffid=103, trace_index=8, trace_number=7, criteria=('tilt_pct',))
        self.report = {'fault_rows': (self.second, self.first, self.third)}

    def test_selects_only_individual_metrics_or_same_trace_combinations(self):
        self.assertEqual(fault_export_rows(self.report, None), ())
        self.assertEqual(fault_export_rows(self.report, 'all_sensor_faults'), ())
        self.assertEqual(fault_export_rows(self.report, 'tilt_pct'), (self.first, self.third))
        self.assertEqual(fault_export_rows(self.report, self.pair), (self.first,))
        self.assertEqual(fault_export_rows(self.report, 'noise_rms'), ())

    def test_writes_only_selected_fault_and_preserves_first_observation_at_each_point(self):
        with TemporaryDirectory() as folder:
            output = Path(folder) / 'hatalı alıcılar.txt'
            self.assertEqual(write_fault_points(output, fault_export_rows(self.report, 'tilt_pct'), 'Tilt'), 1)
            with output.open(encoding='utf-8', newline='') as stream:
                self.assertEqual(list(csv.reader(stream, delimiter='\t')), [
                    ['ffid', 'easting_m', 'northing_m', 'fault_name'],
                    ['101', '531234.125', '4398123.375', 'Tilt'],
                ])

    def test_distinct_points_require_exact_match_on_both_coordinates(self):
        easting, northing = self.first['easting_m'], self.first['northing_m']
        nearby_easting = math.nextafter(easting, math.inf)
        nearby_northing = math.nextafter(northing, math.inf)
        rows = (
            self.first,
            dict(self.first, ffid=102, easting_m=nearby_easting),
            dict(self.first, ffid=103, northing_m=nearby_northing),
            self.third,
        )
        with TemporaryDirectory() as folder:
            output = Path(folder) / 'faults.txt'
            self.assertEqual(write_fault_points(output, rows, 'Tilt'), 3)
            with output.open(encoding='utf-8', newline='') as stream:
                points = [(float(row['easting_m']), float(row['northing_m']))
                          for row in csv.DictReader(stream, delimiter='\t')]
        self.assertEqual(points, [(easting, northing), (nearby_easting, northing), (easting, nearby_northing)])

    def test_failed_write_preserves_preexisting_output(self):
        with TemporaryDirectory() as folder:
            output = Path(folder) / 'faults.txt'
            output.write_text('previous export', encoding='utf-8')
            with self.assertRaises(KeyError):
                write_fault_points(output, (self.first, {}), 'Tilt')
            with self.assertRaisesRegex(ValueError, 'birden fazla koordinat sistemi'):
                write_fault_points(output, (self.first, dict(self.third, crs_signature='crs-b')), 'Tilt')
            self.assertEqual(output.read_text(encoding='utf-8'), 'previous export')
            self.assertEqual(list(Path(folder).iterdir()), [output])
