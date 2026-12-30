from collections import Counter
import csv
from fractions import Fraction
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from segd_imager.io.segd.reader import SegdError, inspect_file, read_trace_header
from segd_imager.qc.daily_sensor_qc import parse_percent, shot_success, summarize_metric
from segd_imager.qc.sensor_qc import BASE_FIELDS, FIELDS, classify, limits_from_text, load_test_csv, recorder_status
from tests.fixture_factory import sensor_qc_record


def write_measurements(path, uid, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow(dict({'record_uid': uid, 'test_reference': 'SYNTHETIC TEST'}, **row))


class SensorQCTests(unittest.TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)

    def test_daily_success_weights_shots_equally_and_compares_exact_percentages(self):
        key = 'leakage_mohm'
        rates = [shot_success(Counter(passed), eligible) for passed, eligible in (
            ({'pass': 1, 'fail': 1}, 2), ({'pass': 8, 'fail': 2}, 10))]
        shots = [{'success': {key: rate}} for rate in rates]
        target = parse_percent('65,0')
        self.assertEqual(summarize_metric(shots, key, target),
                         {'average': (65, 65), 'complete': 2, 'status': 'pass'})
        self.assertEqual(summarize_metric(shots, key, parse_percent('65,00001'))['status'], 'fail')
        partial = shot_success(Counter({'pass': 1, 'fail': 1, 'unknown': 2}), 4)
        self.assertEqual(partial, (25, 75))
        self.assertIsNone(shot_success(Counter({'unknown': 4}), 4))
        shots.append({'success': {key: None}})
        result = summarize_metric(shots, key, target)
        self.assertEqual(result, {'average': (Fraction(130, 3), Fraction(230, 3)),
                                  'complete': 2, 'status': 'unknown'})
        self.assertEqual(summarize_metric(shots, key, parse_percent('40'))['status'], 'pass')
        self.assertEqual(summarize_metric(shots, key, parse_percent('80'))['status'], 'fail')
        self.assertEqual(summarize_metric(shots[-1:], key, parse_percent('0'))['status'], 'unknown')
        for invalid in ('-1', '100.0001', '1e2', 'nan'):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                parse_percent(invalid)

    def test_standard_result_and_exact_header_bytes(self):
        for revision in ('3.0', '3.1'):
            path = self.root/f'{revision}.segd'
            raw = sensor_qc_record(revision)
            path.write_bytes(raw)
            indexed = inspect_file(path)
            self.assertEqual(indexed.errors, [])
            record, = indexed.records
            self.assertEqual([recorder_status(trace) for trace in record.traces],
                             ['pass', 'fail', 'warning', 'unknown', 'ambiguous'])
            for ordinal, trace in enumerate(record.traces, 1):
                self.assertEqual(trace.scan_type, 1)
                self.assertEqual(trace.header_offset, 192 + (ordinal-1)*140)
                self.assertEqual(read_trace_header(record, ordinal), raw[trace.header_offset:trace.data_offset])
            first = record.traces[0].sensor_test
            self.assertEqual((first.offset, first.timestamp_us, first.serial), (244, 123_456_789, 'SYNTH-1'))
            self.assertEqual(record.traces[4].sensor_test_blocks, 2)
            m = [trace.sensor_measurements[0] for trace in record.traces[:4]]
            self.assertEqual([(v.key, v.value) for v in m[:3]],
                             [('resistance_ohm', 450.), ('leakage_mohm', 1.5), ('tilt_pct', -7.5)])
            self.assertEqual((m[1].minimum, m[1].maximum), (1., 5.))
            self.assertAlmostEqual(m[3].value, math.degrees(.125))
            csv_path = self.root/'mapping.csv'
            write_measurements(csv_path, record.uid, [dict(trace_index=1, trace_number=2, tilt_deg=3)])
            with self.assertRaisesRegex(ValueError, 'trace_number'):
                load_test_csv(csv_path, record.uid, len(record.traces), traces=record.traces)
            self.assertEqual(path.read_bytes(), raw)
            path.write_bytes(raw + b'\0')
            with self.assertRaisesRegex(SegdError, 'Kaynak değişti'):
                read_trace_header(record, 1)

    def test_nonfinite_measurements_cannot_pass_or_hide_a_confirmed_failure(self):
        for invalid in (float('nan'), float('inf'), -float('inf'), None):
            values = {'tilt_pct': invalid, 'resistance_ohm': 800.}
            rules = {'tilt_pct': (-10., 10.)}
            self.assertEqual(classify(values, rules), 'unknown')
            self.assertEqual(classify(values, dict(rules, resistance_ohm=(900., 1250.))), 'fail')
        for limit in (-10., 10.):
            self.assertEqual(classify({'tilt_pct': limit}, rules), 'pass')

    def test_leakage_units_and_incomplete_measurements(self):
        path = self.root/'test.csv'
        write_measurements(path, 'record-A', [dict(trace_index=1, leakage_mohm=5, leakage_ua=.5, noise_rms=4,
                                                  noise_unit='uV_rms', test_time_utc='2026-11-10T12:00:00Z'),
                                             dict(trace_index=2, leakage_mohm=4.99),
                                             dict(trace_index=3, leakage_mohm=10),
                                             dict(trace_index=4, leakage_ua=.51)])
        tests = load_test_csv(path, 'record-A', 5)
        rules = limits_from_text({'leakage_mohm': ('5', ''), 'leakage_ua': ('', '.5')})
        self.assertEqual([classify(tests.rows.get(i, {}), rules) for i in range(1, 6)],
                         ['pass', 'fail', 'unknown', 'fail', 'unknown'])
        self.assertEqual(tests.noise_unit, 'uV_rms')
        self.assertEqual(tests.test_times_utc[1], '2026-11-10T12:00:00+00:00')
        self.assertEqual(classify(tests.rows[1], {}), 'unconfigured')

    def test_csv_rejects_stale_binding_duplicates_nonfinite_and_mixed_units(self):
        path = self.root/'test.csv'
        cases = [([dict(trace_index=1, record_uid='different', tilt_deg=5)], 'UID'),
                 ([dict(trace_index=1, tilt_deg=5)]*2, 'yinelenmiş'),
                 ([dict(trace_index=1, leakage_ua='NaN')], 'sonlu'),
                 ([dict(trace_index=1, noise_rms=1, noise_unit='uV_rms'),
                   dict(trace_index=2, noise_rms=1, noise_unit='ug_rms')], 'birimi')]
        for rows, error in cases:
            with self.subTest(error=error):
                write_measurements(path, 'record-A', rows)
                with self.assertRaisesRegex(ValueError, error):
                    load_test_csv(path, 'record-A', 5)

    def test_hover_values_require_a_db_reference_and_accept_old_csv(self):
        path = self.root/'test.csv'
        write_measurements(path, 'A', [dict(trace_index=1, noise_db=-64)])
        with self.assertRaisesRegex(ValueError, 'noise_db_reference'):
            load_test_csv(path, 'A', 2)
        write_measurements(path, 'A', [dict(trace_index=1, noise_db=-64, noise_db_reference='1 V RMS', leakage_mv=.6)])
        source = load_test_csv(path, 'A', 2)
        self.assertEqual(source.rows[1], {'noise_db':-64., 'leakage_mv':.6})
        self.assertEqual(source.noise_db_reference, '1 V RMS')
        with path.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, BASE_FIELDS)
            writer.writeheader()
            writer.writerow(dict(record_uid='A', trace_index=1, resistance_ohm=1000, test_reference='LEGACY'))
        self.assertEqual(load_test_csv(path, 'A', 2).rows, {1: {'resistance_ohm':1000.}})
