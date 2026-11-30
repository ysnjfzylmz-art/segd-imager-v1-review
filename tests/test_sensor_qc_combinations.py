"""Truth table for the shared joint sensor QC decisions."""
import unittest

from segd_imager.qc.sensor_qc_combinations import COMBINATIONS, combo_summary, count_combinations, new_combo_counts


class SensorQCCombinationTests(unittest.TestCase):
    def test_counts_joint_success_on_the_same_channel(self):
        rules = {'tilt_pct': (-8, 8), 'resistance_ohm': (900, 1250), 'leakage_mohm': (2, None)}
        rows = [(-8, 900, 2), (12, 1000, 3), (3, 1400, None),
                (3, 1000, 1.5), (None, 1250, 3)]
        counts = new_combo_counts(rules)
        for row in rows:
            count_combinations(counts, dict(zip(rules, row, strict=True)), rules)

        summary = combo_summary(counts, len(rows))
        expected = {
            'tilt_resistance': (2, 2, 1),
            'tilt_leakage': (1, 2, 2),
            'leakage_resistance': (3, 2, 0),
            'tilt_leakage_resistance': (1, 3, 1),
        }
        for key, outcome in expected.items():
            with self.subTest(key=key):
                self.assertTrue(summary[key]['configured'])
                self.assertEqual(summary[key]['eligible'], len(rows))
                self.assertEqual(tuple(summary[key][status] for status in ('pass', 'fail', 'unknown')), outcome)

    def test_missing_limit_disables_the_combination_but_missing_sample_does_not(self):
        rules = {'tilt_pct': (None, 10), 'resistance_ohm': (900, None), 'leakage_mohm': (None, None)}
        counts = new_combo_counts(rules)
        self.assertEqual(set(counts), {'tilt_resistance'})
        count_combinations(counts, {'tilt_pct': float('nan'), 'resistance_ohm': 1000}, rules)
        summary = combo_summary(counts, 1)
        self.assertEqual(set(summary), set(COMBINATIONS))
        self.assertEqual(summary['tilt_resistance']['unknown'], 1)
        self.assertEqual(summary['tilt_resistance']['pass'], 0)
        self.assertFalse(summary['tilt_leakage']['configured'])

    def test_common_failure_counts_only_the_intersection_within_each_trace(self):
        rules = {'tilt_pct': (-8, 8), 'resistance_ohm': (900, 1250), 'leakage_mohm': (2, None)}
        rows = [(12, 1000, 3), (0, 1400, 3), (0, 1000, 1), (12, 1400, 3),
                (12, 1400, 1), (12, 1400, float('nan')), (8, 1250, 2)]
        counts = new_combo_counts(rules)
        for row in rows:
            count_combinations(counts, dict(zip(rules, row, strict=True)), rules)

        summary = combo_summary(counts, len(rows))
        self.assertEqual({key: row['common_fail'] for key, row in summary.items()}, {
            'tilt_resistance': 3, 'tilt_leakage': 1, 'leakage_resistance': 1, 'tilt_leakage_resistance': 1,
        })
        self.assertEqual(summary['tilt_resistance']['fail'], 5)
        self.assertEqual(summary['tilt_leakage_resistance']['pass'], 1)
