import copy
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from segd_imager.geometry.csv_geometry import GeometryFrame, GeometryRow, GeometryTable
from segd_imager.io.segd.reader import inspect_file
from segd_imager.stack import preparation
from tests.fixture_factory import record


class StackPreparationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.path = Path(self.tmp.name) / 'input.segd'
        self.path.write_bytes(record(ffid=42) + record(ffid=42))
        result = inspect_file(self.path)
        self.assertEqual(result.errors, [])
        self.records = result.records

    def tearDown(self):
        self.tmp.cleanup()

    @staticmethod
    def checks(report):
        return {check['id']: check for check in report['checks']}

    def geometry(self, selected):
        rows = tuple(GeometryRow(r.uid, i, t.number, t.channel_set,
                                 f's-{r.uid}', f'r-{i}', 0., 0., 10.*i, 0.)
                     for r in selected for i, t in enumerate(r.traces))
        return GeometryTable(rows, GeometryFrame('fixture-local', 'local_metric'),
                             '<synthetic>', '0'*64, 'fixture-geometry-1')

    def test_empty_selection_is_controlled_independent_report(self):
        result = preparation.build_stack_preparation([])
        checks = self.checks(result)
        self.assertEqual((result['selected_event_count'], result['selected_trace_count']), (0, 0))
        self.assertEqual(checks['selection']['status'], 'blocked')
        self.assertEqual(checks['geometry']['status'], 'unknown')
        self.assertEqual(checks['timing']['status'], 'unknown')
        self.assertFalse(result['can_generate_stack'])
        self.assertEqual(result['aggregate_status'], 'blocked')
        json.dumps(result, allow_nan=False)

    def test_unknown_prerequisites_are_not_reported_as_failed_measurements(self):
        result = preparation.build_stack_preparation(self.records)
        checks = self.checks(result)
        self.assertEqual(set(checks), {'selection', 'source_integrity', 'geometry', 'timing',
                         'amplitude', 'correlation', 'component', 'statics', 'velocity',
                         'masks', 'acquisition_domain', 'engine'})
        self.assertEqual(checks['selection']['status'], 'ready')
        self.assertEqual(checks['source_integrity']['status'], 'ready')
        for key in ('geometry', 'timing', 'amplitude', 'correlation', 'component',
                    'statics', 'velocity', 'masks', 'acquisition_domain'):
            self.assertEqual(checks[key]['status'], 'unknown', key)
            self.assertTrue(checks[key]['blocking'])
        self.assertTrue(checks['timing']['structural_grid_valid'])
        self.assertFalse(checks['timing']['trigger_verified'])
        self.assertFalse(checks['timing']['absolute_time_verified'])
        self.assertFalse(checks['masks']['automatic_exclusions_applied'])
        self.assertEqual(checks['engine']['status'], 'blocked')
        self.assertEqual(result['selected_trace_count'], 6)
        self.assertEqual(result['sample_reads'], 0)
        json.dumps(result, allow_nan=False)

    def test_uid_not_ffid_deduplication_and_stable_selection_hash(self):
        first = preparation.build_stack_preparation(self.records)
        second = preparation.build_stack_preparation(list(reversed(self.records)) + self.records)
        self.assertEqual(first['selected_event_count'], 2)
        self.assertEqual([entry['ffid'] for entry in first['selection']], [42, 42])
        self.assertEqual(second['selected_event_count'], 2)
        self.assertEqual(first['selection_hash'], second['selection_hash'])
        self.assertEqual(second['source_event_uids'], sorted(r.uid for r in self.records))
        self.assertEqual(self.checks(second)['selection']['duplicate_uid_count'], 2)

    def test_unknown_trace_start_does_not_become_a_valid_grid(self):
        selected = self.records[0]
        selected.traces[0] = replace(selected.traces[0], timing_known=False)
        timing = self.checks(preparation.build_stack_preparation([selected]))['timing']
        self.assertEqual(timing['status'], 'blocked')
        self.assertFalse(timing['structural_grid_valid'])

    def test_conflicting_duplicate_uid_is_blocked(self):
        copied = copy.deepcopy(self.records[0])
        copied.traces[0] = replace(copied.traces[0], dt=.004)
        result = preparation.build_stack_preparation([self.records[0], copied])
        self.assertEqual(result['selected_event_count'], 1)
        self.assertEqual(self.checks(result)['selection']['status'], 'blocked')

    def test_current_index_missing_uid_blocks_selection(self):
        result = preparation.build_stack_preparation(self.records, current_records=self.records[:1])
        self.assertEqual(self.checks(result)['selection']['status'], 'blocked')
        self.assertEqual(self.checks(result)['source_integrity']['status'], 'ready')

    def test_changed_source_is_blocked_without_reindexing_or_modifying_it(self):
        self.path.write_bytes(self.path.read_bytes() + b'changed')
        before = self.path.read_bytes()
        result = preparation.build_stack_preparation(self.records)
        self.assertEqual(self.checks(result)['source_integrity']['status'], 'blocked')
        self.assertEqual(self.path.read_bytes(), before)
        self.assertFalse(result['source_files_modified'])

    def test_missing_source_is_controlled(self):
        self.path.unlink()
        result = preparation.build_stack_preparation(self.records)
        self.assertEqual(self.checks(result)['source_integrity']['status'], 'blocked')

    def test_invalid_record_boundaries_are_blocked(self):
        self.records[0].end = self.path.stat().st_size + 1
        result = preparation.build_stack_preparation(self.records)
        self.assertEqual(self.checks(result)['source_integrity']['status'], 'blocked')

    def test_one_stat_per_source_no_payload_reads_or_raw_writes(self):
        original = self.path.read_bytes()
        fingerprints = [r.fingerprint for r in self.records]
        with patch.object(preparation, 'fingerprint', wraps=preparation.fingerprint) as stat:
            with patch.object(Path, 'open', side_effect=AssertionError('No source read/write allowed')):
                result = preparation.build_stack_preparation(self.records, self.geometry(self.records))
        self.assertEqual(stat.call_count, 1)
        self.assertEqual(self.checks(result)['source_integrity']['checked_source_count'], 1)
        self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual([r.fingerprint for r in self.records], fingerprints)

    def test_full_geometry_matches_complete_index_but_does_not_unlock_stack(self):
        selected = self.records
        result = preparation.build_stack_preparation(selected, self.geometry(selected))
        self.assertTrue(result['geometry_ready'])
        self.assertFalse(result['field_verified'])
        self.assertFalse(self.checks(result)['geometry']['field_verified'])
        self.assertEqual(self.checks(result)['geometry']['status'], 'ready')
        self.assertEqual(result['geometry']['matched_trace_count'], 6)
        self.assertFalse(result['can_generate_stack'])
        self.assertEqual(result['aggregate_status'], 'blocked')
        self.assertEqual(self.checks(result)['component']['status'], 'unknown')
        json.dumps(result, allow_nan=False)

    def test_partial_geometry_blocks_only_geometry_dimension(self):
        table = self.geometry(self.records)
        partial = replace(table, rows=table.rows[:-1])
        result = preparation.build_stack_preparation(self.records, partial)
        self.assertFalse(result['geometry_ready'])
        self.assertEqual(result['geometry']['missing_trace_count'], 1)
        self.assertEqual(self.checks(result)['geometry']['status'], 'blocked')
        self.assertEqual(self.checks(result)['correlation']['status'], 'unknown')

    def test_nonfinite_timing_blocked_and_strict_json_safe(self):
        self.records[0].traces[0] = replace(self.records[0].traces[0], dt=float('nan'))
        result = preparation.build_stack_preparation(self.records)
        self.assertEqual(self.checks(result)['timing']['status'], 'blocked')
        self.assertFalse(self.checks(result)['timing']['structural_grid_valid'])
        json.dumps(result, allow_nan=False)

    def test_metadata_only_record_without_waveform_cannot_be_timing_ready(self):
        self.records[0].traces.clear()
        result = preparation.build_stack_preparation(self.records)
        self.assertEqual(self.checks(result)['timing']['status'], 'blocked')
        self.assertEqual(result['selected_trace_count'], 3)

    def test_known_correlation_does_not_override_other_unknown_dimensions(self):
        for state, expected in (('correlated', 'ready'), ('not_applicable', 'not_applicable'),
                                ('uncorrelated', 'blocked'), ('unknown', 'unknown')):
            with self.subTest(state=state):
                for entry in self.records:
                    entry.metadata['correlation_state'] = state
                result = preparation.build_stack_preparation(self.records)
                checks = self.checks(result)
                self.assertEqual(checks['correlation']['status'], expected)
                self.assertEqual(checks['timing']['status'], 'unknown')
                self.assertFalse(result['can_generate_stack'])

    def test_correlated_uncorrelated_mix_is_explicitly_blocked(self):
        self.records[0].metadata['correlation_state'] = 'correlated'
        self.records[1].metadata['correlation_state'] = 'uncorrelated'
        result = preparation.build_stack_preparation(self.records)
        check = self.checks(result)['correlation']
        self.assertEqual(check['status'], 'blocked')
        self.assertIn('aynı flow', check['reasons'][0])

    def test_marine_navigation_indication_blocks_land_acceptance(self):
        self.records[0].metadata['acquisition_context'] = 'marine_navigation_tokens'
        result = preparation.build_stack_preparation(self.records, self.geometry(self.records))
        self.assertEqual(self.checks(result)['acquisition_domain']['status'], 'blocked')
        self.assertTrue(result['geometry_ready'])
        self.assertFalse(result['can_generate_stack'])
        self.assertIn('otomatik geçilmedi', self.checks(result)['acquisition_domain']['reasons'][0])

    def test_unknown_units_do_not_invent_physical_calibration_requirement(self):
        result = preparation.build_stack_preparation(self.records)
        check = self.checks(result)['amplitude']
        self.assertEqual(check['status'], 'unknown')
        self.assertIn('her tanısal stack için zorunlu değildir', check['reasons'][0])
        self.assertFalse(check['calibration_applied_by_preparation'])
        self.records[0].metadata['physical_units'] = 'Pa'
        self.records[1].metadata['physical_units'] = 'm/s'
        result = preparation.build_stack_preparation(self.records)
        self.assertEqual(self.checks(result)['amplitude']['status'], 'blocked')

    def test_recorder_warning_and_edit_do_not_auto_exclude(self):
        self.records[0].traces[0] = replace(self.records[0].traces[0], edit_code=2)
        self.records[0].metadata['trailer_blocks'] = 1
        self.records[0].warnings.append('WARNING: synthetic recorder test')
        result = preparation.build_stack_preparation(self.records)
        check = self.checks(result)['masks']
        self.assertEqual(check['status'], 'unknown')
        self.assertEqual(check['recorder_edit_trace_count'], 1)
        self.assertEqual(check['trailer_record_count'], 1)
        self.assertFalse(check['automatic_exclusions_applied'])
        self.assertEqual(result['selected_trace_count'], 6)

    def test_selection_record_and_trace_budgets_are_controlled(self):
        with patch.object(preparation, 'MAX_RECORDS', 1):
            result = preparation.build_stack_preparation(self.records)
        self.assertTrue(result['selection_truncated'])
        self.assertEqual(result['selected_event_count'], 1)
        self.assertEqual(self.checks(result)['selection']['status'], 'blocked')
        with patch.object(preparation, 'MAX_TRACES', 2):
            result = preparation.build_stack_preparation(self.records)
        self.assertTrue(result['selection_truncated'])
        self.assertEqual(result['selected_trace_count'], 0)
        self.assertEqual(self.checks(result)['selection']['status'], 'blocked')
        with patch.object(preparation, 'MAX_TRACES', 3):
            result = preparation.build_stack_preparation([self.records[0], self.records[0]])
        self.assertEqual(result['selected_trace_count'], 3)
        self.assertFalse(result['selection_truncated'])

    def test_schema_matches_runtime_scope_states_and_budget(self):
        path = Path(preparation.__file__).with_name('preparation_schema.json')
        schema = json.loads(path.read_text(encoding='utf-8'))
        self.assertEqual(schema['algorithm_version'], preparation.ALGORITHM_VERSION)
        self.assertEqual(tuple(schema['readiness']['states']), preparation.READINESS_STATES)
        self.assertEqual(schema['input_conditions']['max_selected_records'], preparation.MAX_RECORDS)
        self.assertEqual(schema['input_conditions']['max_selected_traces'], preparation.MAX_TRACES)


if __name__ == '__main__':
    unittest.main()
