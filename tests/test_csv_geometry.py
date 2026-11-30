import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest
from types import SimpleNamespace

from segd_imager.geometry.csv_geometry import (
    CSV_COLUMNS, GeometryError, GeometryFrame, GeometryRow, GeometryTable,
    join_geometry, load_geometry_csv, write_geometry_template,
)
from segd_imager.io.segd.reader import Record, Trace, inspect_file
from tests.fixture_factory import record


def metadata(uid='event-a', count=2, path='raw.segd'):
    return Record(path, 0, 0, 0, 42, '2.1', '8058', None, uid, (0, 0),
                  [Trace(i + 1, 1, 1, 0, 10, .002, 0., 0) for i in range(count)])


class CsvGeometryTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.path = Path(self.temp.name) / 'geometry.csv'
        self.frame = GeometryFrame('survey-local-origin-2026', 'local_metric')

    def tearDown(self):
        self.temp.cleanup()

    def csv(self, rows=None, header=CSV_COLUMNS, encoding='utf-8-sig'):
        if rows is None:
            rows = [['event-a', 0, 1, 1, 'source-A', 'occupation-R1', -3, -4, 0, 0],
                    ['event-a', 1, 2, 1, 'source-A', 'occupation-R2', -3, -4, 3, 4]]
        with self.path.open('w', encoding=encoding, newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            writer.writerows(rows)
        return self.path

    def assert_code(self, expected, callback):
        with self.assertRaises(GeometryError) as caught:
            callback()
        self.assertEqual(caught.exception.code, expected)

    def test_exact_uid_join_midpoint_and_full_offset(self):
        table = load_geometry_csv(self.csv(), self.frame)
        result = join_geometry([metadata()], table)
        self.assertTrue(result['complete'])
        self.assertEqual((result['matched_trace_count'], result['missing_trace_count'],
                          result['conflict_count'], result['extra_row_count']), (2, 0, 0, 0))
        first, second = result['traces']
        self.assertEqual((first['midpoint_x_m'], first['midpoint_y_m'], first['offset_m']), (-1.5, -2., 5.))
        self.assertEqual((second['midpoint_x_m'], second['midpoint_y_m'], second['offset_m']), (0., 0., 10.))
        self.assertEqual(result['frame']['axis_order'], ['Easting', 'Northing'])
        self.assertEqual(result['frame']['units'], 'm')
        json.dumps(result, allow_nan=False)

    def test_duplicate_ffid_different_uids_and_repeat_source_location(self):
        self.csv([['event-a', 0, 1, 1, 'S1', 'R1', 0, 0, 3, 4],
                  ['event-b', 0, 1, 1, 'S1', 'R1', 0, 0, 3, 4]])
        result = join_geometry([metadata(count=1), metadata('event-b', 1)],
                               load_geometry_csv(self.path, self.frame))
        self.assertTrue(result['complete'])
        self.assertEqual([trace['record_uid'] for trace in result['traces']], ['event-a', 'event-b'])
        self.assertEqual(metadata().ffid, metadata('event-b').ffid)

    def test_missing_extra_out_of_range_and_metadata_conflicts(self):
        self.csv([['event-a', 0, 99, 2, 'S1', 'R1', 0, 0, 3, 4],
                  ['event-a', 7, 8, 1, 'S1', 'R8', 0, 0, 6, 8],
                  ['unknown-event', 0, 1, 1, 'S1', 'R1', 0, 0, 3, 4]])
        result = join_geometry([metadata()], load_geometry_csv(self.path, self.frame))
        self.assertFalse(result['complete'])
        self.assertEqual((result['matched_trace_count'], result['missing_trace_count'],
                          result['conflict_count'], result['extra_row_count']), (0, 1, 1, 2))
        self.assertEqual(result['conflicts'][0]['reasons'], ['trace_metadata_mismatch'])
        self.assertEqual(result['missing'], [{'record_uid': 'event-a', 'trace_index': 1}])

    def test_extra_rows_allow_selected_subset_and_empty_selection_is_not_complete(self):
        table = load_geometry_csv(self.csv(), self.frame)
        result = join_geometry([metadata(count=1)], table)
        self.assertTrue(result['complete'])
        self.assertEqual(result['extra_row_count'], 1)
        self.assertFalse(join_geometry([], table)['complete'])

    def test_source_event_and_global_identity_coordinate_conflicts(self):
        scenarios = [
            ([['event-a', 0, 1, 1, 'S1', 'R1', 0, 0, 3, 4],
              ['event-a', 1, 2, 1, 'S2', 'R2', 1, 0, 6, 8]], 'source_event_conflict'),
            ([['event-a', 0, 1, 1, 'S1', 'R1', 0, 0, 3, 4],
              ['event-b', 0, 1, 1, 'S1', 'R2', 1, 0, 6, 8]], 'source_position_conflict'),
            ([['event-a', 0, 1, 1, 'S1', 'R1', 0, 0, 3, 4],
              ['event-b', 0, 1, 1, 'S1', 'R1', 0, 0, 6, 8]], 'receiver_occupation_conflict'),
        ]
        for rows, reason in scenarios:
            with self.subTest(reason=reason):
                result = join_geometry([metadata()], load_geometry_csv(self.csv(rows), self.frame))
                self.assertFalse(result['complete'])
                self.assertIn(reason, result['conflicts'][0]['reasons'])

    def test_headers_must_be_exact_no_duplicate_missing_extra_or_reordered(self):
        for header in (CSV_COLUMNS[:-1], CSV_COLUMNS + ('extra',),
                       CSV_COLUMNS[:-1] + ('sx_m',), tuple(reversed(CSV_COLUMNS))):
            with self.subTest(header=header):
                self.assert_code('InvalidHeader', lambda: load_geometry_csv(self.csv([], header), self.frame))

    def test_duplicate_key_rejected_even_for_same_coordinates(self):
        row = ['event-a', 0, 1, 1, 'S1', 'R1', 0, 0, 3, 4]
        self.assert_code('DuplicateTraceKey', lambda: load_geometry_csv(self.csv([row, row]), self.frame))
        typed = GeometryRow('event-a', 0, 1, 1, 'S1', 'R1', 0, 0, 3, 4)
        self.assert_code('DuplicateTraceKey', lambda: GeometryTable((typed, typed), self.frame, '', '', ''))

    def test_empty_fields_nonfinite_coordinates_integer_bounds_and_wrong_width(self):
        good = ['event-a', 0, 1, 1, 'S1', 'R1', 0, 0, 3, 4]
        for index, value, code in ((0, '', 'InvalidField'), (4, 'unknown\x00', 'InvalidField'),
                                   (4, ' S1 ', 'InvalidIdentity'), (6, 'nan', 'InvalidCoordinate'),
                                   (7, '-inf', 'InvalidCoordinate'), (8, '1e999', 'InvalidCoordinate'),
                                   (1, '-1', 'InvalidInteger'), (1, 100000, 'InvalidInteger'),
                                   (2, 2**31, 'InvalidInteger'), (3, '1.0', 'InvalidInteger')):
            with self.subTest(index=index, value=value):
                row = list(good)
                row[index] = value
                self.assert_code(code, lambda: load_geometry_csv(self.csv([row]), self.frame))
        self.assert_code('InvalidRow', lambda: load_geometry_csv(self.csv([good[:-1]]), self.frame))

    def test_bounded_file_field_rows_and_join_diagnostics(self):
        self.csv()
        with patch('segd_imager.geometry.csv_geometry.MAX_FILE_BYTES', 8):
            self.assert_code('FileBudget', lambda: load_geometry_csv(self.path, self.frame))
        with patch('segd_imager.geometry.csv_geometry.MAX_FIELD_CHARS', 4):
            self.assert_code('InvalidField', lambda: load_geometry_csv(self.path, self.frame))
        with patch('segd_imager.geometry.csv_geometry.MAX_ROWS', 1):
            self.assert_code('RowBudget', lambda: load_geometry_csv(self.path, self.frame))
        table = load_geometry_csv(self.csv([]), self.frame)
        result = join_geometry([metadata(count=30)], table)
        self.assertEqual(result['missing_trace_count'], 30)
        self.assertEqual(len(result['missing']), 20)
        with patch('segd_imager.geometry.csv_geometry.MAX_ROWS', 2):
            self.assert_code('TraceBudget', lambda: join_geometry([metadata(count=3)], table))

    def test_frame_requires_explicit_metric_declaration(self):
        for value in ('', 'unknown', 'UNKNOWN', 'bilinmiyor', 'None'):
            with self.subTest(value=value), self.assertRaises(GeometryError):
                GeometryFrame(value, 'local_metric')
        for kind in ('geographic', 'feet', '', 'unknown'):
            self.assert_code('InvalidFrame', lambda: GeometryFrame('survey', kind))
        self.assert_code('InvalidFrame', lambda: load_geometry_csv(self.csv(), None))
        projected = GeometryFrame('EPSG:32636', 'projected_metric')
        self.assertEqual(projected.report()['frame_id'], 'EPSG:32636')

    def test_source_hash_and_geometry_version_track_bytes_and_frame(self):
        table = load_geometry_csv(self.csv(), self.frame)
        self.assertEqual(table.source_sha256, hashlib.sha256(self.path.read_bytes()).hexdigest())
        self.assertEqual(table.source_path, str(self.path.resolve()))
        join = join_geometry([metadata()], table)
        self.assertEqual(join['algorithm_version'], 'geometry-csv-1')
        self.assertEqual(join['source_path'], str(self.path.resolve()))
        self.assertEqual(join['source_sha256'], hashlib.sha256(self.path.read_bytes()).hexdigest())
        self.assertEqual(table.geometry_version, load_geometry_csv(self.path, self.frame).geometry_version)
        other_frame = load_geometry_csv(self.path, GeometryFrame('other-frame', 'local_metric'))
        self.assertNotEqual(table.geometry_version, other_frame.geometry_version)
        self.path.write_bytes(self.path.read_bytes().replace(b'-3', b'-2'))
        # Export describes the imported immutable snapshot, not a later disk edit.
        self.assertEqual(join_geometry([metadata()], table)['source_sha256'], join['source_sha256'])
        self.assertNotEqual(join_geometry([metadata()], table)['source_sha256'],
                            hashlib.sha256(self.path.read_bytes()).hexdigest())
        self.assertNotEqual(table.geometry_version, load_geometry_csv(self.path, self.frame).geometry_version)

    def test_utf8_without_bom_and_controlled_encoding_csv_path_and_io_failures(self):
        self.assertEqual(len(load_geometry_csv(self.csv(encoding='utf-8'), self.frame).rows), 2)
        self.path.write_bytes(b'\xffbad')
        self.assert_code('InvalidEncoding', lambda: load_geometry_csv(self.path, self.frame))
        self.assert_code('InvalidPath', lambda: load_geometry_csv(self.path.with_suffix('.segd'), self.frame))
        self.assert_code('GeometryIO', lambda: load_geometry_csv(self.path.with_name('missing.csv'), self.frame))
        self.path.write_text(','.join(CSV_COLUMNS) + '\n"unterminated', encoding='utf-8')
        self.assert_code('InvalidCSV', lambda: load_geometry_csv(self.path, self.frame))

    def test_template_has_full_metadata_blank_geometry_without_reading_samples_or_changing_raw(self):
        raw_path = Path(self.temp.name) / 'raw.segd'
        raw = record(channels=3)
        raw_path.write_bytes(raw)
        indexed = inspect_file(raw_path)
        self.assertEqual(indexed.errors, [])
        with patch('segd_imager.io.segd.reader.read_preview', side_effect=AssertionError('no samples')):
            write_geometry_template(self.path, indexed.records)
        with self.path.open(encoding='utf-8-sig', newline='') as handle:
            rows = list(csv.reader(handle))
        self.assertEqual(rows[0], list(CSV_COLUMNS))
        self.assertEqual(len(rows), 4)
        for index, cells in enumerate(rows[1:]):
            self.assertEqual(cells[:4], [indexed.records[0].uid, str(index), str(index + 1), '1'])
            self.assertEqual(cells[4:], [''] * 6)
        self.assertEqual(raw_path.read_bytes(), raw)
        self.assert_code('InvalidField', lambda: load_geometry_csv(self.path, self.frame))

    def test_template_refuses_source_existing_path_and_non_csv(self):
        source = Path(self.temp.name) / 'raw.csv'
        source.write_bytes(b'raw SEG-D stand-in')
        self.assert_code('SourceOverwrite', lambda: write_geometry_template(source, [metadata(path=str(source))]))
        self.assertEqual(source.read_bytes(), b'raw SEG-D stand-in')
        self.csv()
        prior = self.path.read_bytes()
        self.assert_code('DestinationExists', lambda: write_geometry_template(self.path, [metadata()]))
        self.assertEqual(self.path.read_bytes(), prior)
        self.assert_code('InvalidPath', lambda: write_geometry_template(self.path.with_suffix('.segd'), [metadata()]))

    def test_template_budget_failure_removes_only_new_partial_file(self):
        with patch('segd_imager.geometry.csv_geometry.MAX_FILE_BYTES', 8):
            self.assert_code('FileBudget', lambda: write_geometry_template(self.path, [metadata()]))
        self.assertFalse(self.path.exists())

    def test_derived_overflow_is_controlled_conflict_and_large_midpoint_stays_finite(self):
        self.csv([['event-a', 0, 1, 1, 'S1', 'R1', -1.7e308, 0, 1.7e308, 0]])
        result = join_geometry([metadata(count=1)], load_geometry_csv(self.path, self.frame))
        self.assertEqual(result['conflict_count'], 1)
        self.assertIn('derived_geometry_overflow', result['conflicts'][0]['reasons'])
        json.dumps(result, allow_nan=False)
        self.csv([['event-a', 0, 1, 1, 'S1', 'R1', 1.7e308, 0, 1.7e308, 0]])
        result = join_geometry([metadata(count=1)], load_geometry_csv(self.path, self.frame))
        self.assertTrue(result['complete'])
        self.assertEqual(result['traces'][0]['midpoint_x_m'], 1.7e308)

    def test_duplicate_record_uid_and_frozen_objects(self):
        table = load_geometry_csv(self.csv(), self.frame)
        self.assert_code('DuplicateRecordUID', lambda: join_geometry([metadata(), metadata()], table))
        with self.assertRaises(AttributeError):
            table.frame.frame_id = 'changed'
        with self.assertRaises(AttributeError):
            table.rows[0].sx_m = 9
        with self.assertRaises(AttributeError):
            table.rows = ()

    def test_source_changes_during_read_are_rejected(self):
        self.csv()
        stat = self.path.stat()
        changed = SimpleNamespace(st_size=stat.st_size, st_mtime_ns=stat.st_mtime_ns + 1,
                                  st_ino=stat.st_ino)
        with patch.object(Path, 'stat', side_effect=[stat, changed]):
            self.assert_code('SourceChanged', lambda: load_geometry_csv(self.path, self.frame))

    def test_conflict_examples_are_bounded_but_counts_cover_all_traces(self):
        rows = [['event-a', i, i + 2, 1, 'S1', f'R{i}', 0, 0, i, 0] for i in range(30)]
        result = join_geometry([metadata(count=30)], load_geometry_csv(self.csv(rows), self.frame))
        self.assertEqual(result['conflict_count'], 30)
        self.assertEqual(len(result['conflicts']), 20)
        self.assertEqual(result['matched_trace_count'], 0)


if __name__ == '__main__':
    unittest.main()
