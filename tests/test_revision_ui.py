"""Desktop acceptance for the bounded revision registry, not field validation."""
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
import unittest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import numpy as np
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from segd_imager.io.segd.reader import Record
from segd_imager.io.segd.registry import READER_ALGORITHM_VERSION, capabilities, profile_selections
from segd_imager.ui.app import MainWindow, configure_app
from segd_imager.render.gain import GainParameters
from segd_imager.render.field_filter import FilterRecipe
from tests.fixture_factory import record
from tests.test_sercel_land import VALUES, legacy_shot, modern_shot


class RevisionUITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        configure_app(cls.app)

    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.callback_errors = []
        self.original_hook = sys.excepthook
        sys.excepthook = lambda kind, value, traceback: self.callback_errors.append(value)
        self.window = MainWindow(fullscreen_on_load=False)
        self.window.show()
        self.app.processEvents()

    def tearDown(self):
        self.window.close()
        self.app.processEvents()
        sys.excepthook = self.original_hook
        self.tmp.cleanup()
        self.assertEqual(self.callback_errors, [], 'Unhandled Qt callback error')

    def wait_idle(self):
        deadline = time.monotonic()+15
        while self.window._workers or self.window._pending_paths:
            self.app.processEvents()
            QTest.qWait(5)
            self.assertLess(time.monotonic(), deadline, 'UI worker timeout')
        self.app.processEvents()

    def write_fixture(self, name, revision, code='8058'):
        path = self.root/name
        path.write_bytes(record(revision=revision, code=code, values=(0., 1., -2., 3.5, -1., 0.)))
        return path

    def test_mixed_revisions_and_endianness_are_selectable_without_mutation(self):
        specifications = [('2.0', '8058'), ('2.1', '8058'), ('3.0', '8058'),
                          ('3.1', '8058'), ('3.1', '9058')]
        paths = [self.write_fixture(f'shot{i}.segd', revision, code)
                 for i, (revision, code) in enumerate(specifications, 1)]
        hashes = [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths]
        self.window.add_paths(paths)
        self.wait_idle()
        self.assertEqual(len(self.window.entries), 5)
        for row, (revision, code) in enumerate(specifications):
            with self.subTest(revision=revision, code=code):
                self.window.table.setCurrentCell(row, 0)
                self.wait_idle()
                entry = self.window.selected
                self.assertIsInstance(entry, Record)
                self.assertEqual((entry.revision, entry.format_code), (revision, code))
                preview = self.window.waveform.preview
                self.assertEqual(preview.record_uid, entry.uid)
                np.testing.assert_array_equal(preview.samples[0], (0., 1., -2., 3.5, -1., 0.))
                self.assertFalse(preview.samples[0].flags.writeable)
                self.assertIn(f'Rev {revision}', self.window.notice.text())
                self.assertIn(f'Format {code}', self.window.notice.text())
                self.assertIn('Deneysel', self.window.notice.text())
                self.assertIn('Kalibrasyon', self.window.notice.text())
        self.assertTrue(self.window.apply_gain_settings(GainParameters(),fixed_factor=2.5,method='fixed'))
        self.assertTrue(self.window.apply_filter_recipe(FilterRecipe(None, None)))
        self.app.processEvents()
        np.testing.assert_array_equal(self.window.waveform.preview.samples[0], (0., 1., -2., 3.5, -1., 0.))
        self.assertEqual(hashes, [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths])

    def test_invalid_selection_clears_preview_and_report_separates_capabilities(self):
        good = self.write_fixture('shot1.segd', '2.0')
        invalid = self.root/'shot2.segd'
        invalid.write_bytes(b'not a SEG-D record')
        self.window.add_paths([invalid, good])
        self.wait_idle()
        self.assertEqual(self.window.selected.revision, '2.0')
        self.assertIsNotNone(self.window.waveform.preview)
        self.window.table.setCurrentCell(1, 0)
        self.wait_idle()
        self.assertIsNone(self.window.selected)
        self.assertIsNone(self.window.waveform.preview)
        self.assertIn('TruncatedRecord', self.window.diagnostics.toPlainText())
        output = self.root/'report.json'
        self.window.write_report(output)
        report = json.loads(output.read_text(encoding='utf-8'))
        self.assertEqual(report['algorithm_version'], READER_ALGORITHM_VERSION)
        self.assertEqual(report['format_capabilities'], capabilities())
        self.assertTrue(all(not item['vendor_verified'] for item in report['format_capabilities']))
        self.assertEqual(sum(len(item['records']) for item in report['inspections']), 1)
        self.assertEqual(sum(len(item['errors']) for item in report['inspections']), 1)
        self.assertEqual(sum(item['summary']['safe_records'] for item in report['inspections']), 1)
        self.assertEqual(sum(item['summary']['quarantined_regions'] for item in report['inspections']), 1)
        quarantined = next(item['quarantine'] for item in report['inspections'] if item['errors'])
        self.assertEqual(len(quarantined), 1)
        self.assertFalse(report['samples_included'])
        self.assertFalse(report['display']['processing_applied'])
        self.assertEqual(invalid.read_bytes(), b'not a SEG-D record')

    def test_registry_profiles_pin_revision_and_reload_without_stale_preview(self):
        profiles = [(self.window.reader_profile.itemText(i), self.window.reader_profile.itemData(i))
                    for i in range(self.window.reader_profile.count())]
        self.assertEqual([key for _, key in profiles], ['auto', 'aa-rev1-8058'])
        paths = [self.write_fixture(f'shot{i}.segd', revision)
                 for i, revision in enumerate(('2.0', '2.1', '3.0', '3.1'), 1)]
        self.window.add_paths(paths)
        self.wait_idle()
        self.window.set_reader_profile('aa-rev1-8058')
        self.wait_idle()
        self.assertEqual([entry.revision for entry in self.window.entries], ['2.0', '2.1', '3.0', '3.1'])
        pinned = next(item['profile_id'] for item in capabilities() if item['revision'] == '2.1')
        self.window.set_reader_profile(pinned)
        self.wait_idle()
        records = [entry for entry in self.window.entries if isinstance(entry, Record)]
        errors = [entry for entry in self.window.entries if not isinstance(entry, Record)]
        self.assertEqual([entry.revision for entry in records], ['2.1'])
        self.assertEqual([entry['code'] for entry in errors], ['ProfileMismatch']*3)
        self.window.table.setCurrentCell(self.window.entries.index(records[0]), 0)
        self.wait_idle()
        self.assertEqual(self.window.waveform.preview.record_uid, records[0].uid)
        self.window.set_reader_profile('auto')
        self.wait_idle()
        self.assertEqual([entry.revision for entry in self.window.entries], ['2.0', '2.1', '3.0', '3.1'])
        self.assertEqual(self.window.waveform.preview.record_uid, self.window.selected.uid)

    def test_synthetic_notice_keeps_its_priority_over_revision_label(self):
        source = self.write_fixture('synthetic.segd', '3.1')
        self.window._synthetic_paths.add(str(source.resolve()))
        self.window.add_paths([source])
        self.wait_idle()
        self.assertIn('SENTETİK ÖRNEK', self.window.notice.text())
        self.assertIn('Gerçek saha verisi değildir', self.window.notice.text())

    def test_sercel_auto_loads_two_projects_per_system(self):
        profile_b = (3., 0., -2., 6., 4.)
        expected = {}
        for project, values, dt_us, project_header in (
                ('Proje-A', VALUES, 2000, b'Project A'),
                ('Proje-B', profile_b, 1000, b'Project B, different export metadata'.ljust(80))):
            folder = self.root / project
            folder.mkdir()
            files = (
                ('428', legacy_shot(values=values, base_interval=dt_us * 16 // 1000, project_header=project_header),
                 '1.0', 2, '428XL legacy'),
                ('508', modern_shot('3.0', (1, 1, 0), 10, values=values,
                                    channels=len(values), dt_us=dt_us, project_header=project_header),
                 '3.0', len(values), '508XT'),
                ('528', modern_shot('3.1', (2, 1, 0), 13, values=values,
                                    channels=len(values) + 1, dt_us=dt_us, project_header=project_header),
                 '3.1', len(values) + 1, '528'),
            )
            for system, raw, revision, trace_count, display in files:
                path = folder / f'{system}.segd'
                path.write_bytes(raw)
                expected[str(path.resolve())] = revision, values, dt_us, trace_count, display
        self.window.add_paths(expected)
        self.wait_idle()
        self.assertEqual(self.window.reader_profile.currentData(), 'auto')
        self.assertEqual(len(self.window.entries), len(expected))
        for index, shot in enumerate(self.window.entries):
            self.assertIsInstance(shot, Record)
            revision, values, dt_us, trace_count, display = expected[shot.path]
            self.window.table.setCurrentCell(index, 0)
            self.wait_idle()
            self.assertEqual(self.window.selected.revision, revision)
            self.assertIn(display, self.window.info.toPlainText())
            wave = self.window.waveform
            self.assertEqual(len(wave.preview.samples), trace_count)
            self.assertAlmostEqual(wave.preview.traces[0].dt, dt_us / 1e6)
            np.testing.assert_array_equal(wave.preview.samples[0], values)


if __name__ == '__main__':
    unittest.main()
