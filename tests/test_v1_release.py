"""User-visible v1 scope and bounded diagnostic gain regression."""
import json
from pathlib import Path
import tomllib

from segd_imager import __version__
from segd_imager.render.gain import FIXED_MIN, FIXED_MAX
from tests.test_comparison_ui import MainViewFixtureCase


class V1ReleaseTests(MainViewFixtureCase):
    def test_stack_absent_from_fresh_window_and_report(self):
        window = self.window
        self.assertNotIn('stack', window.context_pages)
        self.assertNotIn('stack', window.context_pages)
        self.assertFalse(hasattr(window, 'stack_preparation'))
        self.assertFalse(hasattr(window, 'stack_apply'))
        self.assertNotIn('stack', window.application_menus)
        self.add_records(channels=12)
        path = self.root/'report.json'
        window.write_report(path)
        report = json.loads(path.read_text(encoding='utf-8'))
        self.assertNotIn('stack_preparation', report)
        self.assertFalse(report['available_features']['stack'])
        self.assertEqual(report['release_scope'], 'v1_readonly_qc_viewer')

    def test_diagnostic_gain_bounds_are_accepted_by_renderer(self):
        self.add_records(channels=12)
        controls = self.window.linear_noise_controls
        controls.analyze()
        self.wait_idle()
        self.assertIsNotNone(controls.result)
        self.assertEqual(controls.gain.minimum(), FIXED_MIN)
        self.assertEqual(controls.gain.maximum(), FIXED_MAX)
        for factor in (FIXED_MIN, FIXED_MAX, 1.):
            controls.gain.setValue(factor)
            self.app.processEvents()
            self.assertEqual(controls.wave.gain, factor)
        self.assertFalse(self.qt_errors)

    def test_runtime_metadata_and_title_match_project_version(self):
        project = Path(__file__).resolve().parents[1]/'pyproject.toml'
        self.assertEqual(tomllib.loads(project.read_text(encoding='utf-8'))['project']['version'], __version__)
        self.assertIn(f'v{__version__}', self.window.windowTitle())
        self.assertEqual(self.app.applicationVersion(), __version__)
