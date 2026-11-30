"""QC maps use a stable color per failed sensor measurement."""
from types import SimpleNamespace
import unittest

import numpy as np
from PySide6.QtCore import QUrl
from PySide6.QtGui import QColor, QImage, QTextDocument
from PySide6.QtWidgets import QApplication

from segd_imager.io.segd.position import ReceiverPosition
from segd_imager.qc.receiver_map import ReceiverMapBuilder
from segd_imager.ui.receiver_map import receiver_map_section


_PALETTE = {
    'Tilt': '#c12e3c',
    'Leakage': '#753da6',
    'Resistance': '#226ab7',
    'Noise': '#0e7577',
}
_RULES = {
    'tilt_pct': (-10, 10),
    'leakage_mohm': (1, None),
    'resistance_ohm': (900, 1250),
    'noise_rms': (None, 10),
}
_PASS = dict(tilt_pct=0, leakage_mohm=2, resistance_ohm=1000, noise_rms=3)
_FAIL = dict(tilt_pct=12, leakage_mohm=.5, resistance_ohm=850, noise_rms=20)


def _map_data(rows, *, rules=_RULES):
    builder = ReceiverMapBuilder(rules, metrics=tuple(_RULES))
    for index, ((x, y), values) in enumerate(rows):
        record = SimpleNamespace(uid=str(index))
        position = ReceiverPosition(x, y, 1, 'test-frame', 0, 1)
        trace = SimpleNamespace(receiver_position=position, receiver_line=317)
        builder.add(record, trace, values)
    return builder.finish()


def _render(data, criterion, *, daily=False, **map_options):
    document = QTextDocument()
    document.setHtml(receiver_map_section(document, data, criterion=criterion, daily=daily, **map_options))
    resource = document.resource(QTextDocument.ResourceType.ImageResource, QUrl('qc:/receiver-map/0'))
    rgb = resource.convertToFormat(QImage.Format.Format_RGB888)
    lines = np.frombuffer(rgb.constBits(), dtype=np.uint8).reshape(rgb.height(), rgb.bytesPerLine())
    pixels = lines[:, :rgb.width() * 3].reshape(rgb.height(), rgb.width(), 3)
    return ' '.join(document.toPlainText().split()), pixels.copy()


def _colored_pixels(pixels, color):
    shade = QColor(color)
    return np.argwhere((pixels == (shade.red(), shade.green(), shade.blue())).all(axis=2))


class ReceiverFaultMapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_all_fault_types_share_one_marker_without_losing_a_color(self):
        location = (10., 10.)
        data = _map_data([(location, _FAIL)])
        _, pixels = _render(data, 'all_sensor_faults')
        centers = []
        for label, color in _PALETTE.items():
            with self.subTest(label=label):
                locations = _colored_pixels(pixels, color)
                self.assertGreater(locations.size, 0)
                centers.append(locations.mean(axis=0))
        self.assertEqual(data['layers'][0]['positions'], [location])
        # Every color is in the same local marker, not offset to a separate receiver.
        self.assertLess(float(np.ptp(np.asarray(centers), axis=0).max()), 16)

    def test_selected_combination_shows_only_confirmed_fault_locations(self):
        data = _map_data([
            ((10., 10.), _FAIL),
            ((80., 10.), _PASS),
            ((10., 80.), dict(_PASS, tilt_pct=20)),
            ((80., 80.), dict(_FAIL, resistance_ohm=None)),
        ])
        legend, pixels = _render(data, 'tilt_resistance')
        self.assertIn('Tilt & Resistance 1', legend)
        self.assertNotIn('K\u0131smi ihlal', legend)
        self.assertNotIn('Ge\u00e7ti', legend)
        self.assertNotIn('Eksik \u00f6l\u00e7\u00fcm', legend)
        self.assertGreater(_colored_pixels(pixels, '#c24083').size, 0)
        for color in (*_PALETTE.values(), '#187251', '#a7afb9', '#596779'):
            with self.subTest(color=color):
                self.assertEqual(_colored_pixels(pixels, color).size, 0)

    def test_daily_map_does_not_combine_failures_from_different_shots(self):
        location = (10., 10.)
        data = _map_data([
            (location, dict(_PASS, tilt_pct=20)),
            (location, dict(_PASS, resistance_ohm=850)),
        ])
        layer = data['layers'][0]
        self.assertEqual(layer['outcomes']['tilt_resistance'], ['fail'])
        self.assertEqual(layer['common_outcomes']['tilt_resistance'], ['partial'])
        legend, pixels = _render(data, 'tilt_resistance', daily=True)
        self.assertIn('Tilt & Resistance 0', legend)
        self.assertNotIn('K\u0131smi ihlal', legend)
        self.assertEqual(_colored_pixels(pixels, '#c24083').size, 0)

    def test_simultaneous_triple_failure_counts_in_each_pair(self):
        data = _map_data([((10., 10.), _FAIL)])
        outcomes = data['layers'][0]['common_outcomes']
        for criterion, label, color in (
            ('tilt_resistance', 'Tilt & Resistance', '#c24083'),
            ('tilt_leakage', 'Tilt & Leakage', '#c66b14'),
            ('leakage_resistance', 'Leakage & Resistance', '#8a6608'),
            ('tilt_leakage_resistance', 'Tilt & Leakage & Resistance', '#87503a'),
        ):
            with self.subTest(criterion=criterion):
                self.assertEqual(outcomes[criterion], ['fail'])
                legend, pixels = _render(data, criterion)
                self.assertIn(f'{label} 1', legend)
                self.assertGreater(_colored_pixels(pixels, color).size, 0)

    def test_missing_combination_measurement_cannot_confirm_a_failure(self):
        data = _map_data([((10., 10.), dict(_FAIL, resistance_ohm=None))])
        outcomes = data['layers'][0]['common_outcomes']
        self.assertEqual(outcomes['tilt_leakage'], ['fail'])
        self.assertEqual(outcomes['tilt_resistance'], ['unknown'])
        self.assertEqual(outcomes['tilt_leakage_resistance'], ['unknown'])
        legend, pixels = _render(data, 'tilt_resistance')
        self.assertIn('Tilt & Resistance 0', legend)
        self.assertNotIn('Eksik \u00f6l\u00e7\u00fcm', legend)
        self.assertEqual(_colored_pixels(pixels, '#c24083').size, 0)

    def test_map_resolution_tracks_the_requested_width_with_safe_limits(self):
        data = _map_data([((10., 10.), _FAIL)])
        for supplied, expected in ((None, 656), (100, 280), (1020, 1020), (2000, 1440)):
            with self.subTest(map_width=supplied):
                options = {} if supplied is None else {'map_width': supplied}
                _, pixels = _render(data, 'tilt_resistance', **options)
                self.assertEqual(pixels.shape[1], expected * 2)

    def test_selected_measurement_shows_only_its_confirmed_fault_locations(self):
        criteria = (
            ('Tilt', 'tilt_pct', 'Tilt analog'),
            ('Leakage', 'leakage_mohm', 'Leakage (izolasyon direnci)'),
            ('Resistance', 'resistance_ohm', 'Resistance'),
            ('Noise', 'noise_rms', 'Noise RMS'),
        )
        data = _map_data([
            ((10., 10.), dict(_PASS, tilt_pct=_FAIL['tilt_pct'])),
            ((30., 10.), dict(_PASS, leakage_mohm=_FAIL['leakage_mohm'])),
            ((50., 10.), dict(_PASS, resistance_ohm=_FAIL['resistance_ohm'])),
            ((70., 10.), dict(_PASS, noise_rms=_FAIL['noise_rms'])),
            ((20., 80.), _PASS),
            ((60., 80.), {}),
        ])
        for family, criterion, label in criteria:
            with self.subTest(criterion=criterion):
                legend, pixels = _render(data, criterion)
                self.assertIn(f'{label} 1', legend)
                self.assertEqual(legend.count('\u25cf'), 1)
                self.assertGreater(_colored_pixels(pixels, _PALETTE[family]).size, 0)
                hidden_colors = [color for other, color in _PALETTE.items() if other != family]
                for color in (*hidden_colors, '#187251', '#596779'):
                    self.assertEqual(_colored_pixels(pixels, color).size, 0, color)

    def test_daily_selected_measurement_counts_distinct_confirmed_fault_locations(self):
        tilt_fault = dict(_PASS, tilt_pct=20)
        data = _map_data([
            ((10., 10.), tilt_fault),
            ((10., 10.), _PASS),
            ((10., 10.), tilt_fault),
            ((50., 60.), tilt_fault),
            ((100., 100.), dict(_PASS, resistance_ohm=800)),
            ((90., 10.), dict(_PASS, tilt_pct=None)),
        ])
        legend, pixels = _render(data, 'tilt_pct', daily=True)
        self.assertIn('Tilt analog 2', legend)
        self.assertEqual(legend.count('\u25cf'), 1)
        self.assertGreater(_colored_pixels(pixels, _PALETTE['Tilt']).size, 0)
        self.assertEqual(_colored_pixels(pixels, _PALETTE['Resistance']).size, 0)

    def test_selected_measurement_without_faults_or_limit_has_no_markers(self):
        rows = [((10., 10.), _PASS), ((50., 60.), dict(_PASS, noise_rms=None))]
        for limits, count in ((_RULES, '0'), ({}, '\u2014')):
            with self.subTest(limits=bool(limits)):
                legend, pixels = _render(_map_data(rows, rules=limits), 'noise_rms')
                self.assertIn(f'Noise RMS {count}', legend)
                self.assertEqual(legend.count('\u25cf'), 1)
                for color in (_PALETTE['Noise'], '#187251', '#596779', '#8492a6'):
                    self.assertEqual(_colored_pixels(pixels, color).size, 0, color)

    def test_daily_overlay_counts_distinct_confirmed_fault_locations_only(self):
        data = _map_data([
            ((10., 10.), _FAIL),
            ((10., 10.), _FAIL),
            ((55., 60.), dict(_PASS, tilt_pct=20)),
            ((100., 100.), _PASS),
            ((90., 10.), dict(_PASS, leakage_mohm=None)),
        ])
        legend, pixels = _render(data, 'all_sensor_faults', daily=True)
        self.assertEqual(legend.count('\u25cf'), len(_PALETTE))
        for label, count in (('Tilt', 2), ('Leakage', 1), ('Resistance', 1), ('Noise', 1)):
            with self.subTest(label=label):
                self.assertIn(f'{label} {count}', legend)
                self.assertGreater(_colored_pixels(pixels, _PALETTE[label]).size, 0)
        for color in ('#187251', '#596779', '#8492a6'):
            self.assertEqual(_colored_pixels(pixels, color).size, 0, color)

    def test_overlay_counts_zero_violations_only_for_configured_families(self):
        rows = [((10., 10.), dict(_PASS, tilt_pct=20)), ((55., 60.), _PASS)]
        rules = {key: _RULES[key] for key in ('tilt_pct', 'leakage_mohm')}
        legend, pixels = _render(_map_data(rows, rules=rules), 'all_sensor_faults')
        self.assertEqual(legend.count('\u25cf'), len(_PALETTE))
        for label, count in (('Tilt', 1), ('Leakage', 0), ('Resistance', '\u2014'), ('Noise', '\u2014')):
            self.assertIn(f'{label} {count}', legend)
        self.assertGreater(_colored_pixels(pixels, _PALETTE['Tilt']).size, 0)
        for label in ('Leakage', 'Resistance', 'Noise'):
            self.assertEqual(_colored_pixels(pixels, _PALETTE[label]).size, 0, label)

    def test_overlay_without_limits_retains_family_legend_and_omits_markers(self):
        rows = [((10., 10.), _FAIL), ((55., 60.), {})]
        legend, pixels = _render(_map_data(rows, rules={}), 'all_sensor_faults')
        self.assertEqual(legend.count('\u25cf'), len(_PALETTE))
        self.assertIn('\u00f6l\u00e7\u00fcm s\u0131n\u0131r\u0131 girilmedi\u011fini', legend.casefold())
        for label, color in _PALETTE.items():
            with self.subTest(label=label):
                self.assertIn(f'{label} \u2014', legend)
                self.assertEqual(_colored_pixels(pixels, color).size, 0)
        for color in ('#226bb7', '#187251', '#596779', '#8492a6'):
            self.assertEqual(_colored_pixels(pixels, color).size, 0, color)
