"""Active receiver maps keep coordinate identity and a true X–Y scale."""
from types import SimpleNamespace
import unittest

import numpy as np
from PySide6.QtWidgets import QApplication

from segd_imager.io.segd.position import ReceiverPosition
from segd_imager.qc.receiver_map import ReceiverMapBuilder
from segd_imager.ui.receiver_map import draw_receiver_map


def observation(uid, frame='grid-a', kind=1, xy=(10., 10.), line=317.):
    position = None if xy is None else ReceiverPosition(*xy, 1, frame, 100, kind)
    return SimpleNamespace(uid=uid), SimpleNamespace(receiver_position=position, receiver_line=line)


class ReceiverMapDataTests(unittest.TestCase):
    def test_unique_positions_are_deduplicated_only_within_the_same_frame_and_type(self):
        builder = ReceiverMapBuilder()
        for row in (observation('first'), observation('second'),
                    observation('second', kind=2), observation('third', frame='grid-b'),
                    observation('third', xy=None), observation('third', xy=(float('nan'), 4.))):
            builder.add(*row)
        data = builder.finish(complete=False)
        self.assertEqual((data['active_observations'], data['located_observations'],
                          data['missing_observations'], data['complete']), (6, 4, 2, False))
        self.assertEqual(len(data['layers']), 3)
        first = data['layers'][0]
        self.assertEqual(first['positions'], [(10., 10.)])
        self.assertEqual(first['observations'], 2)
        self.assertEqual(first['record_count'], 2)
        self.assertEqual(first['receiver_lines'], [317.])


    def test_statuses_cover_single_and_joint_limits_with_daily_precedence(self):
        bounds = {'tilt_pct': (-10, 10), 'leakage_mohm': (1, None), 'resistance_ohm': (900, 1250)}
        builder = ReceiverMapBuilder(bounds, metrics=('tilt_pct', 'leakage_mohm', 'noise_rms'))
        passed = {'tilt_pct': -10., 'leakage_mohm': 1., 'resistance_ohm': 900.}
        rows = (
            ((10., 10.), passed),
            ((10., 10.), dict(passed, tilt_pct=float('nan'))),
            ((10., 10.), dict(passed, leakage_mohm=.5, tilt_pct=None)),
            ((20., 10.), passed),
            ((20., 10.), dict(passed, resistance_ohm=None)),
            ((30., 10.), passed),
        )
        for index, (position, values) in enumerate(rows):
            builder.add(*observation(str(index), xy=position), values)
        data = builder.finish()
        self.assertFalse(data['criteria']['noise_rms']['configured'])
        layer, = data['layers']
        self.assertEqual(layer['outcomes']['tilt_pct'], ['unknown', 'pass', 'pass'])
        self.assertEqual(layer['outcomes']['leakage_mohm'], ['fail', 'pass', 'pass'])
        self.assertEqual(layer['outcomes']['tilt_leakage_resistance'], ['fail', 'unknown', 'pass'])
        self.assertNotIn('noise_rms', layer['outcomes'])


class ReceiverMapDrawingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_equal_metres_use_equal_pixel_distances_with_north_up(self):
        figure = draw_receiver_map([(0., 0.), (50., 0.), (0., 50.)])
        self.assertIsNotNone(figure)
        from PySide6.QtGui import QImage
        rgb = figure.convertToFormat(QImage.Format.Format_RGB888)
        lines = np.frombuffer(rgb.constBits(), dtype=np.uint8).reshape(rgb.height(), rgb.bytesPerLine())
        pixels = lines[:, :rgb.width() * 3].reshape(rgb.height(), rgb.width(), 3)
        marker = (pixels == (34, 107, 183)).all(axis=2)
        y, x = np.nonzero(marker)
        self.assertGreater(len(x), 30)
        self.assertLessEqual(abs(int(np.ptp(x)) - int(np.ptp(y))), 2)
        east = x > (int(x.max()) + int(x.min())) / 2
        self.assertGreater(y[east].mean(), (int(y.max()) + int(y.min())) / 2)

    def test_criterion_uses_distinct_marker_colors_in_the_same_geometry(self):
        from PySide6.QtGui import QImage
        locations = [(0., 0.), (50., 0.), (0., 50.)]
        figure = draw_receiver_map(locations, ['pass', 'fail', 'unknown'])
        rgb = figure.convertToFormat(QImage.Format.Format_RGB888)
        lines = np.frombuffer(rgb.constBits(), dtype=np.uint8).reshape(rgb.height(), rgb.bytesPerLine())
        pixels = lines[:, :rgb.width() * 3].reshape(rgb.height(), rgb.width(), 3)
        for color in ((24, 114, 81), (181, 43, 73), (89, 103, 121)):
            self.assertTrue((pixels == color).all(axis=2).any(), color)
