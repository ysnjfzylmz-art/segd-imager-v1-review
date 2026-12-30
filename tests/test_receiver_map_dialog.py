"""Interactive daily receiver map behavior with synthetic projected coordinates."""

import unittest

from PySide6.QtCore import QCoreApplication, QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QMouseEvent, QWheelEvent
from PySide6.QtWidgets import QApplication

from segd_imager.ui.receiver_map_dialog import ReceiverMapDialog


class ReceiverMapDialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.dialog = ReceiverMapDialog()
        self.addCleanup(self.dispose_dialog)
        self.data = {
            'criteria': {'tilt_pct': {'label': 'Tilt', 'configured': True},
                         'resistance_ohm': {'label': 'Resistance', 'configured': True},
                         'tilt_resistance': {'label': 'Tilt & Resistance', 'configured': True}},
            'layers': [
                {'position_type': 2, 'crs_signature': 'test-a',
                 'positions': [(400_000., 4_500_000.), (400_050., 4_500_050.), (400_100., 4_500_100.)],
                 'outcomes': {'tilt_pct': ['pass', 'fail', 'pass'], 'resistance_ohm': ['fail', 'fail', 'pass']},
                 'common_outcomes': {'tilt_resistance': ['partial', 'fail', 'pass']}},
                {'position_type': 1, 'crs_signature': 'test-b',
                 'positions': [(525_000., 4_100_000.), (525_100., 4_100_050.)],
                 'outcomes': {'tilt_pct': ['fail', 'pass'], 'resistance_ohm': ['pass', 'fail']},
                 'common_outcomes': {'tilt_resistance': ['partial', 'partial']}},
            ],
        }
        self.dialog.set_map(self.data, None)
        self.dialog.show()
        self.app.processEvents()

    def dispose_dialog(self):
        self.dialog.close()
        self.dialog.deleteLater()
        QCoreApplication.sendPostedEvents(self.dialog, QEvent.Type.DeferredDelete)

    def coordinates_at(self, position):
        canvas = self.dialog.canvas
        frame, origin = canvas._layout()
        view = canvas._view
        east, north = canvas._bounded_center(frame, view.center, view.zoom)
        diff = position - origin - frame.rect.center()
        scale = frame.metres_per_pixel / view.zoom
        return east + diff.x() * scale, north - diff.y() * scale

    def wheel(self, position, delta):
        event = QWheelEvent(position, position, QPoint(), QPoint(0, delta),
                            Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
                            Qt.ScrollPhase.NoScrollPhase, False)
        self.app.sendEvent(self.dialog.canvas, event)

    def mouse(self, kind, position, button, buttons):
        event = QMouseEvent(kind, position, position, button, buttons, Qt.KeyboardModifier.NoModifier)
        self.app.sendEvent(self.dialog.canvas, event)

    def test_wheel_preserves_projected_point_under_cursor_and_drag_reprojects_with_same_scale(self):
        canvas = self.dialog.canvas
        frame, origin = canvas._layout()
        position = origin + frame.rect.center() + QPointF(35., -25.)
        before = self.coordinates_at(position)
        self.wheel(position, 120)
        self.assertAlmostEqual(canvas._view.zoom, 1.3)
        for initial, current in zip(before, self.coordinates_at(position), strict=True):
            self.assertAlmostEqual(initial, current, places=8)
        self.wheel(QPointF(0., 0.), 120)
        self.assertAlmostEqual(canvas._view.zoom, 1.3)

        left, no_button = Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton
        moved = position + QPointF(20., 15.)
        self.mouse(QEvent.Type.MouseButtonPress, position, left, left)
        self.mouse(QEvent.Type.MouseMove, moved, no_button, left)
        self.mouse(QEvent.Type.MouseButtonRelease, moved, left, no_button)
        for initial, current in zip(before, self.coordinates_at(moved), strict=True):
            self.assertAlmostEqual(initial, current, places=8)
        self.wheel(moved, -120)
        self.assertEqual(canvas._view.zoom, 1.)
        self.assertFalse(self.dialog.fit_button.isEnabled())

    def test_zoom_is_independent_for_each_group_and_reset_only_for_new_report(self):
        window = self.dialog
        self.assertTrue(window.layer_choice.isVisible())
        self.assertEqual(window.zoom_label.text(), '%100')
        self.assertFalse(window.zoom_out_button.isEnabled())
        window.zoom_in_button.click()
        original_view = window.canvas._view
        window.set_map(self.data, 'tilt_pct')
        self.assertEqual(window.canvas._view, original_view)
        self.assertIn('Tilt', window.legend.text())
        self.assertEqual(window.zoom_label.text(), '%130')

        window.layer_choice.setCurrentIndex(1)
        self.assertEqual(window.zoom_label.text(), '%100')
        window.zoom_in_button.click()
        window.zoom_in_button.click()
        self.assertEqual(window.zoom_label.text(), '%169')
        window.layer_choice.setCurrentIndex(0)
        self.assertEqual(window.canvas._view, original_view)
        window.fit_button.click()
        self.assertEqual(window.zoom_label.text(), '%100')

        window.layer_choice.setCurrentIndex(1)
        self.assertEqual(window.zoom_label.text(), '%169')
        window.set_map(dict(self.data), 'tilt_pct')
        self.assertEqual(window.layer_choice.currentIndex(), 0)
        self.assertEqual(window.zoom_label.text(), '%100')
        window.layer_choice.setCurrentIndex(1)
        self.assertEqual(window.zoom_label.text(), '%100')

    def test_filter_shows_only_matching_points_and_syncs_without_echo(self):
        window = self.dialog
        choice = window.criterion_choice
        received = []
        window.criterion_changed.connect(received.append)
        window.zoom_in_button.click()
        original_view = window.canvas._view
        self.assertEqual(choice.currentText(), 'Aktif alıcılar')
        self.assertIsNone(window.canvas._colors)

        choice.setCurrentIndex(choice.findData('tilt_pct'))
        self.assertEqual(received, ['tilt_pct'])
        self.assertEqual(tuple(map(bool, window.canvas._colors)), (False, True, False))
        self.assertIn('Tilt', window.legend.text())
        self.assertEqual(window.canvas._view, original_view)

        pair = 'tilt_resistance'
        window.set_map(self.data, pair)
        self.assertEqual(received, ['tilt_pct'])
        self.assertEqual(choice.currentData(), pair)
        self.assertEqual(tuple(map(bool, window.canvas._colors)), (False, True, False))
        self.assertIn('Tilt &amp; Resistance', window.legend.text())
        self.assertEqual(window.canvas._view, original_view)
        window.layer_choice.setCurrentIndex(1)
        self.assertEqual(tuple(map(bool, window.canvas._colors)), (False, False))

        choice.setCurrentIndex(0)
        self.assertEqual(received, ['tilt_pct', None])
        self.assertIsNone(window.canvas._colors)
        window.set_map(self.data, 'resistance_ohm')
        window.set_map(self.data, None)
        self.assertIsNone(choice.currentData())
        self.assertEqual(received, ['tilt_pct', None])
