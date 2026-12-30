"""Daily QC delegates a Windows caption double-click to its fullscreen control."""

from ctypes import addressof
from ctypes.wintypes import MSG

from PySide6.QtCore import QByteArray, Qt
from PySide6.QtTest import QTest
from shiboken6 import VoidPtr

from tests.test_comparison_ui import MainViewFixtureCase


class DailySensorQCFullscreenTests(MainViewFixtureCase):
    def test_double_click_enters_fullscreen_and_escape_restores_geometry(self):
        self.window.open_context('dailyqc')
        daily = self.window.sensor_qc.daily_window
        self.app.processEvents()
        geometry = daily.geometry()
        event_type = QByteArray(b'windows_generic_MSG')
        message = MSG()
        pointer = VoidPtr(addressof(message))
        message.message = 0x00A3  # WM_NCLBUTTONDBLCLK

        message.wParam = 12  # HTTOP, the resize border
        handled, _ = daily.nativeEvent(event_type, pointer)
        self.app.processEvents()
        self.assertFalse(handled)
        self.assertFalse(daily.isFullScreen())

        message.wParam = 2  # HTCAPTION
        self.assertEqual(daily.nativeEvent(event_type, pointer), (True, 0))
        self.app.processEvents()
        self.assertTrue(daily.isFullScreen())
        self.assertEqual(daily.fullscreen_button.text(), 'Pencereye dön')

        QTest.keyClick(daily, Qt.Key.Key_Escape)
        self.app.processEvents()
        self.assertFalse(daily.isFullScreen())
        self.assertTrue(daily.isVisible())
        self.assertEqual(daily.geometry(), geometry)
        self.assertEqual(daily.fullscreen_button.text(), 'Tam ekran')
