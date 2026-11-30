"""Burgundy main-window caption with a Windows 10 fallback."""
from __future__ import annotations

import sys

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics
from PySide6.QtWidgets import QApplication, QFrame, QHBoxLayout, QLabel, QToolButton


BACKGROUND = '#6d213c'
FOREGROUND = '#fff5f8'
WINDOWS_CAPTION_COLOR = sys.platform == 'win32' and sys.getwindowsversion().build >= 22000


def color_native_caption(window_id):
    """Set the Windows 11 DWM caption and text colors for this HWND."""
    from ctypes import WinDLL, byref, sizeof
    from ctypes.wintypes import DWORD, HWND

    set_attribute = WinDLL('dwmapi').DwmSetWindowAttribute
    for attribute, hex_color in ((35, BACKGROUND), (36, FOREGROUND)):
        color = QColor(hex_color)
        colorref = DWORD(color.red() | (color.green() << 8) | (color.blue() << 16))
        set_attribute(HWND(window_id), DWORD(attribute), byref(colorref), DWORD(sizeof(colorref)))


class WindowCaption(QFrame):
    def __init__(self, window, parent):
        super().__init__(parent, objectName='shotWindowCaption')
        self._window = window
        self._press_position = None
        self.setStyleSheet(f'''
            QFrame#shotWindowCaption {{ background: {BACKGROUND}; }}
            QLabel, QToolButton {{ color: {FOREGROUND}; background: transparent; border: 0; }}
            QLabel {{ padding-left: 12px; font-weight: 600; }}
            QToolButton:hover, QToolButton:focus {{ background: #84344e; }}
            QToolButton#captionClose:hover, QToolButton#captionClose:focus {{ background: #a02647; }}
        ''')
        title = QLabel(window.windowTitle(), self)
        title.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        window.windowTitleChanged.connect(title.setText)

        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        row.addWidget(title, 1)

        button_font = QFont('Segoe MDL2 Assets')
        button_font.setPointSize(10)
        height = max(31, QFontMetrics(title.font()).height() + 10)
        for name, glyph, description, action in (
            ('captionMinimize', '\ue921', 'Simge durumuna küçült', window.showMinimized),
            ('captionMaximize', '\ue922', 'Ekranı kapla', self._toggle_maximized),
            ('captionClose', '\ue8bb', 'Kapat', window.close),
        ):
            button = QToolButton(self, objectName=name, text=glyph)
            button.setFont(button_font)
            button.setFixedSize(46, height)
            button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
            button.setToolTip(description)
            button.setAccessibleName(description)
            button.clicked.connect(action)
            row.addWidget(button)
            if name == 'captionMaximize':
                self._maximize_button = button

    def sync_window_state(self):
        self.setHidden(self._window.isFullScreen())
        maximized = self._window.isMaximized()
        description = 'Önceki boyuta dön' if maximized else 'Ekranı kapla'
        self._maximize_button.setText('\ue923' if maximized else '\ue922')
        self._maximize_button.setToolTip(description)
        self._maximize_button.setAccessibleName(description)

    def _toggle_maximized(self):
        if self._window.isMaximized():
            self._window.showNormal()
        else:
            self._window.showMaximized()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._press_position = event.globalPosition()
            event.accept()

    def mouseMoveEvent(self, event):
        if self._press_position is None or not event.buttons() & Qt.MouseButton.LeftButton:
            return
        distance = (event.globalPosition() - self._press_position).manhattanLength()
        if distance >= QApplication.startDragDistance():
            self._press_position = None
            handle = self._window.windowHandle()
            if handle is not None:
                handle.startSystemMove()
            event.accept()

    def mouseReleaseEvent(self, event):
        self._press_position = None

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._press_position = None
            self._toggle_maximized()
            event.accept()
