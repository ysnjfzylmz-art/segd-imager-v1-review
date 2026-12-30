"""Shared sizing and full-screen controls for the two Sensor QC reports."""

from ctypes.wintypes import MSG

from PySide6.QtCore import QEvent, QPoint, QTimer, Qt
from PySide6.QtWidgets import QPushButton, QTextBrowser

from segd_imager.ui.receiver_map import MAX_MAP_WIDTH
from segd_imager.ui.toolpanels import ToolWindow


_WM_NCLBUTTONDBLCLK = 0x00A3
_HTCAPTION = 2


class SensorReportWindow(ToolWindow):
    fullscreen_on_caption_double_click = False

    def __init__(self, owner, title):
        super().__init__(owner, title, align_right=True)
        self.report = None
        self._document_width = None
        self._windowed_geometry = None
        self.body = QTextBrowser()
        self.body.setOpenExternalLinks(False)
        self._resize_timer = QTimer(self, interval=80, singleShot=True)
        self._resize_timer.timeout.connect(self._fit_report_width)
        self.body.viewport().installEventFilter(self)

        self.fullscreen_button = QPushButton('Tam ekran')
        tooltip = 'Tam ekran görünümünden Esc ile çıkabilirsiniz.'
        if self.fullscreen_on_caption_double_click:
            tooltip = 'Başlık çubuğuna çift tıklayarak da tam ekrana geçebilirsiniz. ' + tooltip
        self.fullscreen_button.setToolTip(tooltip)
        self.fullscreen_button.clicked.connect(self._toggle_fullscreen)
        self.close_button = QPushButton('Kapat')
        self.close_button.clicked.connect(self.close)
        self.escape_handler = self._exit_fullscreen

    def nativeEvent(self, event_type, message):
        if self.fullscreen_on_caption_double_click and event_type == b'windows_generic_MSG':
            native_message = MSG.from_address(int(message))
            if native_message.message == _WM_NCLBUTTONDBLCLK and native_message.wParam == _HTCAPTION:
                # Enter fullscreen after the native message returns to avoid re-entrant window changes.
                QTimer.singleShot(0, self, self._toggle_fullscreen)
                return True, 0
        return super().nativeEvent(event_type, message)

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Type.Resize and watched is self.body.viewport():
            self._resize_timer.start()
        return super().eventFilter(watched, event)

    def _map_width(self):
        return min(MAX_MAP_WIDTH, max(280, self.body.viewport().width() - 36))

    def _fit_report_width(self):
        if self.isVisible() and self.report is not None and self._map_width() != self._document_width:
            self.render_report(preserve_scroll=True)

    def render_report(self, *, preserve_scroll=False):
        previous = self.body.document()
        owned = previous.parent() is self
        bar = self.body.verticalScrollBar()
        block_number = None
        if preserve_scroll and bar.value():
            block = self.body.cursorForPosition(QPoint(12, 1)).block()
            bounds = previous.documentLayout().blockBoundingRect(block)
            block_number = block.blockNumber()
            block_fraction = max(0., min(1., (bar.value() - bounds.top()) / max(1., bounds.height())))

        self._document_width = self._map_width()
        document = self._make_report_document(self._document_width)
        self.body.setDocument(document)
        if owned:
            previous.deleteLater()
        if block_number is not None:
            block = document.findBlockByNumber(block_number)
            if block.isValid():
                bounds = document.documentLayout().blockBoundingRect(block)
                bar.setValue(round(bounds.top() + block_fraction * bounds.height()))

    def _toggle_fullscreen(self):
        if self._exit_fullscreen():
            return
        self._windowed_geometry = self.geometry()
        self.showFullScreen()
        self.fullscreen_button.setText('Pencereye dön')

    def _exit_fullscreen(self):
        if not self.isFullScreen():
            return False
        self.setWindowState(self.windowState() & ~Qt.WindowState.WindowFullScreen)
        if self._windowed_geometry is not None:
            self.setGeometry(self._windowed_geometry)
            self._windowed_geometry = None
        self.fullscreen_button.setText('Tam ekran')
        return True

    def closeEvent(self, event):
        self._exit_fullscreen()
        super().closeEvent(event)
