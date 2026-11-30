"""Top navigation, floating tools and scrollable parameter pages."""
from __future__ import annotations

from PySide6.QtCore import QEvent, Signal, Qt
from PySide6.QtWidgets import (
    QApplication, QDialog, QScrollArea, QWidget, QVBoxLayout,
    QLabel, QFrame, QComboBox, QAbstractSpinBox, QPushButton, QSizePolicy, QAbstractItemView, QTableWidget,
)


class ToolWindow(QDialog):
    """A movable, modeless companion outside the shot layout."""
    def __init__(self, owner, title, *, align_right=False):
        super().__init__(owner, Qt.WindowType.Tool)
        self.setWindowTitle(title)
        self.setModal(False)
        self._align_right = align_right
        self._placed = False
        self.escape_handler = None

    def show_tool(self):
        screens = QApplication.screens()
        if not self.isVisible() and screens and (
            not self._placed or not any(
                screen.availableGeometry().contains(self.frameGeometry().center())
                for screen in screens
            )
        ):
            viewer_screen = self.parentWidget().screen()
            target = next((screen for screen in screens if screen != viewer_screen), viewer_screen)
            area = target.availableGeometry()
            margin = 24
            self.resize(min(self.width(), area.width() - margin * 2),
                        min(self.height(), area.height() - margin * 2))
            x = area.right() - self.width() - margin if self._align_right else area.left() + margin
            y = min(area.top() + 100, area.bottom() - self.height() - margin)
            self.move(max(area.left(), x), max(area.top(), y))
            self._placed = True
        self.show()
        self.raise_()
        self.activateWindow()

    def showEvent(self, event):
        # Preserve the toolbar behavior when a field passes Return to its window.
        for button in self.findChildren(QPushButton):
            button.setAutoDefault(False)
            button.setDefault(False)
        super().showEvent(event)

    def event(self, event):
        if event.type() == QEvent.Type.ShortcutOverride and event.key() == Qt.Key.Key_Escape:
            event.accept()
            return True
        return super().event(event)

    def keyPressEvent(self, event):
        if (event.key() == Qt.Key.Key_Escape and self.escape_handler is not None
                and self.escape_handler()):
            event.accept()
            return
        super().keyPressEvent(event)


def accept_file_drop(event):
    if (event.possibleActions() & Qt.DropAction.CopyAction
            and any(url.isLocalFile() for url in event.mimeData().urls())):
        event.setDropAction(Qt.DropAction.CopyAction)
        event.accept()
        return True
    event.ignore()
    return False


class ShotListTable(QTableWidget):
    files_dropped = Signal(list)

    def __init__(self):
        super().__init__(0, 4)
        self.setDragDropMode(QAbstractItemView.DragDropMode.DropOnly)

    def dragEnterEvent(self, event):
        accept_file_drop(event)

    def dragMoveEvent(self, event):
        accept_file_drop(event)

    def dropEvent(self, event):
        if accept_file_drop(event):
            self.files_dropped.emit(event.mimeData().urls())


class ToolPage(QScrollArea):
    """One readable form column with no horizontal control overflow."""
    def __init__(self,title,parent=None):
        super().__init__(parent)
        self.title=title
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        body=QWidget()
        self.form=QVBoxLayout(body)
        self.form.setContentsMargins(14,10,14,14)
        self.form.setSpacing(9)
        self.form.addStretch()
        self.setWidget(body)

    def addWidget(self,widget):
        if isinstance(widget,QLabel):
            widget.setWordWrap(True)
            widget.setStyleSheet('color: #62778b; font-size: 9pt;')
        else:
            widget.setMinimumWidth(0)
            widget.setMaximumWidth(16777215)
            widget.setSizePolicy(QSizePolicy.Policy.Expanding,QSizePolicy.Policy.Fixed)
            if isinstance(widget,QComboBox):
                widget.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
                widget.setMinimumContentsLength(10)
            if isinstance(widget,QAbstractSpinBox):widget.setMinimumHeight(32)
        self.form.insertWidget(self.form.count()-1,widget)

    def addSeparator(self):
        line=QFrame()
        line.setFrameShape(QFrame.Shape.HLine)
        line.setStyleSheet('color: #dce5ee;')
        self.form.insertWidget(self.form.count()-1,line)
