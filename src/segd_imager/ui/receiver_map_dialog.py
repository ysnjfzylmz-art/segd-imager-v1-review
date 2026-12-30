"""Interactive receiver map for inspecting the daily QC report."""

from dataclasses import dataclass

from PySide6.QtCore import QPointF, QRectF, QSignalBlocker, Qt, Signal
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import QComboBox, QDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from segd_imager.qc.receiver_map import POSITION_TYPES
from segd_imager.ui.receiver_map import (
    MAX_MAP_WIDTH,
    draw_receiver_map,
    receiver_layer_style,
    receiver_map_geometry,
    update_map_choices,
)


_ZOOM_STEP = 1.3
_MAX_ZOOM = 24.


@dataclass(frozen=True)
class _MapView:
    center: tuple[float, float] | None = None
    zoom: float = 1.


class _ReceiverMapCanvas(QWidget):
    view_changed = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAccessibleName('Alıcı konumları koordinat haritası')
        self.setMouseTracking(True)
        self.setMinimumSize(280, 160)
        self._positions = ()
        self._colors = None
        self._view = _MapView()
        self._frame_width = None
        self._geometry = None
        self._image = None
        self._drag = None

    def set_content(self, positions, colors, view):
        if positions is not self._positions:
            self._frame_width = None
        self._positions = positions
        self._colors = tuple(colors) if colors is not None else None
        self._view = view
        self._drag = None
        self.unsetCursor()
        self._image = None
        self.update()

    def _layout(self):
        width = min(MAX_MAP_WIDTH, self.width(), int(self.height() * 1.8))
        if width != self._frame_width:
            self._frame_width = width
            self._geometry = receiver_map_geometry(self._positions, width)
            self._image = None
        frame = self._geometry
        if frame is None:
            return None, QPointF()
        return frame, QPointF((self.width() - frame.map_width) / 2,
                              (self.height() - frame.map_height) / 2)

    @staticmethod
    def _bounded_center(frame, center, zoom):
        if center is None or zoom == 1.:
            return frame.center
        extra_scale = frame.metres_per_pixel * (1. - 1. / zoom) / 2
        max_dx = frame.rect.width() * extra_scale
        max_dy = frame.rect.height() * extra_scale
        x, y = frame.center
        return (min(x + max_dx, max(x - max_dx, center[0])),
                min(y + max_dy, max(y - max_dy, center[1])))

    def _set_view(self, view):
        if self._view == view:
            return
        self._view = view
        self._image = None
        self.update()
        self.view_changed.emit(view)

    def paintEvent(self, event):
        frame, origin = self._layout()
        if frame is not None and self._image is None:
            center = self._bounded_center(frame, self._view.center, self._view.zoom)
            self._image = draw_receiver_map(self._positions, point_colors=self._colors,
                                            map_width=frame.map_width, view_center=center,
                                            zoom=self._view.zoom)
        painter = QPainter(self)
        try:
            painter.fillRect(self.rect(), QColor('white'))
            if self._image is not None:
                target = QRectF(origin.x(), origin.y(), frame.map_width, frame.map_height)
                painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
                painter.drawImage(target, self._image)
            else:
                painter.setPen(self.palette().color(self.foregroundRole()))
                painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, 'Haritaya uygun alıcı konumu yok.')
        finally:
            painter.end()

    def zoom_by(self, factor, position=None):
        frame, origin = self._layout()
        if frame is None:
            return False
        zoom = self._view.zoom
        next_zoom = min(_MAX_ZOOM, max(1., round(zoom * factor, 10)))
        anchor = frame.rect.center() if position is None else position - origin
        if not frame.rect.contains(anchor):
            return False
        if next_zoom == zoom:
            return True
        current_x, current_y = self._bounded_center(frame, self._view.center, zoom)
        scale_delta = frame.metres_per_pixel * (1. / zoom - 1. / next_zoom)
        middle = frame.rect.center()
        candidate = (current_x + (anchor.x() - middle.x()) * scale_delta,
                     current_y - (anchor.y() - middle.y()) * scale_delta)
        center = self._bounded_center(frame, candidate, next_zoom)
        self._set_view(_MapView(center, next_zoom) if next_zoom > 1. else _MapView())
        return True

    def fit(self):
        self._drag = None
        self.unsetCursor()
        self._set_view(_MapView())

    def zoom_in(self):
        self.zoom_by(_ZOOM_STEP)

    def zoom_out(self):
        self.zoom_by(1. / _ZOOM_STEP)

    def wheelEvent(self, event):
        delta = event.angleDelta().y() or event.pixelDelta().y()
        steps = min(8., max(-8., delta / 120.))
        if delta and self.zoom_by(_ZOOM_STEP ** steps, event.position()):
            event.accept()
        else:
            event.ignore()

    def mousePressEvent(self, event):
        frame, origin = self._layout()
        if (event.button() != Qt.MouseButton.LeftButton or self._view.zoom <= 1.
                or frame is None or not frame.rect.contains(event.position() - origin)):
            super().mousePressEvent(event)
            return
        center = self._bounded_center(frame, self._view.center, self._view.zoom)
        self._drag = event.position(), center
        self.setCursor(Qt.CursorShape.ClosedHandCursor)
        event.accept()

    def mouseMoveEvent(self, event):
        frame, origin = self._layout()
        if frame is None:
            return
        if self._drag is None:
            if self._view.zoom > 1. and frame.rect.contains(event.position() - origin):
                self.setCursor(Qt.CursorShape.OpenHandCursor)
            else:
                self.unsetCursor()
            return
        start, (east, north) = self._drag
        delta = event.position() - start
        scale = frame.metres_per_pixel / self._view.zoom
        center = self._bounded_center(frame, (east - delta.x() * scale, north + delta.y() * scale),
                                      self._view.zoom)
        self._set_view(_MapView(center, self._view.zoom))
        event.accept()

    def mouseReleaseEvent(self, event):
        if self._drag is not None and event.button() == Qt.MouseButton.LeftButton:
            self._drag = None
            self.mouseMoveEvent(event)
            event.accept()
        else:
            super().mouseReleaseEvent(event)

    def leaveEvent(self, event):
        if self._drag is None:
            self.unsetCursor()
        super().leaveEvent(event)


class ReceiverMapDialog(QDialog):
    """Keep a view for each coordinate group of the displayed report."""

    criterion_changed = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Günlük Sensör QC · Alıcı haritası')
        self.resize(980, 640)
        self._data = None
        self._views = {}

        self.criterion_choice = QComboBox()
        self.criterion_choice.setAccessibleName('Alıcı haritası hata filtresi')
        criterion_label = QLabel('Hata filtresi')
        criterion_label.setBuddy(self.criterion_choice)
        update_map_choices(self.criterion_choice, None)
        self.criterion_choice.currentIndexChanged.connect(self._select_criterion)
        self.layer_choice = QComboBox()
        self.layer_label = QLabel('Koordinat grubu')
        self.layer_label.setBuddy(self.layer_choice)
        self.layer_choice.currentIndexChanged.connect(self._show_layer)
        self.zoom_in_button = QPushButton('+')
        self.zoom_in_button.setAccessibleName('Yakınlaştır')
        self.zoom_out_button = QPushButton('−')
        self.zoom_out_button.setAccessibleName('Uzaklaştır')
        self.fit_button = QPushButton('Sığdır')
        self.zoom_label = QLabel()
        self.zoom_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.zoom_label.setMinimumWidth(self.zoom_label.fontMetrics().horizontalAdvance('%2400') + 8)
        for button in (self.zoom_in_button, self.zoom_out_button):
            button.setFixedWidth(36)

        self.canvas = _ReceiverMapCanvas(self)
        self.canvas.view_changed.connect(self._remember_view)
        self.zoom_in_button.clicked.connect(self.canvas.zoom_in)
        self.zoom_out_button.clicked.connect(self.canvas.zoom_out)
        self.fit_button.clicked.connect(self.canvas.fit)
        toolbar = QHBoxLayout()
        toolbar.addWidget(criterion_label)
        toolbar.addWidget(self.criterion_choice)
        toolbar.addWidget(self.layer_label)
        toolbar.addWidget(self.layer_choice)
        toolbar.addStretch()
        for widget in (self.zoom_out_button, self.zoom_label, self.zoom_in_button, self.fit_button):
            toolbar.addWidget(widget)

        self.legend = QLabel()
        self.legend.setMinimumHeight(self.legend.fontMetrics().height() + 4)
        self.legend.setWordWrap(True)
        self.legend.setTextFormat(Qt.TextFormat.RichText)
        self.legend.setToolTip('Sayılar seçili koordinat grubunun tamamını kapsar.')
        self.hint = QLabel('Tekerlekle yakınlaştırın. Haritayı sol tuşla sürükleyin.')
        close_button = QPushButton('Kapat')
        close_button.clicked.connect(self.close)
        for button in (self.zoom_in_button, self.zoom_out_button, self.fit_button, close_button):
            button.setAutoDefault(False)
        footer = QHBoxLayout()
        footer.addWidget(self.hint, 1)
        footer.addWidget(close_button)

        layout = QVBoxLayout(self)
        layout.addLayout(toolbar)
        layout.addWidget(self.canvas, 1)
        layout.addWidget(self.legend)
        layout.addLayout(footer)
        self._show_layer()

    def set_map(self, data, criterion):
        if self._data is data and self.criterion_choice.currentData() == criterion:
            return
        if self._data is not data:
            self._data = data
            self._views.clear()
            update_map_choices(self.criterion_choice, data, criterion)
            with QSignalBlocker(self.layer_choice):
                self.layer_choice.clear()
                for index, layer in enumerate((data or {}).get('layers', ()), 1):
                    kind = POSITION_TYPES[layer['position_type']]
                    self.layer_choice.addItem(f'{index} · {kind} konumlar')
        with QSignalBlocker(self.criterion_choice):
            self.criterion_choice.setCurrentIndex(max(0, self.criterion_choice.findData(criterion)))
        self._show_layer()

    def _select_criterion(self):
        self._show_layer()
        self.criterion_changed.emit(self.criterion_choice.currentData())

    def _show_layer(self):
        index = self.layer_choice.currentIndex()
        layers = (self._data or {}).get('layers', ())
        enough_layers = len(layers) > 1
        self.layer_label.setVisible(enough_layers)
        self.layer_choice.setVisible(enough_layers)
        view = self._views.get(index, _MapView())
        if index < 0:
            positions, colors, legend = (), None, ''
        else:
            layer = layers[index]
            criteria = self._data.get('criteria', {})
            positions = layer['positions']
            colors, legend = receiver_layer_style(layer, criteria, self.criterion_choice.currentData())
        self.canvas.set_content(positions, colors, view)
        self.legend.setText(legend)
        self.hint.setVisible(bool(positions))
        self._update_controls(view)

    def _remember_view(self, view):
        self._views[self.layer_choice.currentIndex()] = view
        self._update_controls(view)

    def _update_controls(self, view):
        has_layer = self.layer_choice.currentIndex() >= 0
        self.zoom_label.setText(f'%{view.zoom * 100:.0f}')
        self.zoom_in_button.setEnabled(has_layer and view.zoom < _MAX_ZOOM)
        self.zoom_out_button.setEnabled(has_layer and view.zoom > 1.)
        self.fit_button.setEnabled(has_layer and view.zoom > 1.)
