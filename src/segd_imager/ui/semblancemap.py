"""Fixed 0..1 scalar map; no automatic gain, smoothing or probability scale."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import QWidget

from segd_imager.qc.local_semblance import REASONS
from segd_imager.render.viewport import axis_ticks
from segd_imager.ui.waveform import Waveform


class SemblanceMap(QWidget):
    cell_picked = Signal(int, int)
    hovered = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.result = None
        self.image = None
        self.message = 'Local Semblance haritası henüz hesaplanmadı.'
        self.xwindow = (0., 1.)
        self.ywindow = (0., 1.)
        self.setMinimumSize(320, 200)
        self.setMouseTracking(True)
        self.setAccessibleName('Local Semblance · Station Time · 0–1 koherens haritası')
        anchors = np.array([[0, 34, 78], [65, 78, 108], [125, 124, 120], [188, 174, 108], [254, 232, 56]])
        x = np.linspace(0, 1, 256)
        self.palette = np.column_stack([np.interp(x, np.linspace(0, 1, 5), anchors[:, j]) for j in range(3)]).astype(np.uint8)

    def clear(self, message='Yeni analiz gerekli.'):
        self.result = self.image = None
        self.message = message
        self.update()

    def set_result(self, result):
        self.result = result
        values = result.semblance.T
        finite = np.isfinite(values)
        colors = self.palette[np.rint(np.nan_to_num(values)*255).astype(np.uint8)]
        rgba = np.full((*values.shape, 4), 255, dtype=np.uint8)
        rgba[:, :, :3] = colors
        rgba[~finite, :3] = (225, 229, 233)
        h, w = values.shape
        self.image = QImage(rgba.data, w, h, int(rgba.strides[0]), QImage.Format.Format_RGBA8888).copy()
        self.reset_view()

    def reset_view(self):
        if self.result is not None:
            self.xwindow = (0., float(self.result.semblance.shape[0]))
            self.ywindow = (0., float(self.result.semblance.shape[1]))
        self.update()

    def plot_rect(self):
        return QRectF(65, 33, max(1, self.width()-85), max(1, self.height()-112))

    def cell_at(self, point):
        r = self.plot_rect()
        if self.result is None or not r.contains(point):
            return None
        i = int(self.xwindow[0]+(point.x()-r.left())/r.width()*(self.xwindow[1]-self.xwindow[0]))
        k = int(self.ywindow[0]+(point.y()-r.top())/r.height()*(self.ywindow[1]-self.ywindow[0]))
        nx, nt = self.result.semblance.shape
        return (min(nx-1, max(0, i)), min(nt-1, max(0, k)))

    def mouseMoveEvent(self, event):
        cell = self.cell_at(event.position())
        if cell:
            i, k = cell
            r = self.result
            t = r.original.traces[i]
            message = f'{Waveform.station_label(t)} · {(t.t0+int(r.sample_indices[k])*t.dt)*1000:.3f} ms · '
            if np.isfinite(r.semblance[i, k]):
                message += f'S={r.semblance[i,k]:.4f} · p={r.best_slope[i,k]:+.3g} ms/trace · RMS={r.local_rms[i,k]:.4g} decode'
            else:
                message += REASONS[int(r.reason[i, k])]
            self.hovered.emit(message)
        super().mouseMoveEvent(event)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            cell = self.cell_at(event.position())
            if cell:
                self.cell_picked.emit(*cell)
        super().mousePressEvent(event)

    def wheelEvent(self, event):
        if self.cell_at(event.position()) is None or not event.angleDelta().y():
            event.ignore()
            return
        rect = self.plot_rect()
        factor = .8 if event.angleDelta().y() > 0 else 1.25
        def zoom(window, fraction, limit):
            span = min(float(limit), max(1., (window[1]-window[0])*factor))
            start = window[0]+fraction*(window[1]-window[0]-span)
            start = min(float(limit)-span, max(0., start))
            return start, start+span
        modifiers = event.modifiers()
        if not modifiers & Qt.KeyboardModifier.ShiftModifier:
            self.xwindow = zoom(self.xwindow, (event.position().x()-rect.left())/rect.width(), self.result.semblance.shape[0])
        if not modifiers & Qt.KeyboardModifier.ControlModifier:
            self.ywindow = zoom(self.ywindow, (event.position().y()-rect.top())/rect.height(), self.result.semblance.shape[1])
        self.update()
        event.accept()

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor('white'))
        if self.result is None or self.image is None:
            p.setPen(QColor('#637587'))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.message)
            p.end()
            return
        r = self.plot_rect()
        p.drawImage(r, self.image, QRectF(self.xwindow[0], self.ywindow[0],
                                        self.xwindow[1]-self.xwindow[0], self.ywindow[1]-self.ywindow[0]))
        p.setPen(QPen(QColor('#a5b3c1')))
        p.drawRect(r)
        p.setPen(QColor('#566c80'))
        p.drawText(5, 15, 'Time (ms)')
        p.drawText(QRectF(r.left(), 1, r.width(), 16), Qt.AlignmentFlag.AlignCenter, 'Station / iz sırası · yerel pencere merkezi')
        trace = self.result.original.traces[0]
        step_samples = self.result.metadata['map_time_step_samples']
        tmin, tmax = (trace.t0+y*trace.dt*step_samples for y in self.ywindow)
        ticks, step = axis_ticks(tmin, tmax, r.height(), 65)
        decimals = max(0, int(-np.floor(np.log10(step*1000))))
        for t in ticks:
            y = r.top()+(t-tmin)/(tmax-tmin)*r.height()
            p.drawText(QRectF(1, y-9, 56, 18), Qt.AlignmentFlag.AlignRight, f'{t*1000:.{decimals}f}')
        lo, hi = self.xwindow
        pitch = max(1, int(np.ceil((hi-lo)/max(1, r.width()/90))))
        for i in range(max(0, int(np.ceil(lo-.5))), min(len(self.result.original.traces), int(np.ceil(hi-.5))), pitch):
            x = r.left()+(i+.5-lo)/(hi-lo)*r.width()
            p.drawText(QRectF(x-40, 17, 80, 16), Qt.AlignmentFlag.AlignCenter,
                       Waveform.station_label(self.result.original.traces[i]))
        y = r.bottom()+16
        for j in range(256):
            color = self.palette[j]
            p.fillRect(QRectF(r.left()+j*r.width()/256, y, r.width()/256+1, 12), QColor(*map(int, color)))
        for value in (0, .25, .5, .75, 1):
            p.drawText(QRectF(r.left()+value*r.width()-15, y+13, 35, 18), Qt.AlignmentFlag.AlignCenter, f'{value:g}')
        p.drawText(QRectF(r.left(), y+34, r.width(), 18), Qt.AlignmentFlag.AlignCenter,
                   'S: koherens, gürültü olasılığı değil · Gri: hesaplanamadı · Tıkla: ham bölge · Tekerlek: zoom')
        p.end()
