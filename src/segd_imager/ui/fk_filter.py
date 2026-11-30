"""F–K workbench for one receiver-line window."""
from math import ceil, floor
from threading import Event

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSignalBlocker, Qt, Signal, Slot
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QHBoxLayout, QLabel,
                               QPushButton, QSplitter, QVBoxLayout, QWidget)

from segd_imager.qc.fk_filter import analyze_fk, candidate_fk_regions, reject_fk
from segd_imager.qc.receiver_geometry import verified_line_geometry
from segd_imager.render.region_spectrum import RegionSelection
from segd_imager.render.viewport import axis_ticks
from segd_imager.ui.toolpanels import ToolWindow
from segd_imager.ui.waveform import Waveform


class FKPlot(QWidget):
    changed = Signal()
    position_read = Signal(str)

    def __init__(self):
        super().__init__()
        self.setAccessibleName('F–K spektrumu ve bastırma çokgeni')
        self.setMinimumSize(400, 220)
        self.setMouseTracking(True)
        self.spectrum = None
        self.vertices = []
        self.raster = None
        self.fmax = 1.
        self.kmax = 1.

    def set_spectrum(self, spectrum):
        self.spectrum = spectrum
        self.vertices.clear()
        self.kmax = spectrum.metadata['spatial_nyquist'] if spectrum else 1.
        self.set_frequency(min(120., spectrum.metadata['temporal_nyquist_hz']) if spectrum else 1.)

    def set_frequency(self, maximum):
        self.fmax = maximum
        self.raster = None
        if self.spectrum is not None:
            s = self.spectrum
            count = max(2, int(np.searchsorted(s.frequency, maximum, side='right')))
            count = min(len(s.frequency), count + 1)
            # A display-only maximum per raster pixel preserves narrow ridges.
            ks = np.arange(0, len(s.order), max(1, ceil(len(s.order) / 1100)))
            fs = np.arange(0, count, max(1, ceil(count / 900)))
            power = np.abs(s.transformed[s.order, :count])
            power = np.maximum.reduceat(np.maximum.reduceat(power, ks, axis=0), fs, axis=1)
            level = np.clip(20 * np.log10(np.maximum(power / s.metadata['spectrum_peak'], 1e-3)), -60, 0)
            anchors = np.asarray([(15, 23, 53), (43, 62, 115), (27, 133, 150), (138, 192, 130), (255, 227, 119)])
            ramp = np.column_stack([np.interp(np.arange(256), np.linspace(0, 255, len(anchors)), a)
                                    for a in anchors.T]).astype(np.uint8)
            rgb = np.ascontiguousarray(ramp[np.rint((level.T[::-1] + 60) * (255 / 60)).astype(np.uint8)])
            image = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format.Format_RGB888)
            self.raster = image.copy()
            dk = abs(s.wavenumber[1] - s.wavenumber[0])
            df = s.frequency[1]
            self.bounds = (s.wavenumber[s.order[0]] - dk / 2, s.wavenumber[s.order[-1]] + dk / 2,
                           -df / 2, s.frequency[count - 1] + df / 2)
        self.update()

    def clear_polygon(self):
        self.vertices.clear()
        self.changed.emit()
        self.update()

    def _rect(self):
        return QRectF(58, 12, max(1, self.width() - 78), max(1, self.height() - 55))

    def _position(self, point):
        r = self._rect()
        return ((2 * (point.x() - r.left()) / r.width() - 1) * self.kmax,
                (r.bottom() - point.y()) * self.fmax / r.height())

    def _point(self, k, f):
        r = self._rect()
        return QPointF(r.left() + (k + self.kmax) * r.width() / (2 * self.kmax),
                       r.bottom() - f * r.height() / self.fmax)

    def mousePressEvent(self, event):
        if self.spectrum is None:
            return
        if event.button() == Qt.MouseButton.RightButton:
            if self.vertices:
                self.vertices.pop()
        elif (event.button() == Qt.MouseButton.LeftButton and len(self.vertices) < 64
              and self._rect().contains(event.position())):
            self.vertices.append(self._position(event.position()))
        else:
            return
        self.changed.emit()
        self.update()

    def mouseMoveEvent(self, event):
        if self.spectrum is None or not self._rect().contains(event.position()):
            self.position_read.emit('')
            return
        k, f = self._position(event.position())
        unit = self.spectrum.metadata['k_unit']
        value = f'{f:.1f} Hz · k {k:+.5g} {unit}'
        if f > 0 and k != 0 and self.spectrum.metadata['spacing_m'] is not None:
            value += f' · görünür hız {f / k:+.0f} m/s'
        elif f > 0 and k != 0:
            value += f' · eğim {1000 * k / f:+.2f} ms/iz'
        self.position_read.emit(value)

    def leaveEvent(self, event):
        self.position_read.emit('')
        super().leaveEvent(event)

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor('white'))
        r = self._rect()
        p.setPen(QColor('#466077'))
        if self.raster is None:
            p.drawText(r, Qt.AlignmentFlag.AlignCenter, 'F–K spektrumunu hesaplayın.')
            return
        a, b, low, high = self.bounds
        p.save()
        p.setClipRect(r)
        p.drawImage(QRectF(self._point(a, high), self._point(b, low)), self.raster)
        p.setPen(QPen(QColor(255, 255, 255, 110), 1, Qt.PenStyle.DashLine))
        p.drawLine(self._point(0, 0), self._point(0, self.fmax))
        if self.vertices:
            points = QPolygonF([self._point(k, f) for k, f in self.vertices])
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.setPen(QPen(QColor('#fff4ca'), 2))
            if len(points) >= 3:
                p.setBrush(QColor(255, 164, 82, 65))
                p.drawPolygon(points)
            else:
                p.drawPolyline(points)
            for point in points:
                p.drawEllipse(point, 3, 3)
        p.restore()
        p.setPen(QColor('#466077'))
        for f in axis_ticks(0, self.fmax, r.height(), 40)[0]:
            y = self._point(0, f).y()
            p.drawText(QRectF(14, y - 8, 39, 16), Qt.AlignmentFlag.AlignRight, f'{f:g}')
        for k in axis_ticks(-self.kmax, self.kmax, r.width(), 82)[0]:
            x = self._point(k, 0).x()
            p.drawText(QRectF(x - 32, r.bottom() + 3, 64, 16), Qt.AlignmentFlag.AlignCenter, f'{k:.4g}')
        p.drawText(QRectF(r.left(), r.bottom() + 21, r.width(), 18), Qt.AlignmentFlag.AlignCenter,
                   f'Dalga sayısı k ({self.spectrum.metadata["k_unit"]})')
        p.translate(11, r.center().y())
        p.rotate(-90)
        p.drawText(QRectF(-71, -9, 142, 18), Qt.AlignmentFlag.AlignCenter, 'Frekans (Hz)')


class FKWindow(ToolWindow):
    def __init__(self, owner):
        super().__init__(owner, 'F–K Filter', align_right=True)
        self.owner = owner
        self.escape_handler = self.escape_selection
        self.source = None
        self.spectrum = self.result = None
        self.job = None
        self.cancel_event = None
        self._syncing = False
        self.shared_region = None
        self.resize(1100, 830)
        self.setMinimumSize(720, 590)
        layout = QVBoxLayout(self)
        self.scope = QLabel()
        self.scope.setWordWrap(True)
        layout.addWidget(self.scope)

        config = QHBoxLayout()
        self.physical = QCheckBox('Geometriden metre ölçeği')
        self.physical.setChecked(True)
        self.physical.setToolTip('Seçilen bölgedeki SEG-D alıcı koordinatlarını doğrular. '
                                 'Geometri uygun değilse cycles/trace kullanır.')
        self.spacing = QLabel('Δx doğrulanmadı')
        self.spacing.setMinimumWidth(130)
        self.spacing.setStyleSheet('color: #36536b; padding: 4px 8px; background: #f0f5fa; '
                                  'border: 1px solid #d8e0e8; border-radius: 4px;')
        self.spacing.setToolTip('Seçilen alıcı geometrisinden hesaplanan yatay aralık.')
        self.physical.toggled.connect(self.clear_analysis)
        self.visible = QPushButton('Görünür alan')
        self.visible.clicked.connect(lambda: self.analyze(False))
        self.draw = QPushButton('Alan seç')
        self.draw.clicked.connect(self.begin_drawing)
        self.region = QPushButton('Seçili bölgeyi kullan')
        self.region.clicked.connect(lambda: self.analyze(True))
        for widget in (self.physical, self.spacing, self.visible, self.draw, self.region):
            config.addWidget(widget)
        config.addStretch(1)
        layout.addLayout(config)
        self.block_row = QWidget()
        blocks = QHBoxLayout(self.block_row)
        blocks.setContentsMargins(0, 0, 0, 0)
        self.blocks = QComboBox()
        self.blocks.setAccessibleName('F–K için uygun canlı iz blokları')
        self.blocks.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.blocks.setMinimumContentsLength(24)
        self.block_button = QPushButton('Bloku hesapla')
        self.block_button.clicked.connect(self.analyze_block)
        blocks.addWidget(QLabel('Uygun blok'))
        blocks.addWidget(self.blocks, 1)
        blocks.addWidget(self.block_button)
        layout.addWidget(self.block_row)
        self.block_row.hide()

        self.plot = FKPlot()
        self.plot.changed.connect(self.clear_result)
        pane = QSplitter(Qt.Orientation.Vertical)
        pane.addWidget(self.plot)
        gathers = QWidget()
        row = QHBoxLayout(gathers)
        row.setContentsMargins(0, 0, 0, 0)
        self.raw, self.filtered = Waveform(), Waveform()
        for title, wave in (('Ham kesit', self.raw), ('F–K filtreli', self.filtered)):
            panel = QWidget()
            group = QVBoxLayout(panel)
            group.setContentsMargins(0, 0, 0, 0)
            group.addWidget(QLabel(title, objectName='section'))
            wave.center_dc = False
            wave.set_mode('density')
            wave.aspect_locked = False
            wave.time_tick_pixels = 38
            group.addWidget(wave)
            row.addWidget(panel, 1)
        self.raw.viewport_changed.connect(lambda: self._sync(self.raw, self.filtered))
        self.filtered.viewport_changed.connect(lambda: self._sync(self.filtered, self.raw))
        pane.addWidget(gathers)
        pane.setSizes([360, 300])
        layout.addWidget(pane, 1)

        self.cursor = QLabel('Sol tık köşe ekler · Sağ tık son köşeyi geri alır · Skala −60…0 dB (bağıl)')
        self.plot.position_read.connect(self._cursor)
        layout.addWidget(self.cursor)
        parameters = QHBoxLayout()
        self.fmax = self._number(.001, 1e9, 100, ' Hz')
        self.fmax.valueChanged.connect(self.plot.set_frequency)
        self.attenuation = self._number(0, 80, 30, ' dB')
        self.transition = self._number(0, 20, 3, ' hücre')
        self.attenuation.valueChanged.connect(self.clear_result)
        self.transition.valueChanged.connect(self.clear_result)
        for title, control in (('Frekans görünümü', self.fmax), ('Bastırma', self.attenuation), ('Kosünüs geçişi', self.transition)):
            parameters.addWidget(QLabel(title))
            parameters.addWidget(control)
        parameters.addStretch(1)
        layout.addLayout(parameters)
        actions = QHBoxLayout()
        actions.addStretch(1)
        self.clear = QPushButton('Çokgeni temizle')
        self.clear.clicked.connect(self.plot.clear_polygon)
        self.apply = QPushButton('Önizlemeye uygula')
        self.apply.clicked.connect(self.apply_filter)
        close = QPushButton('Kapat')
        close.clicked.connect(self.close)
        for button in (self.clear, self.apply, close):
            actions.addWidget(button)
        layout.addLayout(actions)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.status)
        self.clear_analysis()

    @staticmethod
    def _number(low, high, value, suffix):
        field = QDoubleSpinBox()
        field.setDecimals(3)
        field.setRange(low, high)
        field.setValue(value)
        field.setSuffix(suffix)
        field.setKeyboardTracking(False)
        return field

    def _sync(self, left, right):
        if self._syncing or left.preview is None or right.preview is None:
            return
        if left.window != right.window or left.trace_window != right.trace_window:
            self._syncing = True
            try:
                right.set_view(left.window, left.trace_window)
            finally:
                self._syncing = False

    def _cursor(self, value):
        self.cursor.setText(value or 'Sol tık köşe ekler · Sağ tık son köşeyi geri alır · Skala −60…0 dB (bağıl)')

    def set_source(self, preview):
        if self.source is preview:
            return
        self.finish_drawing(show=False)
        self.source = preview
        self.clear_analysis()

    def begin_drawing(self):
        if self.source is None or not self.owner.waveform.has_timed_samples:
            return
        self.owner.area_selection.begin('fk')

    def escape_selection(self):
        """First discard the f-k polygon, then the shared time/trace aperture."""
        if self.plot.vertices:
            self.plot.clear_polygon()
            self.status.setText('F–K çokgeni temizlendi · Dönüşüm ve atış görünümü korundu.')
            return True
        return self.owner.area_selection.escape()

    @property
    def drawing_region(self):
        selection = self.owner.area_selection
        return selection.active and selection.target == 'fk'

    def set_region(self, region):
        if region != self.shared_region:
            self.shared_region = region
            self.clear_analysis()

    def finish_drawing(self, *, show):
        if not self.drawing_region:
            return False
        return self.owner.area_selection.cancel(show=show)

    def accept_drawn_region(self):
        if self.drawing_region:
            self.owner.area_selection.complete()
            self.analyze(True)
            return True
        return False

    def _cancel_job(self):
        if self.cancel_event is not None:
            self.cancel_event.set()
        self.job = None

    def clear_analysis(self, *, keep_blocks=False):
        self._cancel_job()
        self.spacing.setText('Δx doğrulanmadı')
        if not keep_blocks:
            self.blocks.clear()
            self.block_row.hide()
        self.spectrum = None
        self.plot.set_spectrum(None)
        self.raw.set_message('Ham kesit analiz sonrası gösterilir.')
        self.clear_result()
        selected = self.owner.selected
        self.scope.setText(f'FFID {selected.ffid} · Tek alıcı hattından bir alan seçin.'
                           if self.source is not None and selected is not None else 'Önce bir atış yükleyin.')
        self.status.clear()

    def clear_result(self):
        if self.job is not None and self.job[1] == 'filter':
            self._cancel_job()
        self.result = None
        self.filtered.set_message('Spektrumda bastırılacak alanı seçin.')
        self.status.clear()
        self._buttons()

    def _buttons(self):
        free = self.job is None
        self.visible.setEnabled(free and self.source is not None)
        self.region.setEnabled(free and self.source is not None)
        self.draw.setEnabled(free and self.source is not None)
        self.block_button.setEnabled(free and self.blocks.count() > 0)
        self.fmax.setEnabled(self.spectrum is not None)
        self.clear.setEnabled(bool(self.plot.vertices))
        self.apply.setEnabled(free and self.spectrum is not None and len(self.plot.vertices) >= 3)

    def analyze(self, selected):
        if self.source is None or self.job is not None:
            return
        wave = self.owner.waveform
        source = self.source
        region = wave.region
        if selected and region is None:
            self.status.setText('Üstteki Alan seç aracıyla bir kutu çizin veya Görünür alanı kullanın.')
            return
        if not selected:
            a, b = (max(0, floor(wave.trace_window[0])), min(len(source.samples), ceil(wave.trace_window[1])))
            lo, hi = wave.window
            if hi == wave.extent[1] and a < b:
                hi = min(t.t0 + len(s) * t.dt for t, s in zip(source.traces[a:b], source.samples[a:b]))
            region = RegionSelection(lo, hi, a, b)
            self.owner.area_selection.publish(region, 'fk')
            if self.job is not None:
                return
        self._analyze_region(region)

    def analyze_block(self):
        region = self.blocks.currentData()
        if region is not None and self.source is not None and self.job is None:
            self._analyze_region(region, keep_blocks=True)

    def _analyze_region(self, region, *, keep_blocks=False):
        source = self.source
        physical = self.physical.isChecked()
        self.clear_analysis(keep_blocks=keep_blocks)

        def inspect(cancel):
            spacing, geometry_note = None, ''
            if physical:
                try:
                    verified_line_geometry(source.traces[region.trace_start:region.trace_stop])
                    spacing = 'geometry'
                except ValueError as error:
                    geometry_note = str(error)
            try:
                spectrum = analyze_fk(source, region, spacing, cancel)
                spectrum.metadata['geometry_note'] = geometry_note
                return spectrum, (), ''
            except ValueError as error:
                return None, candidate_fk_regions(source, region, spacing, cancel), str(error)

        self._start('spectrum', inspect)

    def _offer_blocks(self, blocks, reason):
        self.blocks.clear()
        for region in blocks:
            left, right = self.source.traces[region.trace_start], self.source.traces[region.trace_stop - 1]
            first = self.source.trace_start + region.trace_start + 1
            last = self.source.trace_start + region.trace_stop
            label = f'İz {first}–{last} · {last-first+1} iz'
            if left.receiver_line is not None:
                label += f' · Hat {left.receiver_line:g}'
            if left.receiver_station is not None and right.receiver_station is not None:
                label += f' · İstasyon {left.receiver_station:g}–{right.receiver_station:g}'
            self.blocks.addItem(label, region)
        self.block_row.setVisible(bool(blocks))
        tip = 'Listeden bir blok seçip hesaplayın.' if blocks else 'Bu kapsamda uygun bir iz bloku bulunamadı.'
        self.status.setText(f'{reason} {tip}')

    def apply_filter(self):
        s = self.spectrum
        if s is None or self.job is not None:
            return
        polygon = tuple(self.plot.vertices)
        attenuation, transition = self.attenuation.value(), self.transition.value()
        self.clear_result()
        self._start('filter', lambda cancel: reject_fk(s, polygon, attenuation, transition, cancel))

    def _start(self, operation, function):
        self.cancel_event = cancel = Event()
        self.owner._token += 1
        token = self.owner._token
        self.job = token, operation
        self._buttons()
        self.status.setText('F–K dönüşümü hesaplanıyor…' if operation == 'spectrum' else 'F–K maskesi uygulanıyor…')
        self.owner._submit(token, lambda: function(cancel), self._receive, cancel, background=True)

    @Slot(object)
    def _receive(self, payload):
        token, result, error = payload
        if self.job is None or self.job[0] != token or self.owner._closing:
            return
        _, operation = self.job
        self.job = None
        if error:
            self.status.setText(error)
        elif operation == 'spectrum':
            result, blocks, reason = result
            if result is None:
                self._offer_blocks(blocks, reason)
                self._buttons()
                return
            self.spectrum = result
            self.plot.set_spectrum(result)
            m = result.metadata
            fmax = m['temporal_nyquist_hz']
            with QSignalBlocker(self.fmax):
                self.fmax.setRange(min(.001, fmax), max(.001, fmax))
                self.fmax.setValue(self.plot.fmax)
            self.raw.set_preview(result.original)
            self.raw.reset_view()
            self.spacing.setText(f'Δx {m["spacing_m"]:.3f} m' if m['spacing_m'] is not None
                                 else 'Δx doğrulanmadı')
            selected = self.owner.selected
            line = f' · Hat {m["receiver_line"]:g}' if m['receiver_line'] is not None else ''
            self.scope.setText(f'FFID {selected.ffid}{line} · {m["trace_count"]} iz × {m["sample_count"]} örnek · '
                               f'Δf {m["native_df_hz"]:.3g} Hz · Δk {m["native_dk"]:.3g} {m["k_unit"]} · '
                               f'Nyquist {fmax:.3g} Hz / ±{m["spatial_nyquist"]:.3g} {m["k_unit"]}')
            if (m.get('receiver_geometry') or {}).get('position_type') == 1:
                self.scope.setText(self.scope.text() + ' · Preplot (planlanan geometri)')
            elif m.get('geometry_note'):
                self.scope.setText(self.scope.text() + ' · Geometri doğrulanmadı')
            self.scope.setToolTip(self.scope.text() + '\n' + m.get('geometry_note', ''))
            geometry_note = m.get('geometry_note')
            note = (f'cycles/trace · {geometry_note} ' if geometry_note else '')
            if (m.get('receiver_geometry') or {}).get('position_type') == 1:
                note += 'Geometri kaynağı Preplot · planlanan alıcı konumları. '
            self.status.setText(note + 'Sol tıkla en az üç köşe yerleştirin. Örtüşen yansıma enerjisi de zayıflayabilir.')
        else:
            self.result = result
            self.filtered.set_scale_override(self.raw.native_scale, {'reference': 'raw_region_p98'})
            self.filtered.set_preview(result.preview)
            self._sync(self.raw, self.filtered)
            self.status.setText(f'{result.metadata["selected_fft_cells"]} FFT hücresi · '
                                f'{result.metadata["attenuation_db"]:g} dB maskesi · ortak ham P98 ölçeği')
        self._buttons()

    def closeEvent(self, event):
        self.finish_drawing(show=False)
        self._cancel_job()
        self._buttons()
        super().closeEvent(event)
