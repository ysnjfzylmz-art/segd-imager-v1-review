"""Inspection spectra of decoded full-resolution samples."""
from dataclasses import asdict
from functools import partial
from threading import Event
import numpy as np
from PySide6.QtCore import QPointF,QRectF,Qt,Signal
from PySide6.QtGui import QPainter,QPen,QColor,QPolygonF
from PySide6.QtWidgets import QWidget,QVBoxLayout,QHBoxLayout,QLabel,QSpinBox,QComboBox,QPushButton,QMenu

from segd_imager.render.region_spectrum import (
    DB_FLOOR, RegionSelection, analyze_region, spectrum_reference_db, trace_amplitude_spectra,
)
from segd_imager.render.trace_identity import acquisition_group, trace_identity
from segd_imager.render.viewport import axis_ticks


def frequency_ticks(nyquist, width):
    scale, unit = (1000., 'mHz') if nyquist < 5 else (1., 'Hz')
    span = nyquist * scale
    if span < 1:
        return [0.], scale, unit
    ticks, _ = axis_ticks(0., span, min(width, 76 * span), 76)
    return [tick / scale for tick in ticks], scale, unit


def visible_curve(freq, values, pixels):
    # Preserve the minimum and maximum of each frequency bin in source order.
    size = max(1, int(pixels))
    stride = (len(values) + size - 1) // size
    if stride <= 2:
        return freq, values
    count = len(values) // stride
    blocks = values[:count * stride].reshape(count, stride)
    starts = np.arange(count) * stride
    pairs = np.sort(np.column_stack((starts + blocks.argmin(1), starts + blocks.argmax(1))), axis=1)
    indices = np.r_[0, pairs.ravel(), np.arange(count * stride, len(values)), len(values) - 1]
    return freq[indices], values[indices]


class SpectrumPlot(QWidget):
    def __init__(self,parent=None):
        super().__init__(parent)
        self.curves=None
        self.show_processed = True
        self.nyquist_hz = None
        self.caption='Kayıt seçin.'
        self.setMinimumHeight(120)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor('white'))
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.curves is None or not len(self.curves[0]) or self.curves[0][-1] <= 0:
            painter.setPen(QColor('#748291'))
            painter.drawText(self.rect().adjusted(10, 6, -10, -6),
                             Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self.caption)
            return
        freq, raw, shown = self.curves
        nyquist = self.nyquist_hz if self.nyquist_hz is not None else float(freq[-1])
        rect = QRectF(50, 22, max(1, self.width() - 77), max(1, self.height() - 69))
        maximum = max(float(np.max(a)) for a in (raw, shown) if a is not None)
        top = max(0., 20 * np.ceil(maximum / 20))
        bottom = DB_FLOOR
        grid = QPen(QColor('#e5ebf1'), 1)
        label = QColor('#53687d')
        painter.setPen(label)
        painter.drawText(QRectF(0, 0, 80, 19), Qt.AlignmentFlag.AlignLeft, 'Bağıl dB')
        for db in range(int(bottom), int(top) + 1, 20):
            y = rect.top() + (top - db) / (top - bottom) * rect.height()
            painter.setPen(grid)
            painter.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
            painter.setPen(label)
            painter.drawText(QRectF(0, y - 8, 43, 16), Qt.AlignmentFlag.AlignRight, str(db))
        ticks, scale, unit = frequency_ticks(nyquist, rect.width())
        for frequency in ticks:
            x = rect.left() + frequency / nyquist * rect.width()
            painter.setPen(grid)
            painter.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
            painter.setPen(label)
            painter.drawText(QRectF(x - 25, rect.bottom() + 4, 50, 17),
                             Qt.AlignmentFlag.AlignCenter, f'{frequency * scale:.0f}')
        painter.drawText(QRectF(rect.left(), rect.bottom() + 23, rect.width(), 19),
                         Qt.AlignmentFlag.AlignCenter, f'Frekans ({unit})')
        painter.setPen(QPen(QColor('#ccd7e3'), 1))
        painter.drawRect(rect)
        painter.save()
        painter.setClipRect(rect)
        processed = shown if self.show_processed else None
        for values, color in ((raw, '#69798c'), (processed, '#176292')):
            if values is None:
                continue
            f, db = visible_curve(freq, values, rect.width())
            xs = rect.left() + f / nyquist * rect.width()
            ys = rect.top() + (top - np.clip(db, bottom, top)) / (top - bottom) * rect.height()
            painter.setPen(QPen(QColor(color), 1.35))
            painter.drawPolyline(QPolygonF([QPointF(x, y) for x, y in zip(xs, ys)]))
        painter.restore()


class Spectrum(QWidget):
    close_requested=Signal()
    manual_area_requested=Signal()
    tilt_area_requested=Signal()
    analysis_changed=Signal()

    def __init__(self, waveform, parent=None, *, submit_analysis=None):
        super().__init__(parent)
        self.waveform=waveform
        self._submit_analysis = submit_analysis
        self._active_analysis = None
        self._pending_analysis = None
        self._presented = None
        self._pinned_reference = None
        layout=QVBoxLayout(self)
        layout.setContentsMargins(8,2,8,2)
        row=QHBoxLayout()
        self.scope=QComboBox()
        self.scope.addItem('Tek iz · PSD','trace')
        self.scope.addItem('Bölge · ortalama PSD','region')
        self.scope.addItem('Ham iz · PSD','raw_trace')
        self.scope.addItem('Tek iz · genlik spektrumu','trace_amplitude')
        self.scope.setAccessibleName('Spektrum analiz kapsamı')
        self.scope.currentIndexChanged.connect(self.refresh)
        row.addWidget(self.scope)
        self.trace_label = QLabel('İz sırası')
        row.addWidget(self.trace_label)
        self.trace=QSpinBox()
        self.trace.setRange(1,1)
        self.trace.valueChanged.connect(self.refresh)
        row.addWidget(self.trace)
        self.group=QComboBox()
        self._group_options=()
        self._group_record_uid = None
        self.group.setPlaceholderText('Tarama grubu seçin')
        self.group.setAccessibleName('Spektrum SEG-D tarama grubu')
        self.group.currentIndexChanged.connect(self.refresh)
        row.addWidget(self.group)
        row.addStretch()
        self.manual_area_button = QPushButton('Manuel alan seç')
        self.manual_area_button.setFixedHeight(30)
        self.manual_area_button.setToolTip('Atış üzerinde pencere çizin, içinden taşıyın veya kenarından boyutlandırın.')
        self.manual_area_button.clicked.connect(self.manual_area_requested.emit)
        row.addWidget(self.manual_area_button)
        self.tilt_area_button = QPushButton('Eğim ver')
        self.tilt_area_button.setFixedHeight(30)
        self.tilt_area_button.setToolTip('Alan kutusunun bir köşesini yukarı veya aşağı sürükleyin.')
        self.tilt_area_button.clicked.connect(self.tilt_area_requested.emit)
        self.tilt_area_button.hide()
        row.addWidget(self.tilt_area_button)
        close=self.close_button=QPushButton('Spektrumu kapat')
        close.setFixedHeight(30)
        close.setAccessibleName('Spektrum panelini kapat ve shot görünümüne dön')
        close.setToolTip('Paneli kapatır ve bölge çizme modundan çıkar. Seçim ve hesaplanan sonuç yeniden açmak için korunur.')
        close.clicked.connect(self.close_requested.emit)
        row.addWidget(close)
        self.caption=QLabel('Kayıt seçin veya atışta bir analiz bölgesi belirleyin.')
        self.caption.setWordWrap(True)
        self.caption.setMinimumHeight(54)
        self.caption.setStyleSheet('color: #36536b; font-size: 9pt; background: #f0f5fa; '
                                   'padding: 6px 9px; border: 1px solid #e0e8ef; border-radius: 4px;')
        layout.addLayout(row)
        layout.addWidget(self.caption)
        self.plot=SpectrumPlot()
        self.plot.setAccessibleName('Spektrum grafiği')
        self.plot.setToolTip('Sağ tık ile ham tepeyi dB referansı olarak sabitleyebilirsiniz.')
        self.plot.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.plot.customContextMenuRequested.connect(self._open_reference_menu)
        layout.addWidget(self.plot,1)
        self._region=None
        self.region_result=None
        self._analysis=None
        self._last_key=None
        self._status='empty'
        self._error=None

    def set_region(self,region, *, analyze=True):
        self._region=region
        self.tilt_area_button.setVisible(region is not None)
        self.region_result=None
        self._last_key=None
        self.scope.blockSignals(True)
        self.scope.setCurrentIndex(self.scope.findData('region' if region is not None else 'trace'))
        self.scope.blockSignals(False)
        if analyze:
            self.refresh()
        else:
            self.cancel_analysis()
            self._set_notice('waiting', 'Ortak alan güncellendi. Spektrumu göster ile analiz edin.')
            self.analysis_changed.emit()

    def report(self):
        preview=self.waveform.preview
        return dict(mode=self.scope.currentData(),record_uid=preview.record_uid if preview else None,
                    region=asdict(self._region) if self._region is not None else None,
                    status=self._status,error=self._error,analysis=self._analysis,
                    receiver_lines=preview.receiver_lines if preview else None,
                    input_scope='loaded_full_resolution_preview_only',processing_input=False)

    def _caption(self,text):
        self.caption.setText(text)
        self.caption.setToolTip(text)

    def _set_notice(self, status, message):
        self._status = status
        self._analysis = None
        self._error = message if status == 'error' else None
        self.region_result = None
        self._presented = None
        self.plot.curves = None
        self.plot.nyquist_hz = None
        self.plot.caption = message
        self._caption(message)
        self.plot.update()

    def cancel_analysis(self):
        self._pending_analysis = None
        if self._active_analysis is not None:
            self._active_analysis[1].set()

    def _start_analysis(self):
        if self._active_analysis is not None or self._pending_analysis is None:
            return
        key, cancel, compute = self._pending_analysis
        self._active_analysis = key, cancel
        self._pending_analysis = None
        self._submit_analysis(compute, self._analysis_ready, cancel)

    def _analysis_ready(self, payload):
        _, result, error = payload
        key, cancel = self._active_analysis
        self._active_analysis = None
        if key == self._last_key and not cancel.is_set():
            if error:
                self._set_notice('error', error)
            else:
                self._present(result, self.waveform.preview, self.scope.currentData())
            self.analysis_changed.emit()
        self._start_analysis()

    def _caption_result(self, result, preview, scope):
        metadata = result.metadata
        if scope == 'region':
            region = self._region
            if region.right_time_shift_s:
                slope = region.right_time_shift_s * 1000 / (region.trace_stop - region.trace_start)
                heading = f'Eğimli bölge · {slope:+.2f} ms/iz'
            else:
                heading = f'Bölge · {region.time_start*1000:.6g}–{region.time_end*1000:.6g} ms'
            scan = metadata['scan_type']
            note = (f'Scan {scan if scan is not None else "?"} · Set {metadata["channel_set"]} '
                    f'· Type {metadata["channel_type"]} · {heading}\n'
                    f'{metadata["used_trace_count"]}/{metadata["group_trace_count"]} iz (grup) '
                    f'· {metadata["selected_trace_count"]} iz seçildi · ')
        else:
            index = metadata['trace_slices'][0]['page_trace_index']
            note = f'İz {preview.traces[index].number} · '
        note += (f'{metadata["samples_per_trace"]} örnek · {metadata["duration_s"]*1000:.6g} ms '
                 f'· Δf {metadata["frequency_bin_spacing_hz"]:.4g} Hz\n'
                 f'Hann ENBW {metadata["window_enbw_hz"]:.4g} Hz · Nyquist {metadata["nyquist_hz"]:.4g} Hz')
        note += (' · Genlik (örnek birimi)' if scope == 'trace_amplitude' else ' · PSD (örnek birimi²/Hz)')
        if preview.truncated_samples:
            note += ' · kesik önizleme'
        comparison = metadata['filter_comparison']
        trimmed = comparison['trimmed_head_samples_per_trace'] + comparison['trimmed_tail_samples_per_trace']
        if trimmed:
            note += f'\nOrtak geçerli aralık · iz başına {trimmed} örnek dışarıda'
        elif comparison['edge_trace_samples'] or comparison['unfiltered_trace_samples']:
            note += '\nSeçimde filtre kenarı veya filtresiz örnek var'
        if self.plot.show_processed:
            if metadata['shown_branch_available']:
                note += ' · Ham gri / filtreli mavi'
            else:
                note += f' · Filtreli eğri yok. {metadata["shown_omission_reason"]}'
        return note

    def _reference_signature(self, metadata, scope):
        return (self.waveform.reference_context, scope == 'region', scope == 'trace_amplitude',
                tuple(metadata['acquisition_group']), metadata['sample_interval_s'],
                metadata['samples_per_trace'], metadata['window'], metadata['detrend'])

    def _open_reference_menu(self, position):
        menu = QMenu()
        pin = menu.addAction('Ham tepeyi dB referansı olarak sabitle')
        pin.setEnabled(bool(self._presented and self._presented[3] is not None
                            and self.waveform.reference_context is not None))
        reset = menu.addAction('Seçimin ham tepesine dön')
        reset.setEnabled(self._pinned_reference is not None)
        choice = menu.exec(self.plot.mapToGlobal(position))
        if choice is pin:
            self.set_fixed_reference(True)
        elif choice is reset:
            self.set_fixed_reference(False)

    def set_fixed_reference(self, enabled):
        current = self._presented
        if enabled:
            if current is None or current[3] is None or self.waveform.reference_context is None:
                return
            result, preview, scope, peak = current
            self._pinned_reference = self._reference_signature(result.metadata, scope), preview.record_uid, peak
        else:
            self._pinned_reference = None
        if current is not None:
            self._present(*current[:3])
            self.analysis_changed.emit()

    def _present(self, result, preview, scope):
        metadata = result.metadata
        self._analysis = dict(metadata)
        if scope == 'region':
            self.region_result = result
        else:
            trace_index = metadata['trace_slices'][0]['page_trace_index']
            self._analysis = {**metadata, **trace_identity(preview.traces[trace_index]),
                              'trace_position': trace_index, 'sample_count': metadata['samples_per_trace'],
                              'dt_seconds': metadata['sample_interval_s']}
        raw_db, shown_db = result.raw_db, result.shown_db
        raw, shown = result.raw_psd, result.shown_psd
        reference = metadata['relative_reference_raw_psd_peak']
        if scope == 'trace_amplitude':
            raw, shown = trace_amplitude_spectra(result)
            peak = float(raw.max())
            reference = peak if peak > 0 else None
            self._analysis.update(method='single_trace_hann_coherent_peak_amplitude',
                                  amplitude_units='decoded_sample_unit',
                                  relative_reference_raw_amplitude_peak=reference)
            raw_db = spectrum_reference_db(raw, reference, power=False)
            shown_db = spectrum_reference_db(shown, reference, power=False)
        note = self._caption_result(result, preview, scope)
        self._presented = result, preview, scope, reference
        reference_mode, reference_source, plot_reference = 'selection_raw_peak', preview.record_uid, reference
        if self._pinned_reference is not None:
            signature, source, pinned_peak = self._pinned_reference
            if reference is not None and signature == self._reference_signature(metadata, scope):
                reference_mode, reference_source, plot_reference = 'fixed_raw_peak', source, pinned_peak
                power = scope != 'trace_amplitude'
                raw_db = spectrum_reference_db(raw, plot_reference, power=power)
                shown_db = spectrum_reference_db(shown, plot_reference, power=power)
            elif reference is not None:
                note += ' · Sabit dB referansı bu kapsamda askıda'
        self._analysis['display_db_reference'] = {
            'mode': reference_mode, 'source_record_uid': reference_source, 'value': plot_reference,
        }
        self.plot.nyquist_hz = metadata['nyquist_hz']
        if raw_db is None:
            self._status = 'no_reference'
            self.plot.caption = 'Ham spektrumda pozitif referans yok. Bağıl dB hesaplanmadı.'
            note += ' · bağıl referans yok'
        else:
            self._status = 'ok'
            self.plot.curves = result.frequencies, raw_db, shown_db
            note += (' · sabit ham dB referansı' if reference_mode == 'fixed_raw_peak' else ' · ham tepe 0 dB')
        self._caption(note)
        self.plot.update()

    def _update_groups(self, preview, scope):
        groups = ()
        if scope == 'region' and preview is not None and self._region is not None:
            groups = tuple(dict.fromkeys(acquisition_group(t) for t in
                           preview.traces[self._region.trace_start:self._region.trace_stop]))
        source_uid = preview.record_uid if preview is not None else None
        if groups != self._group_options or source_uid != self._group_record_uid:
            previous = (self.group.currentData() if len(self._group_options) > 1
                        and self._group_record_uid == source_uid else None)
            self.group.blockSignals(True)
            self.group.clear()
            for scan, channel_set, channel_type in groups:
                self.group.addItem(f'Scan {scan if scan is not None else "?"} · Set {channel_set} · Type {channel_type}',
                                   (scan, channel_set, channel_type))
            if len(groups) > 1:
                self.group.setCurrentIndex(groups.index(previous) if previous in groups else -1)
            self._group_options = groups
            self._group_record_uid = source_uid
            self.group.blockSignals(False)
        self.group.setVisible(scope == 'region' and len(groups) > 1)

    def refresh(self):
        preview = self.waveform.preview
        status = self.waveform.display_status
        scope = self.scope.currentData()
        self._update_groups(preview, scope)
        raw_only = scope == 'raw_trace'
        filter_key = () if raw_only else (self.waveform.spectral_settings, status.get('band_enabled'),
                    tuple(status.get('corners_hz', ())) if status.get('band_enabled') else (), status.get('error'))
        if preview is not None and preview.samples:
            self.trace.blockSignals(True)
            self.trace.setMaximum(len(preview.samples))
            self.trace.blockSignals(False)
        key = (id(preview), filter_key, scope, self.group.currentData(),
               self._region if scope == 'region' else self.trace.value())
        if key == self._last_key:
            return
        self._last_key = key
        self.cancel_analysis()
        self.plot.curves = None
        self.plot.nyquist_hz = None
        self.region_result = self._analysis = self._error = None
        self._status = 'empty'
        self.trace.setVisible(scope != 'region')
        self.trace_label.setVisible(scope != 'region')
        self.plot.show_processed = not raw_only and self.waveform.filter_active
        self._calculate(preview, scope)
        self.analysis_changed.emit()

    def _calculate(self, preview, scope):
        if preview is None or not preview.samples:
            self._set_notice('empty', 'Yüklenmiş örnek yok. Kapsam mevcut önizlemeyle sınırlı.')
            return
        if scope == 'region':
            gate = self._region
            if gate is None:
                self._set_notice('empty', 'Bölge analizi için atış üzerinde bir zaman–iz alanı seçin.')
                return
            group = self.group.currentData()
            if len(self._group_options) > 1 and group is None:
                self._set_notice('choose_group', 'Seçili alanda birden çok SEG-D tarama grubu var. Analiz için bir grup seçin.')
                return
        else:
            j = self.trace.value() - 1
            trace = preview.traces[j]
            if not trace.timing_known or not np.isfinite(trace.t0):
                self._set_notice('error', 'İzin başlangıç zamanı bilinmiyor.')
                return
            if not np.isfinite(trace.dt) or trace.dt <= 0:
                self._set_notice('error', 'İzin örnekleme aralığı geçersiz.')
                return
            gate = RegionSelection(trace.t0, trace.t0 + len(preview.samples[j]) * trace.dt, j, j + 1)
            group = acquisition_group(trace)

        # Snapshot native arrays and flags before queueing. Display gain and
        # paint coordinates never enter either spectral branch.
        status = self.waveform.display_status
        field = self.waveform.field_filter_result if self.plot.show_processed else None
        shown = self.waveform.display_samples if self.plot.show_processed else None
        legacy_corners = (tuple(status.get('corners_hz', ())) if self.plot.show_processed
                          and self.waveform.spectral_settings is None and status.get('band_enabled') else None)
        display_error = status.get('error') if self.plot.show_processed else 'Ham dal seçili veya filtre kapalı.'
        if self.plot.show_processed and self.waveform.spectral_settings is not None and field is None:
            display_error = display_error or 'Filtre örnek geçerlilik işaretleri mevcut değil.'
        cancel = Event()
        compute = partial(analyze_region, preview, shown, gate, display_error,
                          group=group, display_flags=tuple(t.flags for t in field.traces) if field else None,
                          legacy_band_corners=legacy_corners, cancel=cancel)
        if (scope == 'region' and gate.trace_stop - gate.trace_start > 128 and self._submit_analysis is not None):
            self._set_notice('pending', 'Spektrum hesaplanıyor…')
            self._pending_analysis = self._last_key, cancel, compute
            self._start_analysis()
            return
        try:
            self._present(compute(), preview, scope)
        except ValueError as error:
            self._set_notice('error', str(error))
