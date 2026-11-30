"""Portable, diagnostic-only near-zero dip trial controls."""
from __future__ import annotations

import json
from threading import Event

from PySide6.QtCore import QObject, QSignalBlocker, Slot
from PySide6.QtWidgets import (
    QComboBox, QDoubleSpinBox, QHBoxLayout, QLabel, QPushButton, QSpinBox,
    QVBoxLayout, QStackedWidget,
)

from segd_imager.qc.linear_noise import LinearNoiseParameters, isolate_near_zero
from segd_imager.qc.local_semblance import SemblanceParameters, SemblanceResult, local_semblance, REASONS
from segd_imager.qc.frequency_slope_amplitude import SelectionResult, select_frequency_slope_amplitude
from segd_imager.render.region_spectrum import RegionSelection
from segd_imager.render.gain import FIXED_MIN, FIXED_MAX
from segd_imager.ui.toolpanels import ToolWindow
from segd_imager.ui.waveform import Waveform
from segd_imager.ui.semblancemap import SemblanceMap
from segd_imager.ui.frequencyselection import FrequencySelectionControls


class LinearNoiseControls(QObject):
    def __init__(self, owner, page):
        super().__init__(owner)
        self.owner = owner
        self.page = page
        self.source = self.result = None
        self._updating = False
        self._generation = 0
        self._job = None
        self._cancel = None
        self._last_method = 'fk'
        self._method_slopes = {'fk': .25, 'semblance': 0., 'fsa': .25}
        self._method_references = {'fk': 'independent', 'semblance': 'independent', 'fsa': 'component'}
        page.addWidget(QLabel('DENEME · Çizgisel Gürültü Kontrol'))
        page.addWidget(QLabel('Method'))
        self.method = QComboBox()
        self.method.addItem('F–K · Near-zero Dip Pass', 'fk')
        self.method.addItem('Local Semblance · yatay koherens', 'semblance')
        self.method.addItem('Frequency / Slope / Amplitude', 'fsa')
        self.method.setAccessibleName('Çizgisel Gürültü Kontrol Method')
        page.addWidget(self.method)
        page.addWidget(QLabel('Yatay bileşenleri görünür kılar. Girdi her zaman ham decode örnekleridir; ana Filter / Gain ayarlarından bağımsızdır.'))
        page.addWidget(QLabel('1 · İncelenecek alan'))
        self.source_label = QLabel('Önce bir atış yükleyin.')
        page.addWidget(self.source_label)
        self.draw = QPushButton('Alan seç')
        self.draw.setToolTip('Üst araç çubuğundaki ortak seçim kutusunu kullanır. Seçim bitince bu araca döner.')
        self.draw.clicked.connect(lambda: self.owner.area_selection.begin('linear'))
        page.addWidget(self.draw)
        self.full = QPushButton('Yüklenmiş kaydın tamamı')
        self.full.clicked.connect(self.select_full)
        page.addWidget(self.full)
        self.visible = QPushButton('Ana ekrandaki görünür alan')
        self.visible.clicked.connect(self.select_visible)
        page.addWidget(self.visible)
        self.bounds_toggle = QPushButton('Zaman / iz sınırlarını düzenle')
        self.bounds_toggle.setCheckable(True)
        self.bounds_toggle.toggled.connect(self._bounds_visibility)
        page.addWidget(self.bounds_toggle)
        self.first = self._spin(page, 'First Trace', 1, 1024, 1, integer=True)
        self.last = self._spin(page, 'Last Trace (inclusive)', 1, 1024, 1, integer=True)
        self.start = self._spin(page, 'Start Time (ms)', -86400000, 86400000, 0, decimals=6)
        self.end = self._spin(page, 'End Time (ms, exclusive)', -86400000, 86400000, 1, decimals=6)
        for spin in (self.first, self.last, self.start, self.end):
            spin.editingFinished.connect(self.publish_edited_bounds)
        page.addSeparator()
        page.addWidget(QLabel('2 · Analiz ayarları'))
        self.slope = self._spin(page, 'Slope Tolerance (± ms/trace)', 0, 100, .25, decimals=3)
        self.slope.setSingleStep(.05)
        self.taper = self._spin(page, 'Slope Taper (%)', 0, 100, 50)
        self.fmin = self._spin(page, 'Frequency Min (Hz)', .001, 500000, 5, decimals=3)
        self.fmax = self._spin(page, 'Frequency Max (Hz)', .002, 500000, 120, decimals=3)
        self.aperture = self._spin(page, 'Channel Aperture (odd)', 3, 65, 9, integer=True)
        self.aperture.setSingleStep(2)
        self.time_gate = self._spin(page, 'Time Window (ms)', .001, 2000, 40, decimals=3)
        self.rms_floor = self._spin(page, 'Minimum RMS (% of ROI P98)', .000001, 10, .000001, decimals=6)
        self.time_step = self._spin(page, 'Time Step (ms)', .001, 2000, 10, decimals=3)
        self.selection_controls = FrequencySelectionControls()
        self.selection_controls.changed.connect(self._draft_changed)
        page.addWidget(self.selection_controls)
        self.apply = QPushButton('Yatay bileşeni hesapla')
        self.apply.setObjectName('primary')
        self.apply.clicked.connect(self.analyze)
        page.addWidget(self.apply)
        self.cancel = QPushButton('Analizi iptal et')
        self.cancel.clicked.connect(self.cancel_analysis)
        self.cancel.setEnabled(False)
        page.addWidget(self.cancel)
        page.addSeparator()
        page.addWidget(QLabel('3 · Görsel inceleme'))
        self.open_view = QPushButton('Tanılama görünümünü aç')
        self.open_view.clicked.connect(self.show_result)
        page.addWidget(self.open_view)
        self.info = QPushButton('i Bilgi')
        self.info.clicked.connect(self.show_help)
        page.addWidget(self.info)
        self.feedback = QLabel('Yalnız tanılama; otomatik gürültü kararı veya dışlama üretmez.')
        page.addWidget(self.feedback)
        self.view = ToolWindow(owner, 'Çizgisel Gürültü Kontrol · Deneme')
        self.view.resize(1080, 720)
        self.view.setMinimumSize(650, 430)
        layout = QVBoxLayout(self.view)
        self.caption = QLabel('')
        self.caption.setWordWrap(True)
        layout.addWidget(self.caption)
        row = QHBoxLayout()
        self.branch = QComboBox()
        self.branch.addItem('Near-zero Dip · seçilen bileşen', 'isolated')
        self.branch.addItem('Original · aynı ham bölge', 'original')
        self.branch.setAccessibleName('Tanılama görünüm dalı')
        row.addWidget(self.branch, 2)
        self.reference = QComboBox()
        self.reference.addItem('Reference: görünümün kendi P98 değeri', 'independent')
        self.reference.addItem('Reference: ortak Original P98', 'shared')
        self.reference.setAccessibleName('Tanılama genlik referansı')
        row.addWidget(self.reference, 2)
        self.gain = QDoubleSpinBox()
        self.gain.setRange(FIXED_MIN, FIXED_MAX)
        self.gain.setDecimals(2)
        self.gain.setValue(1)
        self.gain.setPrefix('Display Gain × ')
        row.addWidget(self.gain)
        layout.addLayout(row)
        row = QHBoxLayout()
        self.mode = QComboBox()
        self.result_actions = row
        for title, key in (('Density', 'density'), ('Wiggle', 'wiggle'), ('Wiggle Fill', 'wtva')):
            self.mode.addItem(title, key)
        row.addWidget(self.mode)
        fit = QPushButton('Alanı doldur')
        row.addWidget(fit)
        close = QPushButton('Tanılamayı kapat')
        close.clicked.connect(self.view.close)
        row.addWidget(close)
        layout.addLayout(row)
        self.wave = Waveform()
        self.wave.center_dc = False
        self.wave.set_mode('density')
        self.map = SemblanceMap()
        self.canvases = QStackedWidget()
        self.canvases.addWidget(self.wave)
        self.canvases.addWidget(self.map)
        layout.addWidget(self.canvases, 1)
        fit.clicked.connect(self._fit_result)
        self.view_status = QLabel('')
        self.view_status.setWordWrap(True)
        layout.addWidget(self.view_status)
        self.wave.cursor.connect(self.view_status.setText)
        self.map.hovered.connect(self.view_status.setText)
        self.map.cell_picked.connect(self.inspect_cell)
        self.branch.currentIndexChanged.connect(self._draw_result)
        self.reference.currentIndexChanged.connect(self._draw_result)
        self.gain.valueChanged.connect(self._gain_changed)
        self.mode.currentIndexChanged.connect(lambda: self.wave.set_mode(self.mode.currentData()))
        self.header_apply = QPushButton('Hesapla', owner.context_close.parentWidget())
        self.header_apply.setMaximumWidth(80)
        self.header_apply.setAccessibleName('Frequency Slope Amplitude seçimini hesapla')
        self.header_apply.setToolTip('Üç alt sekmedeki taslağı birlikte hesapla; kaydırmada yerinde kalır.')
        owner.context_close.parentWidget().layout().insertWidget(
            owner.context_close.parentWidget().layout().count()-1, self.header_apply)
        self.header_apply.clicked.connect(self.analyze)
        owner.context_stack.currentChanged.connect(self._header_visibility)
        self.method.currentIndexChanged.connect(self._method_changed)
        self._method_changed()
        self._availability()

    def _spin(self, page, title, minimum, maximum, value, *, integer=False, decimals=2):
        label = QLabel(title)
        page.addWidget(label)
        spin = QSpinBox() if integer else QDoubleSpinBox()
        if not integer:
            spin.setDecimals(decimals)
        spin.setRange(minimum, maximum)
        spin.setValue(value)
        spin.setAccessibleName(title)
        spin.valueChanged.connect(self._draft_changed)
        spin.parameter_label = label
        page.addWidget(spin)
        return spin

    def _availability(self):
        available = self.source is not None
        for widget in (self.draw, self.full, self.visible, self.first, self.last, self.start, self.end,
                       self.slope, self.taper, self.fmin, self.fmax, self.aperture, self.time_gate, self.rms_floor, self.time_step):
            widget.setEnabled(available)
        self.apply.setEnabled(available and self._job is None)
        self.header_apply.setEnabled(self.apply.isEnabled())
        self.cancel.setEnabled(self._job is not None)
        self.open_view.setEnabled(self.result is not None)
        self.selection_controls.setEnabled(available)
        self.bounds_toggle.setEnabled(available)
        if hasattr(self.owner, 'image_export'):
            self.owner.image_export.refresh()

    def _draft_changed(self, *_):
        if self._updating:
            return
        self._generation += 1
        if self._cancel:
            self._cancel.set()
        self.result = None
        self.wave.set_message('Ayarlar değişti; yatay bileşeni yeniden hesaplayın.')
        self.map.clear()
        self.caption.setText('Sonuç güncel değil · yeniden hesaplama gerekli')
        self.feedback.setText('Taslak değişti; hesaplama düğmesiyle yeni sonucu üretin.')
        self._availability()

    def _method_changed(self, *_):
        method = self.method.currentData()
        semblance = method == 'semblance'
        selection = method == 'fsa'
        if method != self._last_method:
            self._method_slopes[self._last_method] = self.slope.value()
            self._method_references[self._last_method] = self.reference.currentData()
            with QSignalBlocker(self.slope):
                self.slope.setValue(self._method_slopes[method])
            self._last_method = method
        for controls, visible in (((self.taper, self.fmin, self.fmax), method == 'fk'),
                                  ((self.slope,), not selection),
                                  ((self.aperture, self.time_gate, self.rms_floor, self.time_step), semblance)):
            for spin in controls:
                spin.setVisible(visible)
                spin.parameter_label.setVisible(visible)
        self.selection_controls.setVisible(selection)
        self.bounds_toggle.setVisible(selection)
        self._bounds_visibility()
        with QSignalBlocker(self.branch):
            self.branch.clear()
            self.branch.addItem('Local Semblance · S 0–1' if semblance else 'Selected · genlik seçimi' if selection else 'Near-zero Dip · seçilen bileşen',
                                'semblance' if semblance else 'isolated')
            if selection:
                self.branch.addItem('Frequency / Slope · genlik seçimi öncesi', 'component')
            self.branch.addItem('Original · aynı ham bölge', 'original')
        with QSignalBlocker(self.reference):
            self.reference.clear()
            self.reference.addItem('Reference: görünümün kendi P98 değeri', 'independent')
            self.reference.addItem('Reference: ortak Original P98', 'shared')
            if selection:
                self.reference.addItem('Reference: ortak Frequency / Slope P98', 'component')
            self.reference.setCurrentIndex(max(0, self.reference.findData(self._method_references[method])))
        self.apply.setText('Koherens haritasını hesapla' if semblance else 'Seçimi hesapla' if selection else 'Yatay bileşeni hesapla')
        self._draft_changed()
        self._header_visibility()

    def _header_visibility(self, *_):
        self.header_apply.setVisible(self.method.currentData() == 'fsa' and
                                     self.owner.context_stack.currentWidget() is self.page)

    def _bounds_visibility(self, *_):
        visible = self.method.currentData() != 'fsa' or self.bounds_toggle.isChecked()
        for spin in (self.first, self.last, self.start, self.end):
            spin.setVisible(visible)
            spin.parameter_label.setVisible(visible)

    def set_source(self, preview):
        self._draft_changed()
        self.source = preview
        if preview is None:
            self.source_label.setText('Önce bir atış yükleyin.')
            self.feedback.setText('Yeni kayıt bekleniyor; önceki sonuç temizlendi.')
        else:
            self._updating = True
            for spin in (self.first, self.last):
                spin.setMaximum(max(1, len(preview.samples)))
            timed = [t.dt for t in preview.traces if t.timing_known and t.dt > 0]
            if timed:
                nyquist = .5/max(timed)
                self.fmin.setValue(min(5., nyquist*.1))
                self.fmax.setValue(min(120., nyquist*.8))
            self._updating = False
            record = self.owner.selected
            if record is not None:
                from pathlib import Path
                name = f'FFID {record.ffid} · {Path(record.path).name}'
                self.view.setWindowTitle('Çizgisel Gürültü Kontrol · '+name+' · Deneme')
            else:
                name = 'Yüklenmiş kayıt'
            self.source_label.setText(f'{name}\n{len(preview.samples)} yüklenmiş iz / {preview.total_traces} · ham örnekler')
            self.select_full(publish=False)
        self._availability()

    def _set_region(self, region, *, publish=True):
        self._updating = True
        self.first.setValue(region.trace_start+1)
        self.last.setValue(region.trace_stop)
        self.start.setValue(region.time_start*1000)
        self.end.setValue(region.time_end*1000)
        self._updating = False
        self._synced_bounds = self._bounds_values()
        self._draft_changed()
        if publish and self.source is self.owner.waveform.preview:
            self.owner.area_selection.publish(region, 'linear')

    def sync_region(self, region):
        if region is not None and self.source is self.owner.waveform.preview:
            self._set_region(region, publish=False)
        elif region is None and self.source is not None:
            self.select_full(publish=False)

    def _bounds_values(self):
        return tuple(spin.value() for spin in (self.start,self.end,self.first,self.last))

    def publish_edited_bounds(self):
        if self._bounds_values() != getattr(self,'_synced_bounds',None):
            self.publish_bounds()

    def publish_bounds(self):
        if self._updating or self.source is not self.owner.waveform.preview or self.source is None:
            return
        try:
            self.owner.area_selection.publish(RegionSelection(self.start.value()/1000, self.end.value()/1000,
                                                self.first.value()-1, self.last.value()), 'linear')
        except ValueError as error:
            self.feedback.setText(str(error))

    def select_full(self, _checked=False, *, publish=True):
        if self.source is None:
            return
        bounds = [(t.t0, t.t0+len(v)*t.dt) for t, v in zip(self.source.traces, self.source.samples)
                  if t.timing_known and len(v)]
        if bounds:
            self._set_region(RegionSelection(max(x[0] for x in bounds), min(x[1] for x in bounds),
                                             0, len(self.source.samples)), publish=publish)

    def select_visible(self):
        if self.source is None:
            return
        import math
        w = self.owner.waveform
        self._set_region(RegionSelection(*w.window, max(0, math.floor(w.trace_window[0])),
                                        min(len(self.source.samples), math.ceil(w.trace_window[1]))))

    def cancel_analysis(self):
        if self._cancel:
            self._generation += 1
            self._cancel.set()
            self.feedback.setText('Analiz iptal ediliyor…')

    def analyze(self):
        if self.source is None or self._job is not None:
            return
        region = RegionSelection(self.start.value()/1000, self.end.value()/1000,
                                 self.first.value()-1, self.last.value())
        semblance = self.method.currentData() == 'semblance'
        if semblance:
            parameters = SemblanceParameters(self.aperture.value(), self.time_gate.value(),
                                             self.slope.value(), self.rms_floor.value(), self.time_step.value())
            function = local_semblance
        elif self.method.currentData() == 'fsa':
            parameters = self.selection_controls.parameters()
            function = select_frequency_slope_amplitude
        else:
            parameters = LinearNoiseParameters(self.slope.value(), self.taper.value(), self.fmin.value(), self.fmax.value())
            function = isolate_near_zero
        source, generation = self.source, self._generation
        self._cancel = cancel = Event()
        self.owner._token += 1
        token = self.owner._token
        self._job = (token, generation, source)
        self.result = None
        self.map.clear('Local Semblance hesaplanıyor…')
        self.wave.set_message('F–K tanılaması hesaplanıyor…')
        self.caption.setText('Hesaplanıyor · sonuç henüz hazır değil')
        self.feedback.setText('Ham örneklerden Local Semblance hesaplanıyor…' if semblance else 'Ham örneklerden F–K hesaplanıyor…')
        self._availability()
        self.owner._submit(token, lambda: function(source, region, parameters, cancel),
                           self._receive, cancel)

    @Slot(object)
    def _receive(self, payload):
        token, result, error = payload
        job = self._job
        if job is None or token != job[0]:
            return
        self._job = None
        self._cancel = None
        if self.owner._closing:
            return
        if job[1] != self._generation or job[2] is not self.source or self.owner.waveform.preview is not self.source:
            self.feedback.setText('İşlem iptal edildi veya kaynak/ayar değişti; eski sonuç gösterilmedi.')
        elif error:
            self.feedback.setText('Analiz yapılamadı: '+error)
            self.wave.set_message('Analiz yapılamadı. Parametre alanındaki açıklamayı inceleyin.')
            self.caption.setText('Analiz yapılamadı · geçerli sonuç yok')
            self.map.clear('Analiz yapılamadı; parametre alanını inceleyin.')
        else:
            self.result = result
            m = result.metadata
            if isinstance(result, SemblanceResult):
                summary = (f"{m['valid_cell_count']} geçerli S hücresi · "
                           f"etkin pencere {m['time_window_samples']} örnek / {m['effective_time_window_ms']:g} ms\n"
                           f"RMS tabanı {m['rms_floor_decode']:.4g} decode · "
                           'Sabit 0–1 renk ölçeği; gri hücreler tanımsız.\n')
                self.map.set_result(result)
            elif isinstance(result, SelectionResult):
                summary = (f"{m['trace_count']} iz × {m['samples_per_trace']} örnek · Frequency / Slope / Amplitude\n")
                if m['parameters']['amplitude_mode'] == 'range':
                    summary += (f"RMS: {m['rms_min_decode']:.4g}–{m['rms_max_decode']:.4g} decode · "
                                f"Window {m['effective_rms_window_ms']:g} ms\n"
                                f"Tam geçiş: {m['full_pass_cells']} · geçiş: {m['transition_cells']} · "
                                f"dışarıda: {m['rejected_cells']} · tanımsız: {m['unavailable_cells']}\n")
            else:
                ratio = m['selected_component_energy_ratio_to_tapered_input']
                summary = (f"{m['trace_count']} iz × {m['samples_per_trace']} örnek · "
                           +(f'Seçilen bileşen enerji oranı: %{100*ratio:.3g}' if ratio is not None else 'Girdi enerjisi sıfır.')+'\n')
            self.feedback.setText(summary+'\n'.join(m['warnings']))
            self.feedback.setToolTip(json.dumps(m, ensure_ascii=False, indent=2))
            with QSignalBlocker(self.branch):
                self.branch.setCurrentIndex(0)
            self._draw_result()
            self.wave.reset_view()
            self.view.show_tool()
        self._availability()

    def _draw_result(self, *_):
        if self.result is None:
            return
        map_visible = isinstance(self.result, SemblanceResult) and self.branch.currentData() == 'semblance'
        self.reference.setEnabled(not map_visible)
        self.gain.setEnabled(not map_visible)
        self.mode.setEnabled(not map_visible)
        if map_visible:
            self.canvases.setCurrentWidget(self.map)
            self._update_caption()
            return
        self.canvases.setCurrentWidget(self.wave)
        preview = (self.result.isolated if self.branch.currentData() == 'isolated' else
                   self.result.component if self.branch.currentData() == 'component' else self.result.original)
        same_grid = self.wave.preview is not None
        window, trace_window = self.wave.window, self.wave.trace_window
        self.wave.set_scale_override(None)
        self.wave.set_preview(preview)
        if self.reference.currentData() == 'shared':
            # P98 is display-only; the raw samples and f-k estimate are unchanged.
            import numpy as np
            raw = np.concatenate(self.result.original.samples)
            raw = raw[np.isfinite(raw)]
            scale = float(np.percentile(np.abs(raw), 98)) if raw.size else 0.
            if scale > 0:
                self.wave.set_scale_override(scale, {'source': 'original_roi_p98_diagnostic'})
        elif self.reference.currentData() == 'component' and isinstance(self.result, SelectionResult):
            scale = self.result.metadata['component_reference_p98_decode']
            if scale is not None:
                self.wave.set_scale_override(scale, {'source': 'frequency_slope_pre_amplitude_p98'})
        if same_grid:
            self.wave.set_view(window, trace_window)
        else:
            self.wave.reset_view()
        self._update_caption()
        self.wave.update()

    def _gain_changed(self, factor):
        self.wave.set_gain(factor)
        if self.result is not None:
            self._update_caption()

    def _update_caption(self):
        m = self.result.metadata
        p = m['parameters']
        if isinstance(self.result, SelectionResult):
            amplitude = (f"RMS {p['rms_min']:g}–{p['rms_max']:g} "
                         +('% of F/S P98' if p['amplitude_reference'] == 'percent' else 'decode')
                         +f" · Window {m['effective_rms_window_ms']:g} ms" if p['amplitude_mode'] == 'range' else 'Amplitude Off')
            self.caption.setText(f"{self.branch.currentText()} · Frequency {p['frequency_mode']} · "
                                 f"Slope {p['slope_min_ms_per_trace']:g}…{p['slope_max_ms_per_trace']:g} ms/trace\n"
                                 +amplitude+' · '+self.reference.currentText()+f' · Display Gain ×{self.gain.value():g} · yalnız tanılama')
            return
        if isinstance(self.result, SemblanceResult):
            self.caption.setText(f"{self.branch.currentText()} · Aperture {p['channel_aperture']} · "
                                 f"Window {m['effective_time_window_ms']:g} ms · Step {m['effective_time_step_ms']:g} ms · ±{p['slope_tolerance_ms_per_trace']:g} ms/trace\n"
                                 'S: boyutsuz koherens, gürültü olasılığı değil · periyot aranmıyor · '
                                 +('sabit 0–1 renk ölçeği; gri: hesaplanamadı' if self.branch.currentData() == 'semblance'
                                   else self.reference.currentText()+f' · Display Gain ×{self.gain.value():g}'))
            return
        self.caption.setText(f"{self.branch.currentText()} · ±{p['slope_tolerance_ms_per_trace']:g} ms/trace · "
                             f"{p['frequency_min_hz']:g}–{p['frequency_max_hz']:g} Hz\n"
                             'Tanılama · otomatik gürültü etiketi yok · kanal sırası, fiziksel hız değil · '
                             +self.reference.currentText()+f' · Display Gain ×{self.gain.value():g}')

    def _fit_result(self):
        if self.canvases.currentWidget() is self.map:
            self.map.reset_view()
        else:
            self.wave.reset_view()

    def inspect_cell(self, i, k):
        if not isinstance(self.result, SemblanceResult):
            return
        import numpy as np
        r = self.result
        if not np.isfinite(r.semblance[i, k]):
            self.view_status.setText(REASONS[int(r.reason[i, k])])
            return
        self.branch.setCurrentIndex(1)
        trace = r.original.traces[i]
        time = trace.t0+int(r.sample_indices[k])*trace.dt
        duration = max(.15, r.metadata['effective_time_window_ms']/1000*4)
        half = r.metadata['parameters']['channel_aperture']
        self.wave.set_view((time-duration/2, time+duration/2),
                           (max(0, i-half), min(len(r.original.samples), i+half+1)))
        self.wave.set_selected_trace(i)
        self.view_status.setText(f'S={r.semblance[i,k]:.4f} · p={r.best_slope[i,k]:+.3g} ms/trace · '
                                 f'{Waveform.station_label(trace)} · {time*1000:.3f} ms · ham bölge')

    def show_result(self):
        if self.result is not None:
            self.view.show_tool()

    def show_help(self):
        from PySide6.QtWidgets import QMessageBox
        text = (
            'Near-zero Dip Pass\n\n'
            'Slope Tolerance: |dt/d(trace index)| ≤ sınır olan bileşenleri geçirir. Birim ms/trace; m/s değildir. '
            '0 yalnız k=0 bileşenini seçer ve kanal ayrıntısını kaybettirir.\n\n'
            'Slope Taper: tam geçirme sınırının dışında, sınır × (1 + Taper/100) değerine kadar kosinüs geçişi. '
            'Frequency Min/Max: Hz bandı; uçlarda bandın %10 genişliğinde kosinüs geçişi. '
            'Girdi kenarlarının %10 toplam bölümüne Tukey taper uygulanır; uçlardaki genlik azalır.\n\n'
            'Display Gain: yalnız tanılama çizimini büyütür. Kendi P98 referansı zayıf bileşeni görünür kılar; '
            'Original ile mutlak genlik karşılaştırması için ortak Original P98 seçin.\n\n'
            'Küresel f-k bileşeni kanallara yayabilir; özellikle k=0 kanal konumunu göstermez. '
            'Dar kanal/zaman aralığı seçerek tekrar deneyin. Küçük seçim eğim çözünürlüğünü düşürür. '
            'Yatay yansımalar da geçer. Bu sonuç gürültü olasılığı veya cihaz arızası ölçümü değildir.\n\n'
            'Yalnız yüklenmiş ham örnekler kullanılır. Ana Filter/Gain, spektrum ve stack değişmez. '
            'Karışık dt/t0/hat/kanal seti ve eksik örnekler reddedilir; sıfır izler yerinde korunur.\n\n'
            'Yöntem kaynağı: Colorado School of Mines / Seismic Unix, sudipfilt.c, eğim=Δt/Δx; '
            'bu denemede x fiziksel mesafe yerine açıkça iz indisidir. SciPy rfft2/irfft2, float64.'
        )
        if self.method.currentData() == 'semblance':
            text = (
                'Local Semblance · deneme\n\n'
                'S = Σt(Σi yᵢ)² / [N ΣtΣi yᵢ²]. yᵢ: seçili eğim boyunca hizalanmış, pencere içi ortalaması çıkarılmış ham dalga biçimi. '
                'S 0–1 arasındadır. Eş fazlı ve eş genlikli aynı dalga biçimleri S=1 verir. '
                'Aynı katsayıyla bütün izleri büyütmek S değerini değiştirmez; izler arası genlik farkı ve polarite tersliği etkiler.\n\n'
                'Channel Aperture: yerel komşu iz sayısı, tek sayı. Time Window: zaman kapısı, dt ızgarasında en az 3 örnekli tek sayıya yukarı yuvarlanır. '
                'Time Step: haritadaki zaman merkezlerinin adımı, dt katına yukarı yuvarlanır. Büyük adım kısa olayları kaçırabilir. '
                'Hesap tam ham örneklerden yapılır; harita adımı veri decimation değildir. Büyük pencereler konumu bulanıklaştırır.\n\n'
                'Slope Tolerance: sıfırsa yalnız yatay; pozitifse 0, ±tolerans/2, ±tolerans olmak üzere beş eğim taranır ve maksimum S gösterilir. '
                'Birim ms/trace; m/s değildir. Fractional gecikmeler lineer interpolasyonla hizalanır; bant genişliği/genlik etkisi vardır.\n\n'
                'Minimum RMS: ROI genelinde ortalaması çıkarılmış geçerli örneklerin P98 değerinin yüzdesidir. Fiziksel gürültü tabanı veya SNR değildir. '
                'Yerel RMS bu tabanın altında kalırsa S tanımsız gösterilir. Eksik örnek, sıfır iz ve eksik tam pencere gri kalır; hücreler sıkıştırılmaz.\n\n'
                'Sabit DC yuvarlama artıklarına karşı ayrıca 32 × float64 epsilon × yerel tepe sayısal RMS alt sınırı uygulanır. Bu fiziksel gürültü seviyesi değildir.\n\n'
                'Sabit 0–1 renk ölçeği. Display Gain haritaya uygulanmaz, yalnız Original görünümündedir. '
                'Geçerli hücreye tıklayınca ham bölge açılır. Yatay yansımalar da yüksek S verir; otomatik gürültü etiketi, tekrar periyodu, eleme veya temizleme yoktur. '
                'Bağımsız gürültüde yaklaşık 1/N davranışı özel varsayımlara bağlıdır; çoklu eğim maksimumuna evrensel eşik olarak uygulanamaz.\n\n'
                'Kaynak: Neidell & Taner, Geophysics 36(3), 482–497 (1971), DOI 10.1190/1.1440186; yalnız özet incelendi. '
                'Açık semblance denklemi Stanford SEP65, leo/node2.html üzerinden incelendi. '
                'Bu araç sıfıra yakın ordinal eğimler için ayrı QC uyarlamasıdır; fiziksel kaynak konumlandırma değildir.'
            )
        if self.method.currentData() == 'fsa':
            text = (
                'Frequency / Slope / Amplitude · deneme\n\n'
                '1. Frequency: Off / Low-pass / High-pass / Band-pass. Low ve High, tam geçirme (H=1) sınırlarıdır; '
                'Frequency Taper bandın dışındaki kosinüs geçiş genişliğidir. Band-pass: Low−Taper ≥ 0 ve High+Taper ≤ Nyquist. '
                'Off frekans maskesini atlar; ortak FFT ön hazırlığında iz ortalaması/DC ve kenar taper yine uygulanır.\n\n'
                '2. Slope Min / Max: işaretli eğim aralığı, ms/trace. Pozitif değer iz sırası arttıkça varış zamanının artmasıdır. '
                'Slope Taper bu aralığın dışındaki kosinüs geçiş genişliğidir. Min=Max=0 ve Taper=0 yalnız k=0 bileşenini bırakır. '
                'Fiziksel mesafe, hız veya 3D geometri varsayılmaz; küresel f-k kanallar arasında enerji yayabilir.\n\n'
                'DC ve zamansal/uzaysal Nyquist hücreleri geçirilmez; bu sınır hücrelerinde işaretli eğim yönü belirsizdir.\n\n'
                '3. Amplitude: Off veya RMS Range. RMS, Frequency/Slope çıktısının native örnekleri üzerinde '
                'her iz için merkezli zaman penceresinde sqrt(mean(y²)) olarak ölçülür. Display Gain / AGC girdi değildir. '
                'RMS Reference: Decode Units veya genlik seçimi öncesindeki Frequency/Slope bileşeninin ortak P98 yüzdesi. '
                'Bu referans bir kez belirlenir; genlik elemesinden sonra yeniden hesaplanmaz.\n\n'
                'RMS Max ve üzeri sıfır ağırlık alır. RMS Min pozitifse altındaki bölgeler de dışarıda kalır; Min=0 alt sınırı kapatır. '
                'Amplitude Taper, Min–Max genişliğinin yüzdesidir (0–50): üst geçiş Max−genişlikten Max değerine kadar içeridedir; '
                'Min>0 ise alt geçiş Min değerinden Min+genişlik değerine kadardır. Bu örnek başına clipping değildir. '
                'Window Length sonraki tek native örnek sayısına yukarı yuvarlanır, minimum 3 örnektir. Eksik RMS kenarları ve ham kaynakta tamamen sıfır izler gri kalır.\n\n'
                'Selected / Frequency-Slope / Original dallarını aynı ortak referansla karşılaştırın. Kendi P98 referansı şekli büyütür, '
                'genlik seçiminin etkisini görsel olarak örtebilir. Display Gain yalnız çizimi değiştirir.\n\n'
                'Genlik kapısı doğrusal değildir; zaman/kanal değişimi yeni frekans/eğim içeriği oluşturabilir. '
                'Aynı zaman/frekans/eğimde üst üste gelen güçlü ve zayıf olayları kesin ayırmaz; gürültü etiketi veya temizleme başarısı değildir. '
                'Kaynak dosya, ana Filter/Gain/PSD ve stack değişmez.\n\n'
                'Yöntem temeli: Colorado School of Mines / Seismic Unix sudipfilt.c; NumPy/SciPy float64 Fourier dönüşümleri. '
                'Yerel RMS kapısı bu uygulamanın ayrı, sürümlü tanılama seçimidir.'
            )
        box = getattr(self, '_help', None)
        if box is None:
            box = self._help = QMessageBox(self.owner)
            box.setWindowTitle('Çizgisel Gürültü Kontrol · i Bilgi')
            box.setModal(False)
        box.setText(text)
        box.show()
        box.raise_()
