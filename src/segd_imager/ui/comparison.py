"""Synchronized display branches sharing one immutable decoded preview.

Raw/DC owns the optional common decoded-amplitude reference.
There is no extra file read, trace interpolation, processing or mask mutation.
"""
from __future__ import annotations

import math
from PySide6.QtCore import QEvent, QSignalBlocker, Qt
from PySide6.QtWidgets import QWidget, QStackedWidget, QVBoxLayout, QHBoxLayout, QLabel, QTabBar, QSizePolicy

from segd_imager.ui.waveform import Waveform


class ShotComparison(QWidget):
    def __init__(self, waveform, parent=None):
        super().__init__(parent)
        self.waveform = waveform
        self.raw_waveform = Waveform(cache_bytes=64 * 1024 * 1024)
        self.enabled = False
        self.amplitude_mode = 'shared'
        self.purpose = 'raw_processed'
        self.single_trace_pitch = None
        self._syncing_display = False
        self._syncing_view = False
        self.stack = QStackedWidget(self)
        self.raw_panel, self.raw_title, self.raw_caption, self.raw_cursor = self._panel(self.raw_waveform)
        self.band_panel, self.band_title, self.band_caption, self.band_cursor = self._panel(self.waveform)
        self.stack.addWidget(self.band_panel)
        self.stack.addWidget(self.raw_panel)
        self.tab_header = QWidget(self)
        header = QHBoxLayout(self.tab_header)
        header.setContentsMargins(0, 0, 12, 0)
        header.setSpacing(12)
        self.tabs = QTabBar()
        self.tabs.setAccessibleName('Ham ve işlenmiş atış görünümleri')
        self.tabs.setExpanding(False)
        self.tabs.setDrawBase(False)
        self.tabs.setStyleSheet('QTabBar::tab { padding: 5px 14px; min-width: 54px; font-weight: 600; } '
                                'QTabBar::tab:selected { border-bottom: 2px solid #267fb4; }')
        self.tabs.addTab('Filtreli')
        self.tabs.addTab('Ham')
        self.tabs.setTabToolTip(0, 'Uygulanan Filter ve Gain ayarları')
        self.tab_description = QLabel()
        self.tab_description.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.tab_description.setStyleSheet('font-weight: 600; color: #253649;')
        hint = QLabel('Tab ile geçiş')
        hint.setStyleSheet('color: #13598f;')
        header.addWidget(self.tabs)
        header.addWidget(self.tab_description, 1)
        header.addWidget(hint)
        self.tab_header.hide()
        self.tabs.currentChanged.connect(self._change_tab)
        for widget in (self, self.tabs, waveform, self.raw_waveform):
            widget.installEventFilter(self)
        self.setMinimumSize(320, 220)
        waveform.viewport_changed.connect(lambda:self._sync_view(waveform,self.raw_waveform))
        self.raw_waveform.viewport_changed.connect(lambda:self._sync_view(self.raw_waveform,waveform))
        waveform.trace_selected.connect(self.raw_waveform.set_selected_trace)
        self.raw_waveform.trace_selected.connect(waveform.set_selected_trace)
        waveform.region_changed.connect(self._sync_region)
        self.raw_waveform.region_changed.connect(self._region_from_raw)
        for panel in (waveform, self.raw_waveform):
            panel.sample_hovered.connect(self._read_cursor)
            panel.sample_picked.connect(self._pin_cursor)
        waveform.display_changed.connect(self.sync_display)
        self.raw_waveform.display_changed.connect(self.sync_display)
        self.refresh_captions()

    @property
    def active_tab(self):
        if self.enabled:
            return 'raw' if self.stack.currentWidget() is self.raw_panel else 'processed'
        return None

    @property
    def active_waveform(self):
        return self.raw_waveform if self.active_tab == 'raw' else self.waveform

    def eventFilter(self, watched, event):
        if (self.enabled and event.type() == QEvent.Type.KeyPress and event.key() == Qt.Key.Key_Tab
                and event.modifiers() == Qt.KeyboardModifier.NoModifier):
            if not event.isAutoRepeat():
                self.tabs.setCurrentIndex(1 - self.tabs.currentIndex())
            event.accept()
            return True
        return super().eventFilter(watched, event)

    def _change_tab(self, index):
        if not self.enabled:
            return
        # Both canvases retain their frames. No reload or DSP on tab changes.
        self.stack.setCurrentIndex(index)
        self._update_tab_description()
        self._read_cursor(None)
        self.active_waveform.setFocus(Qt.FocusReason.OtherFocusReason)

    def _update_tab_description(self):
        text = self.raw_title.text() if self.active_tab == 'raw' else self.band_title.text()
        self.tab_description.setText(text)
        self.tab_description.setToolTip(text)

    @staticmethod
    def _panel(wave):
        panel=QWidget()
        layout=QVBoxLayout(panel)
        layout.setContentsMargins(0,0,0,0)
        layout.setSpacing(1)
        title=QLabel();title.setFixedHeight(20)
        title.setStyleSheet('font-weight: 600; color: #253649; padding-left: 8px;')
        caption=QLabel();caption.setFixedHeight(20)
        caption.setStyleSheet('font-size: 9pt; color: #52718a; padding-left: 8px;')
        cursor=QLabel();cursor.setFixedHeight(20)
        cursor.setStyleSheet('font-size: 9pt; color: #13598f; padding-left: 8px;')
        cursor.hide()
        layout.addWidget(title);layout.addWidget(caption);layout.addWidget(cursor);layout.addWidget(wave,1)
        return panel,title,caption,cursor

    def set_preview(self, preview, *, active=None, raw=None, gain=None):
        self._syncing_display=True
        try:
            self._copy_raw_parameters()
            self.raw_waveform.set_preview(preview, native=raw)
            self.waveform.set_preview(preview, native=active, gain=gain)
        finally:
            self._syncing_display=False
        self._sync_view(self.waveform,self.raw_waveform)
        self.sync_display()
        self._update_layout()
        self._read_cursor(None)

    @property
    def left_center_dc(self):
        return (not self.enabled or self.purpose == 'filter_only') and self.waveform.center_dc

    @property
    def needs_independent_scale(self):
        return self.waveform.gain_active or self.waveform.per_trace

    def _copy_raw_parameters(self):
        source,target=self.waveform,self.raw_waveform
        filter_only = not self.enabled or self.purpose == 'filter_only'
        values=dict(center_dc=self.left_center_dc,reference_locked=filter_only and source.reference_locked,
                    reference_context=source.reference_context,per_trace=False,
                    mode=source.mode,gain=source.gain if filter_only and not source.gain_active else 1.,
                    clip=source.clip,band_enabled=False)
        changed=any(getattr(target,k)!=v for k,v in values.items())
        if target.reference_locked!=source.reference_locked:
            target.reference_scale=target.reference_signature=target.reference_source=None
            target.reference_page=None
        for key,value in values.items():setattr(target,key,value)
        return changed

    def sync_display(self):
        if self._syncing_display:return
        self._syncing_display=True
        try:
            source,raw=self.waveform,self.raw_waveform
            changed=self._copy_raw_parameters()
            if source.preview is None:
                if raw.preview is not None:raw.set_message(source.message)
                source.set_scale_override(None)
            else:
                if raw.preview is not source.preview:
                    raw.set_preview(source.preview)
                elif changed:
                    raw._refresh_scale()
                if self.enabled and self.amplitude_mode=='shared' and raw.native_scale_usable:
                    source.set_scale_override(raw.native_scale,dict(
                        owner='raw_DC' if raw.center_dc else 'raw',
                        record_uid=raw.reference_source or raw.preview.record_uid,
                        context=raw.reference_context,
                        scope=raw.display_status.get('amplitude_scope'),
                        reference_page=raw.reference_page,
                        statistic='raw_preview_P98_after_selected_DC',
                        unit='uncalibrated_decode'))
                else:
                    source.set_scale_override(None)
            raw.update()
            self.refresh_captions()
        finally:
            self._syncing_display=False

    def _sync_view(self, source, target):
        if self._syncing_view or not source.preview or not target.preview:return
        if source.preview.record_uid!=target.preview.record_uid:return
        self._syncing_view=True
        try:
            if source.window!=target.window or source.trace_window!=target.trace_window:
                target.set_view(source.window,source.trace_window)
        finally:
            self._syncing_view=False

    def _sync_region(self, region):
        if self.enabled and self.waveform.preview is self.raw_waveform.preview:
            self.raw_waveform.set_region(region)

    def _region_from_raw(self, region):
        if (self.enabled and self.raw_waveform.preview is self.waveform.preview
                and self.waveform.region != region):
            self.waveform.set_region(region)

    def set_region_mode(self, enabled, *, tilt=False):
        self.waveform.set_region_mode(enabled, tilt=tilt)
        self.raw_waveform.set_region_mode(self.enabled and enabled, tilt=tilt)

    def _pin_cursor(self, hit):
        if not self.enabled:
            return
        for wave in (self.waveform, self.raw_waveform):
            wave.inspection_sample = hit
            wave.update()
        self._read_cursor(hit)

    def _read_cursor(self, hit):
        preview = self.waveform.preview
        if not self.enabled:
            return
        if hit is None:
            hit = self.waveform.inspection_sample
        if hit is None or preview is None or preview is not self.raw_waveform.preview:
            self.raw_cursor.setText('Grafikte bir örneğe gelin')
            self.band_cursor.setText('Örnek işareti için tıklayın')
            return
        j, k = hit
        trace = preview.traces[j]
        station = (f'Station {self.waveform.station_label(trace)}' if trace.receiver_station is not None
                   else f'İz {trace.number}')
        coordinate = f'{station} · {(trace.t0 + k * trace.dt) * 1000:.3f} ms'
        value = self.waveform.display_samples[j][k]
        shown = f'{value:.5g}' if math.isfinite(value) else 'yok / uygulanamadı'
        self.raw_cursor.setText(f'{coordinate} · Ham {preview.samples[j][k]:.5g}')
        self.band_cursor.setText(f'{coordinate} · Gain öncesi {shown}')

    def set_enabled(self, enabled):
        if enabled and self.amplitude_mode=='shared' and self.needs_independent_scale:
            raise ValueError('Ortak genlik karşılaştırması için dengeleme/zaman eğrisini kapatın veya ayrı şekil ölçeği seçin.')
        self.enabled=bool(enabled)
        with QSignalBlocker(self.tabs):
            self.tabs.setCurrentIndex(0)
        self.stack.setCurrentIndex(0)
        self.tab_header.setVisible(self.enabled)
        self.raw_title.setVisible(not self.enabled)
        self.band_title.setVisible(not self.enabled)
        self.raw_waveform.set_region_mode(self.enabled and self.waveform.region_mode,
                                          tilt=self.waveform.region_tilt_mode)
        self.raw_cursor.setVisible(self.enabled)
        self.band_cursor.setVisible(self.enabled)
        self._sync_region(self.waveform.region)
        self._read_cursor(None)
        if not self.enabled:
            self.waveform.inspection_sample = self.raw_waveform.inspection_sample = None
        self._update_layout()
        self.sync_display()

    def set_amplitude_mode(self, mode):
        if mode not in ('shared','independent'):raise ValueError('Unknown comparison amplitude mode')
        if mode=='shared' and self.enabled and self.needs_independent_scale:
            raise ValueError('Dengeleme/zaman eğrisi/AGC açıkken ortak genlik karşılaştırması kullanılamaz.')
        self.amplitude_mode=mode
        self.sync_display()

    def reset_reference(self):
        self._syncing_display=True
        try:
            self.raw_waveform.reset_reference()
            self.waveform.reset_reference()
        finally:
            self._syncing_display=False
        self.sync_display()

    def set_single_trace_pitch(self, pixels):
        if pixels not in (None,8.,12.,18.):raise ValueError('Unknown single-view trace pitch')
        self.single_trace_pitch=pixels
        self._update_layout()

    def _update_layout(self):
        width = self.width()
        top = 0
        if self.enabled:
            top = self.tab_header.sizeHint().height()
            self.tab_header.setGeometry(0, 0, width, top)
        elif self.single_trace_pitch is not None and self.waveform.preview:
            # Use the loaded page so horizontal zoom keeps the frame fixed.
            desired = round(len(self.waveform.preview.samples) * self.single_trace_pitch + 84)
            width = min(width, max(320, desired))
        self.stack.setGeometry((self.width()-width)//2, top, width, self.height()-top)

    def resizeEvent(self, event):
        self._update_layout()
        super().resizeEvent(event)

    def refresh_captions(self):
        raw,right=self.raw_waveform,self.waveform
        raw_description = 'Filter, DC Removal ve Gain kapalı'
        if self.purpose == 'filter_only':
            dc = 'açık' if raw.center_dc else 'kapalı'
            raw_description = f'Filter kapalı · DC Removal {dc} · Ortak Gain {raw.gain:g}×'
        self.raw_title.setText(raw_description)
        self.tabs.setTabToolTip(1, raw_description)
        if right.filter_chain:
            branch = ' → '.join(stage.label().split(' · ', 1)[0] for stage in right.filter_chain)
        elif right.field_filter is not None:
            branch = right.field_filter.label()
        else:
            branch = 'GÖSTERİM BANDI' if right.band_enabled else 'HAM / DC' if right.center_dc else 'HAM'
        if self.enabled:
            if right.band_enabled and not right.spectral_settings:
                corners = '/'.join(f'{value:g}' for value in right.band_corners)
                branch = f'Cosine Bandpass {corners} Hz'
            filters = branch if right.filter_active else 'Filter kapalı'
            dc = 'açık' if right.center_dc else 'kapalı'
            self.band_title.setText(f'{filters} · DC Removal {dc}')
            self._update_tab_description()
        else:
            self.band_title.setText(f'ATIŞ GÖRÜNÜMÜ · {branch}')
        waiting=self.enabled and self.amplitude_mode=='shared' and not getattr(raw,'native_scale_usable',False)
        for wave,label in ((raw,self.raw_caption),(right,self.band_caption)):
            if not wave.preview:
                text='Kayıt bekleniyor · geometri/kalibrasyon doğrulanmadı'
            elif waiting:
                text='ORTAK REF BEKLİYOR · pozitif ham P98 yok'
            elif self.enabled and self.amplitude_mode=='shared':
                text=f'ORTAK Ham P98={wave.scale:.5g} · {wave.gain:g}× · clip ±{wave.clip:g}'
            elif self.enabled and wave.per_trace:
                text='İz P98 · şekil karşılaştırması'
            elif self.enabled:
                text=f'AYRI P98={wave.scale:.5g} · şekil karşılaştırması · {wave.gain:g}×'
            elif not wave.native_scale_usable:
                text='REF BEKLİYOR · pozitif P98 yok'
            elif wave.per_trace:
                text=f'İz P98 · genlik kıyaslanmaz · {wave.gain:g}× · clip ±{wave.clip:g}'
            else:
                text=f'P98={wave.scale:.5g} · {wave.gain:g}× · clip ±{wave.clip:g} · decode'
            if wave.gain_active:
                methods=[]
                if wave.gain_parameters.balance_mode!='off':
                    methods.append({'rms':'RMS','mean_abs':'Mean Absolute','absolute_peak':'Absolute Peak','absolute_quantile':'Absolute Quantile'}[wave.gain_parameters.balance_mode])
                if wave.gain_parameters.curve_mode!='off':
                    methods.append({'power':'Power Law','exponential_db':'Exponential','knots_db':'User-Defined Curve'}[wave.gain_parameters.curve_mode])
                params = wave.gain_parameters
                if params.agc_mode != 'off':
                    method = 'RMS AGC' if params.agc_mode == 'rms' else 'Mean Absolute AGC'
                    text = f'{method} · {params.agc_window_ms:g} ms · en çok {params.agc_max_gain:g}×'
                else:
                    text=' + '.join(methods)+f' · {wave.gain:g}× · yalnız gösterim'
                if self.enabled and self.amplitude_mode == 'independent':
                    text += ' · AYRI P98 · şekil'
            if wave.gain_status.get('error'):
                text='Kazanç uygulanamadı · ayarları kontrol edin'
            if wave.display_status.get('error'):
                text=('Filtreli görünüm kullanılamıyor · Ham sekmesini açın' if self.enabled
                      else 'Filtreli görünüm kullanılamıyor · üst araç çubuğundan Ham / DC seçin')
            label.setText(text)
            label.setToolTip(text+' · Yalnız gösterim; fiziksel kalibrasyon değildir. Yatay eksen iz sırasıdır.')

    def report(self):
        panels={}
        for name,wave in (('raw',self.raw_waveform),('band',self.waveform)):
            preview=wave.preview
            panels[name]=dict(record_uid=preview.record_uid if preview else None,
                branch='display_filter_chain' if wave.filter_chain else 'display_field_filter' if wave.field_filter is not None else 'display_band' if wave.band_enabled else 'raw_DC' if wave.center_dc else 'raw',
                display=dict(wave.display_status),viewport=wave.viewport_report(),
                nyquist_hz=sorted(set(.5/t.dt for t in preview.traces)) if preview else [],
                caption=self.raw_caption.text() if name=='raw' else self.band_caption.text(),
                raw_samples_shared=preview is not None and preview is self.waveform.preview,processing_input=False)
        return dict(algorithm_version='paired-shot-view-3',enabled=self.enabled,
                    layout='tabs' if self.enabled else 'single',
                    active_tab=self.active_tab,
                    purpose=self.purpose if self.enabled else None,
                    amplitude_mode=self.amplitude_mode,
                    single_trace_pitch_requested=self.single_trace_pitch,
                    single_layout_basis='loaded_preview_page_not_zoom_window',
                    reference_owner=(('raw_DC' if self.raw_waveform.center_dc else 'raw') if self.amplitude_mode=='shared'
                                     else 'panel_native') if self.enabled else 'band_panel_native',
                    shared_reference_active=bool(self.enabled and self.amplitude_mode=='shared'
                        and self.raw_waveform.preview and self.raw_waveform.native_scale_usable),
                    canvas_width=self.stack.width(),panels=panels,
                    gain=self.waveform.gain,clip=self.waveform.clip,
                    agc=bool(self.waveform.gain_status.get('agc')) and not self.waveform.gain_status.get('error'),automatic_exclusion=False,physical_calibration=False)
