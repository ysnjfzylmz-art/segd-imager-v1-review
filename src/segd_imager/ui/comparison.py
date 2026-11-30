"""Synchronized display branches sharing one immutable decoded preview.

paired-shot-view-1: raw/DC owns the optional common decoded-amplitude reference.
There is no extra file read, trace interpolation, processing or mask mutation.
"""
from __future__ import annotations

import math
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QWidget, QSplitter, QVBoxLayout, QLabel

from segd_imager.ui.waveform import Waveform


class ShotComparison(QWidget):
    layout_changed = Signal()

    def __init__(self, waveform, parent=None):
        super().__init__(parent)
        self.waveform = waveform
        self.raw_waveform = Waveform(cache_bytes=64 * 1024 * 1024)
        self.enabled = False
        self.amplitude_mode = 'shared'
        self.purpose = 'raw_processed'
        self.panel_aspect = .5
        self.panel_share = 50
        self.single_trace_pitch = 12.
        self._syncing_display = False
        self._syncing_view = False
        self._laying_out = False
        self.splitter = QSplitter(Qt.Orientation.Horizontal, self)
        self.splitter.setChildrenCollapsible(False)
        self.raw_panel, self.raw_title, self.raw_caption, self.raw_cursor = self._panel(self.raw_waveform)
        self.band_panel, self.band_title, self.band_caption, self.band_cursor = self._panel(self.waveform)
        self.splitter.addWidget(self.raw_panel)
        self.splitter.addWidget(self.band_panel)
        self.raw_panel.hide()
        self.splitter.splitterMoved.connect(self._splitter_moved)
        self.setMinimumSize(320, 220)
        waveform.viewport_changed.connect(lambda:self._sync_view(waveform,self.raw_waveform))
        self.raw_waveform.viewport_changed.connect(lambda:self._sync_view(self.raw_waveform,waveform))
        waveform.trace_selected.connect(self.raw_waveform.set_selected_trace)
        self.raw_waveform.trace_selected.connect(waveform.set_selected_trace)
        waveform.region_changed.connect(self._sync_region)
        for panel in (waveform, self.raw_waveform):
            panel.sample_hovered.connect(self._read_cursor)
            panel.sample_picked.connect(self._pin_cursor)
        waveform.display_changed.connect(self.sync_display)
        self.raw_waveform.display_changed.connect(self.sync_display)
        self.refresh_captions()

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
        self.band_cursor.setText(f'{coordinate} · Ön kazanç {shown}')

    def set_enabled(self, enabled):
        if enabled and self.amplitude_mode=='shared' and self.needs_independent_scale:
            raise ValueError('Ortak genlik karşılaştırması için dengeleme/zaman eğrisini kapatın veya ayrı şekil ölçeği seçin.')
        self.enabled=bool(enabled)
        self.setMinimumWidth(640+self.splitter.handleWidth() if self.enabled else 320)
        self.raw_panel.setVisible(self.enabled)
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

    def set_panel_aspect(self, ratio):
        if ratio not in (None,.5,.75,1.):raise ValueError('Unknown panel aspect')
        self.panel_aspect=ratio
        self._update_layout()

    def set_panel_share(self, percent):
        if not 10<=percent<=90:raise ValueError('Panel share must be 10..90 percent')
        self.panel_share=int(percent)
        if self.enabled:
            available=max(1,self.splitter.width()-self.splitter.handleWidth())
            self.splitter.setSizes([round(available*percent/100),round(available*(100-percent)/100)])
        self.layout_changed.emit()

    def set_single_trace_pitch(self, pixels):
        if pixels not in (None,8.,12.,18.):raise ValueError('Unknown single-view trace pitch')
        self.single_trace_pitch=pixels
        self._update_layout()

    def _splitter_moved(self, position, index):
        if self._laying_out:return
        sizes=self.splitter.sizes()
        if self.enabled and sum(sizes)>0:
            self.panel_share=round(100*sizes[0]/sum(sizes))
            self.layout_changed.emit()

    def _update_layout(self):
        if self._laying_out:return
        self._laying_out=True
        try:
            width=self.width()
            if self.enabled and self.panel_aspect is not None:
                # 41 px of captions + the Waveform's 66 px vertical margins;
                # 84 px horizontal margins are included in each panel width.
                plot_height=max(1,self.height()-107)
                desired=round(2*(plot_height*self.panel_aspect+84)+self.splitter.handleWidth())
                width=min(width,max(640+self.splitter.handleWidth(),desired))
            elif not self.enabled and self.single_trace_pitch is not None and self.waveform.preview:
                # Size from the loaded page, not the zoomed trace window:
                # horizontal zoom must still magnify traces in a fixed frame.
                desired=round(len(self.waveform.preview.samples)*self.single_trace_pitch+84)
                width=min(width,max(320,desired))
            self.splitter.setGeometry((self.width()-width)//2,0,width,self.height())
            if self.enabled:
                available=max(1,width-self.splitter.handleWidth())
                self.splitter.setSizes([round(available*self.panel_share/100),round(available*(100-self.panel_share)/100)])
        finally:
            self._laying_out=False
        self.layout_changed.emit()

    def resizeEvent(self, event):
        self._update_layout()
        super().resizeEvent(event)

    def refresh_captions(self):
        raw,right=self.raw_waveform,self.waveform
        self.raw_title.setText('HAM / DC' if raw.center_dc else 'HAM · KAYNAK ÖRNEKLERİ')
        if right.filter_chain:
            branch = ' → '.join(stage.label().split(' · ', 1)[0] for stage in right.filter_chain)
        elif right.field_filter is not None:
            branch = right.field_filter.label()
        else:
            branch = 'GÖSTERİM BANDI' if right.band_enabled else 'HAM / DC' if right.center_dc else 'HAM'
        if self.enabled and self.purpose == 'raw_processed':
            self.band_title.setText(f'ETKİN GÖRÜNÜM · {branch}')
        else:
            self.band_title.setText(branch if self.enabled else f'ATIŞ GÖRÜNÜMÜ · {branch}')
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
                text=('Filtreli görünüm kullanılamıyor · Ham görünüm solda' if self.enabled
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
        sizes=self.splitter.sizes()
        return dict(algorithm_version='paired-shot-view-2',enabled=self.enabled,
                    purpose=self.purpose if self.enabled else None,
                    amplitude_mode=self.amplitude_mode,
                    single_trace_pitch_requested=self.single_trace_pitch,
                    single_layout_basis='loaded_preview_page_not_zoom_window',
                    reference_owner=(('raw_DC' if self.raw_waveform.center_dc else 'raw') if self.amplitude_mode=='shared'
                                     else 'panel_native') if self.enabled else 'band_panel_native',
                    shared_reference_active=bool(self.enabled and self.amplitude_mode=='shared'
                        and self.raw_waveform.preview and self.raw_waveform.native_scale_usable),
                    panel_aspect_requested=self.panel_aspect,panel_share_requested=self.panel_share,
                    panel_widths=sizes,panels=panels,
                    gain=self.waveform.gain,clip=self.waveform.clip,
                    agc=bool(self.waveform.gain_status.get('agc')) and not self.waveform.gain_status.get('error'),automatic_exclusion=False,physical_calibration=False)
