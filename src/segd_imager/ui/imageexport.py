"""Applied-state collectors and background, source-verified PNG export."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
import math
from pathlib import Path
from threading import Event

import numpy as np
from PySide6.QtCore import QByteArray, QDateTime, QObject, QRunnable, QThreadPool, QTimeZone, Qt, Signal, Slot
from PySide6.QtWidgets import QFileDialog, QMessageBox

from segd_imager import __version__
from segd_imager.render.display import DENSITY_PALETTES, DISPLAY_AMPLITUDE_DECIMALS
from segd_imager.export.image_snapshot import capture_snapshot, write_snapshot
from segd_imager.qc.frequency_slope_amplitude import SelectionResult
from segd_imager.qc.local_semblance import SemblanceResult


def _number(value):
    return f'{float(value):.6g}' if value is not None and math.isfinite(float(value)) else 'tanımsız'


def _plain(value):
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return _plain(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise ValueError('Desteklenmeyen görüntü metadata türü: '+type(value).__name__)


def _base(owner, preview, kind):
    record = owner.selected
    if preview is None or record is None or record.uid != preview.record_uid:
        raise ValueError('Güncel bir atış görünümü gerekli.')
    utc = QDateTime.currentDateTimeUtc()
    zone = QTimeZone(QByteArray(b'Europe/Istanbul'))
    local = utc.toTimeZone(zone) if zone.isValid() else utc
    source = dict(file_name=Path(record.path).name, ffid=record.ffid, record_uid=preview.record_uid,
                  revision=record.revision, format_code=record.format_code,
                  loaded_trace_start=preview.trace_start, loaded_trace_count=len(preview.samples),
                  total_traces=preview.total_traces, truncated_samples=preview.truncated_samples)
    metadata = dict(view_kind=kind, source=source,
                    captured_at_utc=utc.toString(Qt.DateFormat.ISODateWithMs),
                    captured_at_local=local.toString(Qt.DateFormat.ISODateWithMs),
                    display_time_zone='Europe/Istanbul' if zone.isValid() else 'UTC',
                    filename_stamp=local.toString('yyyyMMdd_HHmmss'),
                    numerical_metadata_policy='nonfinite_values_are_null; no_sample_arrays')
    lines = [f"SEG-D Imager {__version__} · Görüntü çıktısı / tanılama",
             f"{source['file_name']} · FFID {record.ffid} · Rev {record.revision} / {record.format_code}",
             f"Yüklenmiş izler {preview.trace_start+1}–{preview.trace_start+len(preview.samples)} / {preview.total_traces}"
             +(' · örnek önizlemesi kesik' if preview.truncated_samples else '')]
    return metadata, lines, ((record.path, tuple(record.fingerprint)),)


def _window_line(time, traces, start):
    return (f"Time {_number(time[0]*1000)}–{_number(time[1]*1000)} ms · "
            f"İz sırası {_number(start+traces[0]+1)}–{_number(start+traces[1])} · ordinal eksen")


def _wave_state(wave):
    if not wave.has_timed_samples or wave.display_status.get('error') or wave.gain_status.get('error'):
        raise ValueError('Hatasız ve zaman bilgisi olan bir görüntü gerekli.')
    if wave.frame_pending():
        raise ValueError('Güncel atış görünümü hazırlanıyor. Görüntü hazır olduğunda kaydedin.')
    filters = list(wave.filter_chain) if wave.filter_chain else [wave.field_filter] if wave.field_filter else []
    if filters:
        filter_line = ' → '.join(f.label() for f in filters)
    elif wave.band_enabled:
        filter_line = 'Cosine Bandpass '+ '/'.join(_number(x) for x in wave.band_corners)+' Hz'
    else:
        filter_line = 'Off'
    p = wave.gain_parameters
    if p.agc_mode != 'off':
        method = 'RMS AGC' if p.agc_mode == 'rms' else 'Mean Absolute AGC'
        gain_line = f'{method} · Window Length {p.agc_window_ms:g} ms · Maximum Gain {p.agc_max_gain:g}×'
    elif p.balance_mode != 'off':
        gain_line = f'Trace Balancing {p.balance_mode}; Target={p.target_level:g}'
        if p.balance_mode == 'absolute_quantile':
            gain_line += f'; Quantile={p.quantile_percent:g}%'
        gain_line += '; Gate='+('Full Trace' if p.gate_seconds is None else str(p.gate_seconds)+' s')
    elif p.curve_mode != 'off':
        gain_line = f'Time-Variant Gain {p.curve_mode}; Anchor={p.anchor_mode}/{p.anchor_seconds:g} s'
        if p.curve_mode == 'power':
            gain_line += f'; p={p.power_exponent:g}, Floor={p.power_floor_seconds:g} s, Ref={p.power_reference_seconds:g} s'
        elif p.curve_mode == 'exponential_db':
            gain_line += f'; Rate={p.rate_db_per_second:g} dB/s'
        else:
            gain_line += f'; {len(p.knots_db)} dB düğümü (tam eğri PNG metadata içinde)'
    else:
        gain_line = 'Legacy Per-Trace P98' if wave.per_trace else 'Fixed / Static Gain' if wave.gain != 1 else 'Gain Off'
    gain_line += f'; Display Gain ×{wave.gain:g}; Display Clip ±{wave.clip:g} × reference'
    if wave.display_amplitude_factor != 1.:
        factor = f'{wave.display_amplitude_factor:.{DISPLAY_AMPLITUDE_DECIMALS}f}'.rstrip('0').rstrip('.')
        gain_line += f' · Ekran genliği ×{factor}'
    has_reference = wave.native_scale_usable or wave._scale_override_value is not None
    reference = _number(wave.scale) if has_reference else 'tanımsız (çizim fallback)'
    mode = {'density':'Density', 'wtva':'Wiggle Fill'}.get(wave.mode, 'Wiggle')
    if wave.mode == 'density':
        mode += ' / ' + DENSITY_PALETTES[wave.density_palette][0]
    lines = [f"Display Filter: {filter_line} · Display DC Removal (Mean): {'On' if wave.center_dc else 'Off'}",
             gain_line, f'{mode} · Reference={reference} decode · '+
             ('Per-Trace' if wave.per_trace else 'Ortak')+' P98'+(' · Locked' if wave.reference_locked else '')]
    state = dict(viewport=wave.viewport_report(), mode=wave.mode, center_dc=wave.center_dc,
                 receiver_lines=wave.preview.receiver_lines,
                 density_palette=wave.density_palette if wave.mode == 'density' else None,
                 render_algorithm=wave.display_status.get('render_algorithm'),
                 band_enabled=wave.band_enabled, band_corners_hz=wave.band_corners if wave.band_enabled else None,
                 spectral_filters=[asdict(f) for f in filters], gain_parameters=asdict(p),
                 gain_selection_method=wave.gain_selection_method, fixed_factor=wave.gain,
                 display_amplitude_factor=wave.display_amplitude_factor,
                 clip_reference_multiple=wave.clip, per_trace_p98=wave.per_trace,
                 reference_locked=wave.reference_locked,
                 effective_reference_decode=wave.scale if has_reference else None,
                 reference_scope=deepcopy(wave.display_status.get('comparison_reference') or wave.display_status.get('amplitude_scope')),
                 filter_algorithm=wave.display_status.get('algorithm_version'),
                 field_filter_status=deepcopy(wave.display_status.get('field_filter')),
                 region=asdict(wave.region) if wave.region else None)
    return state, lines


def main_snapshot(owner):
    comparison = owner.comparison
    wave = comparison.active_waveform
    metadata, lines, sources = _base(owner, wave.preview, 'main_shot')
    metadata['raw_reference_active'] = owner.raw_reference.active
    if owner.raw_reference.active:
        lines += ['Ham referans · Filter / DC Removal / Gain: Off · 1× · P98 gösterim ölçeği.']
    active, operations = _wave_state(wave)
    lines += [_window_line(wave.window, wave.trace_window, wave.preview.trace_start)]
    if wave.preview.receiver_lines:
        selected = wave.preview.receiver_lines
        lines += [f'Alıcı hattı kapsamı: {len(selected)} hat · {_number(selected[0])}–{_number(selected[-1])}']
    if comparison.enabled:
        # Only the visible canvas belongs to this PNG. The hidden canvas can
        # still be rendering or have an invalid filter for the current dt.
        metadata['comparison'] = dict(purpose=comparison.purpose, amplitude_mode=comparison.amplitude_mode,
                                      layout='tabs', active_tab=comparison.active_tab)
        metadata['panels'] = {comparison.active_tab: active}
        tab_name = comparison.tabs.tabText(comparison.tabs.currentIndex())
        scale_label = 'Ortak ham P98' if comparison.amplitude_mode == 'shared' else 'Ayrı ölçek · dalga şekli'
        lines += [f'Karşılaştırma · {tab_name} · {scale_label}', *operations]
    else:
        metadata['panels'] = dict(active=active)
        lines += operations
    lines += ['Kalibrasyonsuz decode · sayısal sismik veri çıktısı değildir.',
              'Yakalama: '+metadata['captured_at_local']]
    owner.waveform.clear_trace_hover()
    owner.raw_waveform.clear_trace_hover()
    return capture_snapshot(owner.comparison, _plain(metadata), lines, sources=sources)


def diagnostic_snapshot(owner):
    c = owner.linear_noise_controls
    result = c.result
    if result is None or c.source is not owner.waveform.preview:
        raise ValueError('Güncel hesaplanmış tanılama görünümü gerekli.')
    metadata, lines, sources = _base(owner, result.original, 'diagnostic')
    branch = c.branch.currentData()
    m = deepcopy(result.metadata)
    p = m['parameters']
    metadata.update(display_branch=branch, analysis_context=m)
    applied = {}
    if isinstance(result, SemblanceResult) and branch == 'semblance':
        image_widget = c.map
        step = m['map_time_step_samples']*m['dt_seconds']
        time = tuple(m['t0_seconds']+y*step for y in c.map.ywindow)
        lines += ['Local Semblance · S haritası · sabit renk aralığı 0–1',
                  _window_line(time, c.map.xwindow, result.original.trace_start),
                  f"Aperture={p['channel_aperture']} · Window={m['effective_time_window_ms']:g} ms · Step={m['effective_time_step_ms']:g} ms",
                  f"Slope=±{p['slope_tolerance_ms_per_trace']:g} ms/trace · RMS floor={m['rms_floor_decode']:.6g} decode",
                  'Yerel mean çıkarma; eşit N; tam pencere; geçersiz/sıfır iz desteği gri.',
                  'Gain / Clip / P98 gösterimi uygulanmaz. S gürültü olasılığı değildir.']
        applied = dict(operation='Local Semblance', parameters=p, map_time_window_seconds=time,
                       map_trace_window=c.map.xwindow, display_gain_applied=False)
    else:
        image_widget = c.wave
        display, display_lines = _wave_state(c.wave)
        metadata['display'] = display
        lines += [_window_line(c.wave.window, c.wave.trace_window, result.original.trace_start)]
        if branch == 'original':
            lines += ['Original · ham decode bölgesi; analiz reçetesi bu dala uygulanmadı.']
            applied = dict(operation='raw_decoded_ROI', diagnostic_processing_applied=False)
        elif isinstance(result, SelectionResult):
            active_frequency = {'frequency_mode': p['frequency_mode']}
            if p['frequency_mode'] != 'off':
                active_frequency['frequency_taper_hz'] = p['frequency_taper_hz']
            if p['frequency_mode'] in ('highpass','bandpass'):
                active_frequency['frequency_low_hz'] = p['frequency_low_hz']
            if p['frequency_mode'] in ('lowpass','bandpass'):
                active_frequency['frequency_high_hz'] = p['frequency_high_hz']
            applied = dict(operation='Frequency / Slope', frequency=active_frequency,
                           slope={k:v for k,v in p.items() if k.startswith('slope_')},
                           preparation='trace_mean_Tukey_10_percent_FFT_padding_DC_Nyquist_omission')
            frequency = 'Frequency '+p['frequency_mode']
            if p['frequency_mode'] in ('highpass','bandpass'):
                frequency += f" · Low={p['frequency_low_hz']:g} Hz"
            if p['frequency_mode'] in ('lowpass','bandpass'):
                frequency += f" · High={p['frequency_high_hz']:g} Hz"
            if p['frequency_mode'] != 'off':
                frequency += f" · Taper={p['frequency_taper_hz']:g} Hz"
            lines += [frequency, f"Slope {p['slope_min_ms_per_trace']:g}…{p['slope_max_ms_per_trace']:g} ms/trace · Taper={p['slope_taper_ms_per_trace']:g} ms/trace",
                      'Önhazırlık: trace mean + Tukey %10 + FFT padding; DC/Nyquist dışarıda.']
            if branch == 'isolated' and p['amplitude_mode'] == 'range':
                applied['amplitude'] = {k:p[k] for k in ('amplitude_mode','amplitude_reference','rms_min','rms_max','rms_window_ms','amplitude_taper_percent')}
                unit = '% of F/S P98' if p['amplitude_reference'] == 'percent' else 'decode'
                lines += [f"Selected · RMS {p['rms_min']:g}…{p['rms_max']:g} {unit} · Window={m['effective_rms_window_ms']:g} ms · Taper={p['amplitude_taper_percent']:g}%",
                          f"RMS decode sınırları {_number(m['rms_min_decode'])}…{_number(m['rms_max_decode'])}; nonlinear kapı; tanımsız kenar/sıfır izler gri."]
            else:
                applied['amplitude'] = None
                lines += ['Amplitude seçimi bu dala uygulanmadı.']
        else:
            applied = dict(operation='Near-zero Dip Pass', parameters=p)
            lines += [f"Near-zero Dip Pass · {_number(p['frequency_min_hz'])}…{_number(p['frequency_max_hz'])} Hz · Frequency Taper=%10 (bandın içinde)",
                      f"Slope=±{p['slope_tolerance_ms_per_trace']:g} ms/trace · Slope Taper={p['slope_taper_percent']:g}%",
                      'Önhazırlık: trace mean + Tukey %10 + FFT padding.']
        lines += display_lines
        lines += ['Reference seçimi: '+c.reference.currentText()]
    metadata['applied_to_display'] = applied
    lines += ['Kalibrasyonsuz / tanılama · ham dosya değişmez.', 'Yakalama: '+metadata['captured_at_local']]
    return capture_snapshot(image_widget, _plain(metadata), lines, sources=sources)


class _Signals(QObject):
    finished = Signal(object)


class _Writer(QRunnable):
    def __init__(self, path, snapshot, protected, cancel):
        super().__init__()
        self.args = path, snapshot, protected, cancel
        self.signals = _Signals()

    def run(self):
        path, snapshot, protected, cancel = self.args
        try:
            result = write_snapshot(path, snapshot, protected_paths=protected, cancel=cancel)
            self.signals.finished.emit((result, None))
        except Exception as error:
            self.signals.finished.emit((None, str(error)))


class ImageExportController(QObject):
    def __init__(self, owner):
        super().__init__(owner)
        self.owner = owner
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(1)
        self._worker = None
        self.cancel = None
        self.last_error = self.last_saved_path = None
        desktop = Path.home()/'Desktop'
        self.directory = desktop if desktop.is_dir() else Path.home()
        self.main_action = owner.command_actions.save_image
        self.main_action.setToolTip('Görünür atış alanını işlem notuyla PNG kaydet.')
        c = owner.linear_noise_controls
        self.diagnostic_button = owner.command_actions.button(owner.command_actions.save_diagnostic_image,
                                                            c.view, text='Görüntü kaydet')
        self.diagnostic_button.setToolTip('Seçili tanılama dalını ve zoom aralığını otomatik işlem notuyla PNG kaydet.')
        c.result_actions.insertWidget(2, self.diagnostic_button)
        owner.waveform.display_changed.connect(self.refresh)
        self.refresh()

    @property
    def busy(self):
        return self._worker is not None

    def refresh(self):
        self.owner.command_actions.refresh()

    def _dialog(self, parent, snapshot):
        source = snapshot.metadata['source']
        branch = snapshot.metadata.get('display_branch', 'shot')
        name = f"{Path(source['file_name']).stem}_FFID{source['ffid']}_{branch}_{snapshot.metadata['filename_stamp']}.png"
        path, _ = QFileDialog.getSaveFileName(parent, 'İşlem notuyla görüntü kaydet', str(self.directory/name), 'PNG görüntü (*.png)')
        if path:
            self.directory = Path(path).parent
            self.start_save(path, snapshot)

    def save_main(self, *_):
        if self.busy:
            return
        try:
            self._dialog(self.owner, main_snapshot(self.owner))
        except (ValueError, OSError) as error:
            QMessageBox.warning(self.owner, 'Görüntü kaydedilemedi', str(error))

    def save_diagnostic(self, *_):
        if self.busy:
            return
        try:
            self._dialog(self.owner.linear_noise_controls.view, diagnostic_snapshot(self.owner))
        except (ValueError, OSError) as error:
            QMessageBox.warning(self.owner, 'Görüntü kaydedilemedi', str(error))

    def start_save(self, path, snapshot):
        if self.busy:
            raise ValueError('Bir görüntü kaydı zaten sürüyor.')
        self.last_error = self.last_saved_path = None
        self.cancel = Event()
        self._worker = _Writer(path, snapshot, tuple(self.owner._known_paths), self.cancel)
        self._worker.signals.finished.connect(self._finished)
        self.owner.statusBar().showMessage('Görüntü kaydediliyor; kaynak hash doğrulanıyor…')
        self.refresh()
        self.pool.start(self._worker)

    @Slot(object)
    def _finished(self, result):
        self.last_saved_path, self.last_error = result
        self._worker = self.cancel = None
        if self.owner._closing:
            return
        self.refresh()
        if self.last_error:
            QMessageBox.warning(self.owner, 'Görüntü kaydedilemedi', self.last_error)
        else:
            self.owner.statusBar().showMessage('Görüntü işlem notuyla kaydedildi: '+self.last_saved_path, 10000)

    def shutdown(self):
        if self.cancel is not None:
            self.cancel.set()
        self.pool.waitForDone()
