"""Frequency/signed-slope pass followed by a nonlinear local RMS selection.

Diagnostic only. Uses the validated FFT rectangle shared with Near-zero Dip;
no calibration, automatic noise labels, source edits or processing export.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import math
from threading import Event

import numpy as np

from segd_imager.io.segd.reader import Preview
from segd_imager.qc.linear_noise import _check_cancel, _isolate_rectangle
from segd_imager.render.region_spectrum import RegionSelection


ALGORITHM_VERSION = 'frequency-slope-amplitude-selection-1'
MAX_RMS_EVALUATIONS = 100_000_000


@dataclass(frozen=True)
class SelectionParameters:
    frequency_mode: str = 'off'
    frequency_low_hz: float = 5.
    frequency_high_hz: float = 120.
    frequency_taper_hz: float = 5.
    slope_min_ms_per_trace: float = -.25
    slope_max_ms_per_trace: float = .25
    slope_taper_ms_per_trace: float = .125
    amplitude_mode: str = 'range'
    amplitude_reference: str = 'percent'
    rms_min: float = 0.
    rms_max: float = 20.
    rms_window_ms: float = 40.
    amplitude_taper_percent: float = 20.


@dataclass(frozen=True)
class SelectionResult:
    original: Preview
    component: Preview
    isolated: Preview
    local_rms: np.ndarray | None
    amplitude_weights: np.ndarray | None
    metadata: dict


def validate_parameters(p):
    if not isinstance(p, SelectionParameters):
        raise ValueError('SelectionParameters gerekli.')
    if p.frequency_mode not in ('off', 'lowpass', 'highpass', 'bandpass') or p.amplitude_mode not in ('off', 'range') or p.amplitude_reference not in ('decode', 'percent'):
        raise ValueError('Frequency / Amplitude yöntemi veya referansı geçersiz.')
    for key, v in asdict(p).items():
        if key in ('frequency_mode', 'amplitude_mode', 'amplitude_reference'):
            continue
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)) or not math.isfinite(v):
            raise ValueError('Sonlu gerçek parametreler gerekli.')
    if not -100 <= p.slope_min_ms_per_trace <= p.slope_max_ms_per_trace <= 100 or not 0 <= p.slope_taper_ms_per_trace <= 100:
        raise ValueError('Slope Min ≤ Slope Max, sınırlar ±100 ms/trace ve Taper 0–100 olmalı.')
    if p.amplitude_mode == 'range':
        if not 0 <= p.rms_min < p.rms_max or not 0 < p.rms_window_ms <= 2000 or not 0 <= p.amplitude_taper_percent <= 50:
            raise ValueError('0 ≤ RMS Min < RMS Max; Window (0,2000] ms, Amplitude Taper [0,50] % gerekli.')


def frequency_response(p, frequencies, dt):
    """Cosine pass-edge design, DC removed separately and explicitly."""
    lo, hi, taper = p.frequency_low_hz, p.frequency_high_hz, p.frequency_taper_hz
    nyquist = .5/dt
    response = np.ones_like(frequencies)
    if p.frequency_mode != 'off' and taper <= 0:
        raise ValueError('Frequency Taper pozitif Hz olmalı.')
    if p.frequency_mode in ('highpass', 'bandpass'):
        if not 0 < lo < nyquist or lo-taper < 0:
            raise ValueError('Frequency Low pozitif ve Nyquist altında; Low − Taper ≥ 0 olmalı.')
        fraction = np.clip((frequencies-(lo-taper))/taper, 0, 1)
        response *= .5-.5*np.cos(np.pi*fraction)
    if p.frequency_mode in ('lowpass', 'bandpass'):
        if not 0 < hi < nyquist or hi+taper > nyquist:
            raise ValueError('Frequency High pozitif; High + Taper ≤ Nyquist olmalı.')
        fraction = np.clip((frequencies-hi)/taper, 0, 1)
        response *= .5+.5*np.cos(np.pi*fraction)
    if p.frequency_mode == 'bandpass' and lo >= hi:
        raise ValueError('Band-pass için Frequency Low < Frequency High gerekli.')
    response[frequencies == 0] = 0.
    # A signed direction cannot be resolved at the self-conjugate time Nyquist.
    response[frequencies == nyquist] = 0.
    if not np.any(response > 0):
        raise ValueError('Seçilen bantta FFT hücresi yok; zaman penceresini büyütün.')
    return response


def slope_response(p, frequencies, k):
    # NumPy forward FFT has exp(-i*2*pi*(k*x+f*t)); t=p*x -> k=-f*p.
    if abs(abs(k)-.5) < 1e-15:
        return np.zeros_like(frequencies)  # spatial Nyquist has ambiguous sign
    slopes = np.full_like(frequencies, np.inf)
    np.divide(-1000*k, frequencies, out=slopes, where=frequencies > 0)
    lo, hi, taper = p.slope_min_ms_per_trace, p.slope_max_ms_per_trace, p.slope_taper_ms_per_trace
    weights = ((slopes >= lo) & (slopes <= hi)).astype(float)
    if taper > 0:
        left = (slopes > lo-taper) & (slopes < lo)
        weights[left] = .5-.5*np.cos(np.pi*(slopes[left]-(lo-taper))/taper)
        right = (slopes > hi) & (slopes < hi+taper)
        weights[right] = .5+.5*np.cos(np.pi*(slopes[right]-hi)/taper)
    weights[frequencies == 0] = 0.
    return weights


def rms_weights(rms, minimum, maximum, taper_percent):
    """Range edges are stop edges; cosine transitions stay inside the range."""
    weights = ((rms >= minimum) & (rms < maximum)).astype(float)
    width = (maximum-minimum)*taper_percent/100.
    if width > 0:
        upper = (rms > maximum-width) & (rms < maximum)
        weights[upper] = .5+.5*np.cos(np.pi*(rms[upper]-(maximum-width))/width)
        if minimum > 0:
            lower = (rms >= minimum) & (rms < minimum+width)
            weights[lower] = .5-.5*np.cos(np.pi*(rms[lower]-minimum)/width)
    weights[~np.isfinite(rms)] = np.nan
    return weights


def select_frequency_slope_amplitude(preview: Preview, region: RegionSelection,
                                     parameters: SelectionParameters, cancel: Event | None = None):
    validate_parameters(parameters)
    p = parameters
    def design(frequencies, dt):
        return frequency_response(p, frequencies, dt), lambda k: slope_response(p, frequencies, k)
    stage = _isolate_rectangle(preview, region, design, cancel)
    original, component = stage.original, stage.isolated
    data = np.array(component.samples)
    nx, nt = data.shape
    dead = np.array([not np.any(v) for v in original.samples])
    active_values = np.abs(data[~dead]).ravel()
    reference = float(np.percentile(active_values, 98)) if active_values.size else 0.
    metadata = dict(stage.metadata)
    metadata.update(algorithm_version=ALGORITHM_VERSION, operation='frequency_slope_amplitude_selection',
                    parameters=asdict(p), component_reference_p98_decode=reference if reference > 0 else None,
                    amplitude_input_stage='post_frequency_slope_pre_display_gain',
                    slope_convention='positive_p_means_arrival_time_increases_with_trace_index; p=-1000*k/f',
                    nonlinear_selection=p.amplitude_mode != 'off')
    metadata['warnings'] = [*metadata['warnings'],
        'İşaretli eğim seçimi için DC ve zamansal/uzaysal Nyquist hücreleri geçirilmez; bu hücrelerde yön belirsizdir.']
    metadata['frequency_slope_energy_ratio_to_tapered_input'] = metadata.pop('selected_component_energy_ratio_to_tapered_input')
    rms = weights = None
    isolated = component
    if p.amplitude_mode == 'range':
        dt = original.traces[0].dt
        width = max(3, int(math.ceil(p.rms_window_ms/(1000*dt))))
        width += 1-width % 2
        if width > nt or nx*nt*width > MAX_RMS_EVALUATIONS:
            raise ValueError('RMS pencere/hesap bütçesi aşıldı; pencereyi veya seçimi küçültün.')
        if p.amplitude_reference == 'percent' and reference <= 0:
            raise ValueError('Frequency/Slope P98 referansı sıfır; Decode Units seçin veya Amplitude Off kullanın.')
        factor = reference/100. if p.amplitude_reference == 'percent' else 1.
        minimum, maximum = p.rms_min*factor, p.rms_max*factor
        if not math.isfinite(minimum) or not math.isfinite(maximum) or maximum <= minimum:
            raise ValueError('Decode birimine dönüştürülen RMS sınırları sonlu ve artan olmalı.')
        peak = float(np.max(np.abs(data)))
        half = width//2
        rms = np.full(data.shape, np.nan)
        for first in range(0, nx, 32):
            _check_cancel(cancel)
            block = data[first:first+32]/peak if peak else np.zeros_like(data[first:first+32])
            gates = np.lib.stride_tricks.sliding_window_view(block, width, axis=1)
            values = np.sqrt(np.einsum('ijk,ijk->ij', gates, gates)/width)*peak
            rms[first:first+32, half:nt-half] = values
        rms[dead] = np.nan
        weights = rms_weights(rms, minimum, maximum, p.amplitude_taper_percent)
        selected = data*weights
        if not np.isfinite(selected[np.isfinite(weights)]).all():
            raise ValueError('Genlik seçimi float64 aralığını aşıyor.')
        for matrix in (rms, weights, selected):
            matrix.setflags(write=False)
        isolated = replace(component, samples=list(selected))
        metadata.update(rms_window_samples=width, effective_rms_window_ms=width*dt*1000,
                        rms_edge_samples=half, amplitude_reference_decode=factor,
                        rms_min_decode=minimum, rms_max_decode=maximum,
                        full_pass_cells=int(np.count_nonzero(weights == 1)),
                        transition_cells=int(np.count_nonzero((weights > 0) & (weights < 1))),
                        rejected_cells=int(np.count_nonzero(weights == 0)),
                        unavailable_cells=int(np.count_nonzero(~np.isfinite(weights))))
        metadata['warnings'] = [*metadata['warnings'],
            'Amplitude seçimi yerel RMS üzerinden doğrusal olmayan bir kapıdır; frekans/eğim içeriği yayılabilir.',
            'RMS kenarları ve ham kaynakta tamamen sıfır izler tanımsızdır; hücreler yerinde tutulur.',
            'RMS, seçilen bileşenin penceredeki toplamıdır; üst üste gelen güçlü/zayıf olayları kesin ayırmaz.']
    _check_cancel(cancel)
    return SelectionResult(original, component, isolated, rms, weights, metadata)
