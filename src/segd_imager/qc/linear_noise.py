"""Experimental ordinal-trace f-k pass view, never a cleaned seismic product.

Slope is dt/d(trace index), not dt/d(metre). See linear_noise_schema.json and
docs/adr/ADR-019-LINEAR-NOISE-DETECTION.md for assumptions and source evidence.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
import math
from threading import Event

import numpy as np
from scipy.fft import fftfreq, irfft2, next_fast_len, rfft2, rfftfreq
from scipy.signal.windows import tukey

from segd_imager.io.segd.reader import Preview
from segd_imager.render.region_spectrum import RegionSelection, _ceil_sample


ALGORITHM_VERSION = 'ordinal-fk-near-zero-pass-1'
MAX_INPUT_CELLS = 4_194_304
MAX_WORK_BYTES = 384 * 1024 * 1024
EDGE_TAPER = .10


@dataclass(frozen=True)
class LinearNoiseParameters:
    slope_tolerance_ms_per_trace: float = .25
    slope_taper_percent: float = 50.
    frequency_min_hz: float = 5.
    frequency_max_hz: float = 120.


@dataclass(frozen=True)
class LinearNoiseResult:
    original: Preview
    isolated: Preview
    metadata: dict


def _check_cancel(cancel):
    if cancel is not None and cancel.is_set():
        raise ValueError('Analiz iptal edildi.')


def isolate_near_zero(preview: Preview, region: RegionSelection,
                      parameters: LinearNoiseParameters, cancel: Event | None = None):
    """Float64 f-k pass of one finite, aligned, homogeneous raw sample rectangle.

    Missing values/masks and incompatible sampling are rejected, not filled or
    silently dropped. True zeros keep their ordinal cells. No resampling,
    calibration, exclusion or automatic noise classification takes place.
    """
    _check_cancel(cancel)
    if not isinstance(parameters, LinearNoiseParameters):
        raise ValueError('LinearNoiseParameters gerekli.')
    for value in asdict(parameters).values():
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)) or not np.isfinite(value):
            raise ValueError('Parametreler sonlu sayılar olmalı.')
    p = parameters
    if not 0 <= p.slope_tolerance_ms_per_trace <= 100 or not 0 <= p.slope_taper_percent <= 100:
        raise ValueError('Slope Tolerance 0–100 ms/trace, Taper 0–100 % olmalı.')
    def design(frequencies, dt):
        if not 0 < p.frequency_min_hz < p.frequency_max_hz <= .5/dt:
            raise ValueError(f'0 < Frequency Min < Frequency Max ≤ Nyquist ({.5/dt:g} Hz) gerekli.')
        temporal = np.zeros_like(frequencies)
        band = (frequencies >= p.frequency_min_hz) & (frequencies <= p.frequency_max_hz)
        if not np.any(band):
            raise ValueError('Seçilen frekans bandında FFT hücresi yok; zaman penceresini büyütün.')
        width = (p.frequency_max_hz-p.frequency_min_hz)*.1
        temporal[band] = .5-.5*np.cos(np.pi*np.clip(np.minimum(
            frequencies[band]-p.frequency_min_hz, p.frequency_max_hz-frequencies[band])/width, 0, 1))
        inner = p.slope_tolerance_ms_per_trace / 1000.
        outer = inner*(1+p.slope_taper_percent/100.)
        def slope_mask(k):
            if inner == 0:
                return np.ones_like(frequencies) if k == 0 else np.zeros_like(frequencies)
            slopes = np.full_like(frequencies, np.inf)
            np.divide(abs(k), frequencies, out=slopes, where=frequencies > 0)
            weights = (slopes <= inner).astype(float)
            if outer > inner:
                transition = (slopes > inner) & (slopes < outer)
                weights[transition] = .5+.5*np.cos(np.pi*(slopes[transition]-inner)/(outer-inner))
            return weights
        return temporal, slope_mask
    result = _isolate_rectangle(preview, region, design, cancel)
    result.metadata.update(algorithm_version=ALGORITHM_VERSION, operation='near_zero_dip_pass',
                           parameters=asdict(p), temporal_taper_fraction_of_band=.1,
                           native_slope_resolution_ms_per_trace_at_band_min=1000/(result.metadata['trace_count']*p.frequency_min_hz))
    return result


def _isolate_rectangle(preview, region, design, cancel=None):
    """Shared validated float64 FFT rectangle; each caller supplies its mask.

    design(frequencies,dt) returns a temporal response and a slope-row callback.
    It runs before data allocation/FFT and may reject an invalid recipe.
    """
    _check_cancel(cancel)
    if not isinstance(region, RegionSelection) or preview is None or not preview.samples:
        raise ValueError('Yüklenmiş ham kayıt ve açık seçim gerekli.')
    if region.right_time_shift_s:
        raise ValueError('Çizgisel gürültü analizi için dikdörtgen alan seçin.')
    if len(preview.samples) != len(preview.traces):
        raise ValueError('İz ve örnek listeleri tutarsız.')
    a, b = region.trace_start, region.trace_stop
    if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) for v in (a, b)) or not 0 <= a < b <= len(preview.samples):
        raise ValueError('İz sınırları yüklenmiş sayfanın içinde olmalı.')
    traces, arrays = preview.traces[a:b], preview.samples[a:b]
    first = traces[0]
    dt = first.dt
    if not math.isfinite(dt) or dt <= 0 or not math.isfinite(1/dt):
        raise ValueError('Pozitif, bilinen dt gerekli.')
    if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)) or not np.isfinite(v)
           for v in (region.time_start, region.time_end)) or region.time_end <= region.time_start:
        raise ValueError('Sonlu, artan zaman sınırları gerekli.')
    group = (first.channel_set, first.channel_type, first.receiver_line)
    for trace, values in zip(traces, arrays):
        if not trace.timing_known or not math.isfinite(trace.t0) or trace.t0 != first.t0 or trace.dt != dt:
            raise ValueError('Aynı dt ve t0 ile bilinen zaman ızgarası gerekli; yeniden örnekleme yapılmaz.')
        if (trace.channel_set, trace.channel_type, trace.receiver_line) != group:
            raise ValueError('Tek channel set / kanal türü / receiver line seçin; hatlar birleştirilmez.')
        if not isinstance(values, np.ndarray) or values.ndim != 1 or values.dtype.kind not in 'fiu':
            raise ValueError('Tek boyutlu gerçek sayısal örnek dizileri gerekli.')
    start = _ceil_sample(region.time_start, first.t0, dt)
    stop = _ceil_sample(region.time_end, first.t0, dt)
    nx, nt = len(traces), stop-start
    if nx < 8 or nt < 32 or start < 0 or any(stop > len(v) for v in arrays):
        raise ValueError('Yüklenmiş örneklerin içinde en az 8 iz × 32 örnek seçin.')
    if nx > 1024 or nx*nt > MAX_INPUT_CELLS:
        raise ValueError('Analiz bütçesi aşıldı; zaman veya iz aralığını küçültün.')
    shape = (next_fast_len(2*nx), next_fast_len(2*nt))
    estimated_bytes = 40*math.prod(shape) + 24*nx*nt
    if estimated_bytes > MAX_WORK_BYTES:
        raise ValueError('FFT bellek bütçesi aşıldı; seçimi küçültün.')
    frequencies = rfftfreq(shape[1], dt)
    temporal, slope_mask = design(frequencies, dt)
    selected = [v[start:stop] for v in arrays]
    for v in selected:
        if np.ma.isMaskedArray(v) and np.ma.getmaskarray(v).any() or not np.isfinite(v).all():
            raise ValueError('Seçimde eksik/maskeli/NaN/Inf örnek var; boşluk doldurulmaz.')
    _check_cancel(cancel)
    data = np.array(selected, dtype=np.float64)
    digest = hashlib.sha256(data.tobytes()).hexdigest()
    peak = float(np.max(np.abs(data)))
    work = data / peak if peak else data.copy()
    work -= work.mean(axis=1, keepdims=True)
    # Fixed edge taper is distinct from the user-adjustable slope transition.
    work *= tukey(nx, EDGE_TAPER)[:, None]
    work *= tukey(nt, EDGE_TAPER)[None, :]
    source_energy = float(np.sum(work*work))
    _check_cancel(cancel)
    spectrum = rfft2(work, s=shape, workers=1)
    ks = fftfreq(shape[0], 1.)
    for j, k in enumerate(ks):
        if j % 32 == 0:
            _check_cancel(cancel)
        spectrum[j] *= slope_mask(k)*temporal
    filtered = irfft2(spectrum, s=shape, workers=1)[:nx, :nt].copy()
    del spectrum
    _check_cancel(cancel)
    energy = float(np.sum(filtered*filtered))
    with np.errstate(over='ignore', invalid='ignore'):
        filtered *= peak
    if not np.isfinite(filtered).all():
        raise ValueError('Sonuç float64 aralığını aşıyor; ölçek varsayılmadı.')
    data.setflags(write=False)
    filtered.setflags(write=False)
    derived_traces = [replace(t, t0=first.t0+start*dt, nsamples=nt) for t in traces]
    def derived(matrix):
        return Preview(preview.record_uid, derived_traces, list(matrix), preview.total_traces,
                       preview.truncated_samples, preview.trace_start+a, preview.receiver_lines)
    warnings = ['Kanal sırası uzayı; fiziksel geometri/hız analizi değildir.',
                'Yatay yansımalar da geçer; otomatik gürültü sınıflaması yok.',
                'Küresel f-k seçimi kanal konumunu yayabilir; kenarlarda taper/FFT etkisi vardır.']
    dead = sum(not np.any(v) for v in selected)
    if dead:
        warnings.append(f'{dead} tamamen sıfır iz yerinde tutuldu; türevde bu hücrelere koherent enerji yayılabilir.')
    stations = [t.receiver_station for t in traces]
    if all(s is not None for s in stations) and nx > 2:
        steps = np.diff(stations)
        if not (np.all(steps > 0) or np.all(steps < 0)) or not np.allclose(steps, steps[0], rtol=0, atol=1e-9):
            warnings.append('İstasyon adımları düzensiz; iz sırası korunur, fiziksel mesafe varsayılmaz.')
    if preview.truncated_samples or len(preview.samples) < preview.total_traces:
        warnings.append('Yalnız yüklenmiş önizleme/sayfa analiz edildi; tam kayıt analizi değildir.')
    return LinearNoiseResult(derived(data), derived(filtered), dict(
        branch='diagnostic_only', region=asdict(region), record_uid=preview.record_uid,
        source_trace_start=preview.trace_start+a, source_sample_start=start,
        trace_numbers=[t.number for t in traces],
        input_sha256=digest, input_stage='raw_decoded_pre_filter_pre_gain',
        dt_seconds=dt, t0_seconds=first.t0+start*dt, samples_per_trace=nt, trace_count=nx,
        horizontal_unit='ordinal_trace', slope_unit='ms/trace', amplitude_unit='uncalibrated_decode',
        fft_shape=list(shape), estimated_work_bytes=estimated_bytes, zero_trace_count=dead,
        frequency_bin_spacing_hz=1/(shape[1]*dt), native_frequency_resolution_hz=1/(nt*dt),
        edge_taper_fraction=EDGE_TAPER,
        selected_component_energy_ratio_to_tapered_input=energy/source_energy if source_energy else None,
        mask_policy='reject_invalid_preserve_true_zero_cells_no_exclusion', warnings=warnings,
        automatic_flags=False, source_modified=False, processing_product=False))
