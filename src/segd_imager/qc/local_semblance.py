"""Local, energy-normalized semblance in ordinal trace coordinates.

Neidell & Taner (1971), DOI 10.1190/1.1440186 (abstract inspected);
explicit formula inspected at Stanford SEP65, leo/node2.html.
This diagnostic measures coherent waveforms, not noise probability/periodicity.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
import math
from threading import Event

import numpy as np

from segd_imager.io.segd.reader import Preview
from segd_imager.qc.linear_noise import MAX_INPUT_CELLS, _check_cancel
from segd_imager.render.region_spectrum import RegionSelection, _ceil_sample


ALGORITHM_VERSION = 'local-ordinal-semblance-1'
MAX_OPERATIONS = 500_000_000
REASONS = {0: 'Geçerli S', 1: 'Tam zaman/kanal penceresi yok',
           2: 'Eksik örnek veya tamamen sıfır iz içeren pencere',
           3: 'Yerel enerji tabanın altında / S tanımsız'}


@dataclass(frozen=True)
class SemblanceParameters:
    channel_aperture: int = 9
    time_window_ms: float = 40.
    slope_tolerance_ms_per_trace: float = 0.
    minimum_rms_percent: float = .000001
    time_step_ms: float = 10.


@dataclass(frozen=True)
class SemblanceResult:
    original: Preview
    semblance: np.ndarray
    best_slope: np.ndarray
    local_rms: np.ndarray
    reason: np.ndarray
    sample_indices: np.ndarray
    metadata: dict


def local_semblance(preview: Preview, region: RegionSelection,
                   parameters: SemblanceParameters, cancel: Event | None = None):
    """Full-aperture, locally demeaned semblance, with five near-zero slopes.

    Each gate uses S = sum_t(sum_i y_i)^2 / (N*sum_t sum_i y_i^2),
    where y_i is its locally demeaned, linearly delay-aligned waveform.
    No per-trace balancing, gap bridging, polarity correction, display filter,
    period search, exclusion or cleaned waveform is generated.
    """
    _check_cancel(cancel)
    if not isinstance(parameters, SemblanceParameters):
        raise ValueError('SemblanceParameters gerekli.')
    p = parameters
    if isinstance(p.channel_aperture, (bool, np.bool_)) or not isinstance(p.channel_aperture, (int, np.integer)) or not 3 <= p.channel_aperture <= 65 or p.channel_aperture % 2 == 0:
        raise ValueError('Channel Aperture 3–65 arasında tek sayı olmalı.')
    for v in (p.time_window_ms, p.slope_tolerance_ms_per_trace, p.minimum_rms_percent, p.time_step_ms):
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)) or not math.isfinite(v):
            raise ValueError('Sonlu gerçek parametreler gerekli.')
    if not 0 < p.time_window_ms <= 2000 or not 0 <= p.slope_tolerance_ms_per_trace <= 10 or not 0 < p.minimum_rms_percent <= 10 or not 0 < p.time_step_ms <= 2000:
        raise ValueError('Time Window (0,2000] ms, Slope Tolerance [0,10] ms/trace, Minimum RMS (0,10] % olmalı.')
    if preview is None or not preview.samples or len(preview.traces) != len(preview.samples) or not isinstance(region, RegionSelection):
        raise ValueError('Tutarlı ham önizleme ve seçim gerekli.')
    if region.right_time_shift_s:
        raise ValueError('Yerel semblance analizi için dikdörtgen alan seçin.')
    a, b = region.trace_start, region.trace_stop
    if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) for v in (a, b)) or not 0 <= a < b <= len(preview.samples):
        raise ValueError('İz seçimi yüklenmiş sayfa içinde olmalı.')
    if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)) or not math.isfinite(v) for v in (region.time_start, region.time_end)) or region.time_end <= region.time_start:
        raise ValueError('Sonlu, artan zaman sınırları gerekli.')
    traces = preview.traces[a:b]
    arrays = preview.samples[a:b]
    first = traces[0]
    dt = first.dt
    if not math.isfinite(dt) or dt <= 0 or not math.isfinite(1/dt) or not math.isfinite(first.t0):
        raise ValueError('Bilinen pozitif dt / sonlu t0 gerekli.')
    group = first.channel_set, first.channel_type, first.receiver_line
    for t, v in zip(traces, arrays):
        if not t.timing_known or t.dt != dt or t.t0 != first.t0:
            raise ValueError('Tek bilinen dt/t0 ızgarası gerekli; zaman ızgaraları birleştirilmez.')
        if (t.channel_set, t.channel_type, t.receiver_line) != group:
            raise ValueError('Tek channel set / kanal türü / receiver line seçin.')
        if not isinstance(v, np.ndarray) or v.ndim != 1 or v.dtype.kind not in 'fiu':
            raise ValueError('Tek boyutlu gerçek örnek dizileri gerekli.')
    start = _ceil_sample(region.time_start, first.t0, dt)
    stop = _ceil_sample(region.time_end, first.t0, dt)
    nx, nt = len(traces), stop-start
    width = max(3, int(math.ceil(p.time_window_ms/(1000*dt))))
    width += 1-width % 2
    half = p.channel_aperture//2
    pad = math.ceil(p.slope_tolerance_ms_per_trace*half/(1000*dt))
    if nx < p.channel_aperture or nt < width+2*pad or start < 0 or any(stop > len(v) for v in arrays):
        raise ValueError('Seçim tam kanal/zaman penceresi ve eğim desteği için yetersiz.')
    slopes = [0.] if p.slope_tolerance_ms_per_trace == 0 else [0., -p.slope_tolerance_ms_per_trace/2,
        p.slope_tolerance_ms_per_trace/2, -p.slope_tolerance_ms_per_trace, p.slope_tolerance_ms_per_trace]
    step = max(1, int(math.ceil(p.time_step_ms/(1000*dt))))
    if nx > 1024 or nx*nt > MAX_INPUT_CELLS:
        raise ValueError('Semblance kaynak bütçesi aşıldı; seçimi/aperture değerini küçültün.')
    sample_indices = np.arange(0, nt, step)
    nc = len(sample_indices)
    if nc*width > 1_000_000 or nx*nc*width*p.channel_aperture*len(slopes) > MAX_OPERATIONS:
        raise ValueError('Semblance kaynak bütçesi aşıldı; seçimi/aperture değerini küçültün.')
    raw = np.array([np.asarray(v[start:stop]) for v in arrays], dtype=np.float64)
    valid = np.isfinite(raw)
    for j, v in enumerate(arrays):
        if np.ma.isMaskedArray(v):
            valid[j] &= ~np.ma.getmaskarray(v)[start:stop]
    raw[~valid] = np.nan
    dead = np.array([bool(valid[j].all() and not np.any(raw[j])) for j in range(nx)])
    valid[dead] = False
    digest = hashlib.sha256(raw.tobytes()+valid.tobytes()).hexdigest()
    peak = float(np.max(np.abs(raw[valid]))) if valid.any() else 0.
    with np.errstate(invalid='ignore'):
        work = np.where(valid, raw/peak if peak else 0., 0.)
    counts = valid.sum(axis=1, keepdims=True)
    means = np.divide(work.sum(axis=1, keepdims=True), counts, out=np.zeros((nx, 1)), where=counts > 0)
    reference = float(np.percentile(np.abs((work-means)[valid]), 98)) if valid.any() else 0.
    floor = reference*p.minimum_rms_percent/100
    best = np.full((nx, nc), np.nan)
    best_slope = np.full_like(best, np.nan)
    rms = np.full_like(best, np.nan)
    all_supported = np.ones((nx, nc), dtype=bool)
    gate_positions = sample_indices[:, None]+np.arange(-width//2+1, width//2+1)[None, :]
    # Direct centered gates, not rolling variance subtraction: faint windows
    # after a strong arrival must not inherit running-sum cancellation errors.
    block_rows = max(1, min(32, 500_000//(nc*width)))
    for slope in slopes:
        _check_cancel(cancel)
        for row_start in range(0, nx, block_rows):
            _check_cancel(cancel)
            row_stop = min(nx, row_start+block_rows)
            rows = np.arange(row_start, row_stop)
            summed = np.zeros((len(rows), nc, width))
            energy = np.zeros((len(rows), nc))
            local_peak = np.zeros_like(energy)
            supported = np.ones_like(energy, dtype=bool)
            for offset in range(-half, half+1):
                _check_cancel(cancel)
                r = rows+offset
                delta = slope*offset/(1000*dt)
                near = round(delta)
                if abs(delta-near) <= 1e-12:
                    delta = float(near)
                whole = math.floor(delta)
                fraction = delta-whole
                ix = gate_positions+whole
                ri = np.clip(r, 0, nx-1)[:, None, None]
                ix0 = np.clip(ix, 0, nt-1)[None, :, :]
                aligned = work[ri, ix0]
                finite = valid[ri, ix0] & (r[:, None, None] >= 0) & (r[:, None, None] < nx) & (ix[None, :, :] >= 0) & (ix[None, :, :] < nt)
                if fraction:
                    ix1 = np.clip(ix+1, 0, nt-1)[None, :, :]
                    aligned = (1-fraction)*aligned + fraction*work[ri, ix1]
                    finite &= valid[ri, ix1] & (ix[None, :, :]+1 < nt)
                local_peak = np.maximum(local_peak, np.max(np.abs(aligned), axis=2))
                aligned -= aligned.mean(axis=2, keepdims=True)
                summed += aligned
                energy += np.einsum('ijk,ijk->ij', aligned, aligned)
                supported &= finite.all(axis=2)
            sl = slice(row_start, row_stop)
            all_supported[sl] &= supported
            numerator = np.einsum('ijk,ijk->ij', summed, summed)
            effective_floor = np.maximum(floor, 32*np.finfo(np.float64).eps*local_peak)
            energy_ok = (energy > p.channel_aperture*width*effective_floor*effective_floor) & (energy > 0)
            score = np.divide(numerator, p.channel_aperture*energy,
                              out=np.zeros_like(numerator), where=energy_ok)
            score = np.clip(score, 0, 1)
            update = supported & energy_ok & (np.isnan(best[sl]) | (score > best[sl]))
            best[sl][update] = score[update]
            best_slope[sl][update] = slope
            with np.errstate(over='ignore'):
                rms[sl][update] = np.sqrt(energy[update]/(p.channel_aperture*width))*peak
    reason = np.zeros((nx, nc), dtype=np.uint8)
    reason[~all_supported] = 2
    edge = np.ones((nx, nc), dtype=bool)
    guard = width//2+pad
    edge[half:nx-half] = ~((sample_indices >= guard) & (sample_indices < nt-guard))[None, :]
    reason[edge] = 1
    reason[all_supported & ~edge & np.isnan(best)] = 3
    for matrix in (best, best_slope, rms):
        matrix[reason != 0] = np.nan
    if not np.isfinite(rms[np.isfinite(best)]).all():
        raise ValueError('Yerel RMS float64 aralığını aşıyor.')
    for matrix in (raw, best, best_slope, rms, reason, sample_indices):
        matrix.setflags(write=False)
    original = Preview(preview.record_uid, [replace(t, t0=first.t0+start*dt, nsamples=nt) for t in traces],
                       list(raw), preview.total_traces, preview.truncated_samples, preview.trace_start+a, preview.receiver_lines)
    warnings = ['S koherens ölçütüdür; gürültü olasılığı veya SNR değildir.',
                'Yatay yansımalar da yüksek S verebilir; periyot/tekrar araması yapılmadı.',
                'Eğim kanal sırasına göredir (ms/trace); fiziksel hız/3D konumu değildir.',
                'Yerel ortalama çıkarılır; izler ayrı ayrı normalize edilmez, polarite çevrilmez.',
                'Sıfırdan farklı eğimler lineer fractional-delay ile taranır; faz/genlik cevabı tam değildir.',
                'Eğimler arasındaki maksimum S, tek eğimli S ile aynı istatistiksel eşiğe sahip değildir.']
    if dead.any():
        warnings.append(f'{int(dead.sum())} tamamen sıfır iz ve bu izlere değen pencereler hesap dışı; hücreler yerinde kaldı.')
    stations = [t.receiver_station for t in traces]
    if all(s is not None for s in stations) and len(stations) > 2:
        steps = np.diff(stations)
        if not np.allclose(steps, steps[0], rtol=0, atol=1e-9):
            warnings.append('İstasyon adımları düzensiz: yalnız ordinal komşuluk ölçülür; geometri doğrulanmadı.')
    if preview.truncated_samples or len(preview.samples) < preview.total_traces:
        warnings.append('Yalnız yüklenmiş önizleme/sayfa analiz edildi.')
    _check_cancel(cancel)
    return SemblanceResult(original, best, best_slope, rms, reason, sample_indices, dict(
        algorithm_version=ALGORITHM_VERSION, branch='diagnostic_only', parameters=asdict(p),
        record_uid=preview.record_uid, input_sha256=digest, region=asdict(region),
        source_trace_start=preview.trace_start+a, source_sample_start=start,
        trace_numbers=[t.number for t in traces], dt_seconds=dt, t0_seconds=first.t0+start*dt,
        trace_count=nx, samples_per_trace=nt, time_window_samples=width,
        effective_time_window_ms=width*dt*1000, scanned_slopes_ms_per_trace=slopes,
        map_time_step_samples=step, effective_time_step_ms=step*dt*1000,
        map_shape=[nx, nc], gate_calculation='direct_centered_float64_blocked_no_rolling_variance',
        amplitude_reference='ROI_P98_after_trace_demean_excluding_invalid_and_wholly_zero_traces',
        numerical_rms_floor='32_float64_epsilon_times_local_pre_demean_peak_in_addition_to_user_floor',
        rms_floor_decode=floor*peak, valid_cell_count=int(np.isfinite(best).sum()),
        zero_trace_count=int(dead.sum()), reason_counts={REASONS[k]: int(np.count_nonzero(reason == k)) for k in REASONS},
        input_stage='raw_decoded_pre_filter_pre_gain', horizontal_unit='ordinal_trace',
        automatic_flags=False, processing_product=False, source_modified=False,
        warnings=warnings, amplitude_unit='uncalibrated_decode'))
