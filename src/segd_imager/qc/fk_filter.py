"""Interactive 2-D frequency–wavenumber rejection on one regular receiver line."""
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import math

import numpy as np
from scipy.fft import fftfreq, irfft2, next_fast_len, rfft2, rfftfreq
from scipy.signal.windows import tukey

from segd_imager.io.segd.reader import Preview
from segd_imager.render.region_spectrum import RegionSelection, _ceil_sample
from segd_imager.render.trace_identity import trace_identity
from segd_imager.qc.receiver_geometry import verified_line_geometry


VERSION = 'fk-polygon-residual-2'
EDGE_TAPER = .10
WORK_BYTES = 384 * 1024 * 1024


@dataclass(frozen=True)
class FKSpectrum:
    original: Preview
    matrix: np.ndarray
    transformed: np.ndarray
    frequency: np.ndarray
    wavenumber: np.ndarray
    order: np.ndarray
    fft_shape: tuple[int, int]
    peak: float
    dx: float
    dt: float
    metadata: dict


@dataclass(frozen=True)
class FKResult:
    preview: Preview
    metadata: dict


def _check(cancel):
    if cancel is not None and cancel.is_set():
        raise InterruptedError('F–K işlemi iptal edildi.')


def _group(trace):
    return trace.scan_type, trace.channel_set, trace.channel_type, trace.receiver_line, trace.dt, trace.t0


def _grid(traces, spacing):
    first = traces[0]
    group = _group(first)[:4]
    if any(_group(t)[:4] != group for t in traces):
        raise ValueError('Tek alıcı hattından aynı scan ve channel set içindeki izleri seçin.')
    if (not math.isfinite(first.dt) or first.dt <= 0 or not math.isfinite(1 / first.dt)
            or not math.isfinite(first.t0)
            or any(not t.timing_known or t.dt != first.dt or t.t0 != first.t0 for t in traces)):
        raise ValueError('Bütün izlerde başlangıç zamanı ve örnekleme aralığı aynı ve biliniyor olmalı.')
    stations = [t.receiver_station for t in traces]
    if all(station is not None and math.isfinite(station) for station in stations):
        steps = np.diff(stations)
        if not steps[0] or not np.allclose(steps, steps[0], rtol=1e-8, atol=1e-9):
            changed = np.flatnonzero(~np.isclose(steps, np.median(steps), rtol=1e-8, atol=1e-9))
            edge = int(changed[0]) if changed.size else 0
            raise ValueError(f'İstasyon sırası düzenli değil ({stations[edge]:g} → {stations[edge + 1]:g}).')
    elif any(station is not None for station in stations):
        raise ValueError('Seçimin bir bölümünde istasyon bilgisi eksik.')
    elif not np.all(np.diff([t.number for t in traces]) == 1):
        raise ValueError('İstasyon bilgisi yok ve iz numaraları ardışık değil.')
    if spacing is None:
        return first.dt, first.t0, 1.
    geometry = verified_line_geometry(traces)
    dx = geometry['spacing_m']
    if spacing != 'geometry':
        if (not isinstance(spacing, (float, int)) or not math.isfinite(spacing) or spacing <= 0 or
                not math.isclose(spacing, dx, rel_tol=1e-8, abs_tol=1e-9)):
            raise ValueError('Girilen Δx doğrulanmış alıcı geometrisiyle uyuşmuyor.')
    return first.dt, first.t0, dx


def _window(nx, nt):
    return tukey(nx, EDGE_TAPER)[:, None], tukey(nt, EDGE_TAPER)[None, :]


def _validate_region(preview, region):
    if (preview is None or len(preview.traces) != len(preview.samples)
            or not isinstance(region, RegionSelection)
            or not isinstance(region.trace_start, (int, np.integer))
            or not isinstance(region.trace_stop, (int, np.integer))
            or not 0 <= region.trace_start < region.trace_stop <= len(preview.samples)
            or not math.isfinite(region.time_start) or not math.isfinite(region.time_end)
            or region.time_end <= region.time_start):
        raise ValueError('Yüklenmiş önizleme içinde geçerli bir zaman ve iz aralığı seçin.')
    if region.right_time_shift_s:
        raise ValueError('F–K analizi için dikdörtgen alan seçin.')


def _shape(nx, nt):
    shape = next_fast_len(2 * nx), next_fast_len(2 * nt, real=True)
    estimate = 60 * math.prod(shape) + 32 * nx * nt
    return shape if estimate <= WORK_BYTES else None


def _live_window(trace, values, region):
    if (not trace.timing_known or not math.isfinite(trace.t0) or not math.isfinite(trace.dt) or trace.dt <= 0
            or not math.isfinite(1 / trace.dt)
            or not isinstance(values, np.ndarray) or values.ndim != 1 or values.dtype.kind not in 'fiu'):
        return None
    start, stop = (_ceil_sample(t, trace.t0, trace.dt) for t in (region.time_start, region.time_end))
    if start < 0 or stop > values.size or stop - start < 32:
        return None
    samples = values[start:stop]
    if np.ma.is_masked(samples) or not np.isfinite(samples).all() or not np.any(samples):
        return None
    return stop - start


def _regular_runs(first, last, numbers):
    # A change of step splits the interval. A single bridging step is
    # only a two-trace candidate, too short to use in the transform.
    start = first
    step = None
    for i in range(first + 1, last):
        delta = numbers[i] - numbers[i - 1]
        if step is not None and not math.isclose(delta, step, rel_tol=1e-8, abs_tol=1e-9):
            if step:
                yield start, i
            start = i - 1
        step = delta
    if step:
        yield start, last


def candidate_fk_regions(preview, region, spacing=None, cancel=None):
    """Find analyzable apertures within the ROI without joining gaps."""
    _validate_region(preview, region)
    if spacing not in (None, 'geometry') and (
            not isinstance(spacing, (float, int)) or not math.isfinite(spacing) or spacing <= 0):
        return []
    spans = []
    group = None
    lengths = {}
    numbers = {}
    for i in range(region.trace_start, region.trace_stop):
        _check(cancel)
        trace = preview.traces[i]
        nt = _live_window(trace, preview.samples[i], region)
        station = trace.receiver_station
        known = station is not None and math.isfinite(station)
        valid = nt is not None and (known or spacing is None) and (spacing is None or trace.receiver_line is not None)
        key = (_group(trace), known) if valid else None
        if key != group:
            if group is not None:
                spans.append((start, i))
            if key is not None:
                start = i
            group = key
        if valid:
            lengths[i] = nt
            numbers[i] = station if known else trace.number
    if group is not None:
        spans.append((start, region.trace_stop))
    regions = []
    for first, last in spans:
        for a, b in _regular_runs(first, last, numbers):
            _check(cancel)
            if b - a < 8:
                continue
            nt = lengths[a]
            low, high = 0, b - a
            while low < high:
                middle = (low + high + 1) // 2
                if _shape(middle, nt) is not None:
                    low = middle
                else:
                    high = middle - 1
            if low < 8:
                continue
            count = math.ceil((b - a) / low)
            for part in range(count):
                left = a + (b - a) * part // count
                right = a + (b - a) * (part + 1) // count
                if right - left < 8:
                    continue
                try:
                    _grid(preview.traces[left:right], spacing)
                except ValueError:
                    continue
                regions.append(replace(region, trace_start=left, trace_stop=right))
    return sorted(regions, key=lambda r: (-(r.trace_stop-r.trace_start), r.trace_start))


def analyze_fk(preview, region: RegionSelection, spacing=None, cancel=None):
    _check(cancel)
    _validate_region(preview, region)
    a, b = region.trace_start, region.trace_stop
    traces = preview.traces[a:b]
    if len(traces) < 8:
        raise ValueError('En az 8 iz gerekli.')
    dt, t0, dx = _grid(traces, spacing)
    start, stop = (_ceil_sample(t, t0, dt) for t in (region.time_start, region.time_end))
    nx, nt = len(traces), stop - start
    arrays = preview.samples[a:b]
    if start < 0 or nt < 32 or any(stop > len(values) for values in arrays):
        raise ValueError('Her izde okunmuş en az 32 ortak örnek gerekli. Zaman aralığını küçültün.')
    shape = _shape(nx, nt)
    if shape is None:
        raise ValueError('F–K bellek bütçesi aşıldı. İz veya zaman aralığını küçültün.')
    for values in arrays:
        _check(cancel)
        if not isinstance(values, np.ndarray) or values.ndim != 1 or values.dtype.kind not in 'fiu':
            raise ValueError('Gerçek sayısal iz dizileri gerekli.')
        section = values[start:stop]
        if np.ma.is_masked(section) or not np.isfinite(section).all():
            raise ValueError('Maskeli, NaN, Inf veya gerçek olmayan örnek içeriyor. Seçimi daraltın.')
        if not np.any(section):
            raise ValueError('Seçimde tamamen sıfır iz var. Kesintisiz canlı iz aralığı seçin.')
    data = np.array([values[start:stop] for values in arrays], dtype=np.float64)
    peak = float(np.max(np.abs(data)))
    wx, wt = _window(nx, nt)
    work = data / peak
    work *= wx
    work *= wt
    _check(cancel)
    transformed = rfft2(work, s=shape, workers=1)
    _check(cancel)
    f = rfftfreq(shape[1], dt)
    k = -fftfreq(shape[0], dx)
    spectrum_peak = max(float(np.max(np.abs(transformed))), np.finfo(float).tiny)
    order = np.argsort(k)
    derived = [replace(trace, t0=t0 + start * dt, nsamples=nt,
                       source_sample_start=trace.source_sample_start + start) for trace in traces]
    for array in (data, transformed, f, k, order):
        array.setflags(write=False)
    original = Preview(preview.record_uid, derived, list(data), preview.total_traces,
                       preview.truncated_samples, preview.trace_start + a, preview.receiver_lines)
    unit = 'cyc/m' if spacing is not None else 'cyc/trace'
    geometry = verified_line_geometry(traces) if spacing is not None else None
    metadata = dict(algorithm_version=VERSION, record_uid=preview.record_uid, region=asdict(region),
                    source_trace_start=traces[0].record_trace_index,
                    preview_trace_start=original.trace_start, trace_count=nx, sample_count=nt, start_sample=start,
                    trace_identities=[trace_identity(t) for t in derived],
                    fft_shape=shape, spectrum_peak=spectrum_peak, dt_seconds=dt,
                    spacing_m=dx if geometry else None,
                    spacing_source='segd_receiver_geometry' if geometry else 'ordinal',
                    receiver_geometry=geometry,
                    receiver_line=traces[0].receiver_line, k_unit=unit, k_sign='positive_for_increasing_time_along_trace_order',
                    temporal_nyquist_hz=.5 / dt, spatial_nyquist=.5 / dx, native_df_hz=1 / (nt * dt),
                    native_dk=1 / (nx * dx), taper='Tukey 10% analysis and residual blend', padding='zero to at least 2x',
                    input_sha256=sha256(memoryview(data).cast('B')).hexdigest())
    return FKSpectrum(original, data, transformed, f, k, order, shape, peak, dx, dt, metadata)


def reject_fk(spectrum, polygon, attenuation_db, transition_bins, cancel=None):
    """Subtract the tapered inverse of the selected component from the raw rectangle."""
    _check(cancel)
    vertices = np.asarray(polygon, dtype=np.float64)
    if (vertices.ndim != 2 or vertices.shape[1] != 2 or not 3 <= len(vertices) <= 64
            or not np.isfinite(vertices).all()):
        raise ValueError('3–64 köşeli geçerli bir çokgen gerekli.')
    if not 0 <= attenuation_db <= 80 or not 0 <= transition_bins <= 20:
        raise ValueError('Bastırma 0–80 dB ve geçiş 0–20 FFT hücresi olmalı.')
    nx, nt = spectrum.fft_shape
    df, dk = 1 / (nt * spectrum.dt), 1 / (nx * spectrum.dx)
    vertices = vertices / (dk, df)
    if (np.any(np.abs(vertices[:, 0]) > nx / 2 + 1e-9)
            or np.any(vertices[:, 1] < 0) or np.any(vertices[:, 1] > nt / 2 + 1e-9)):
        raise ValueError('Çokgen frekans ve dalga sayısı Nyquist sınırları içinde olmalı.')
    if np.linalg.matrix_rank(vertices - vertices[0], tol=1e-8) < 2:
        raise ValueError('Çokgen bir alan kaplamalıdır.')
    edges = tuple(zip(vertices, np.roll(vertices, -1, axis=0)))
    y = spectrum.frequency / df
    residual = np.zeros_like(spectrum.transformed)
    strength = 1 - 10 ** (-attenuation_db / 20)
    selected = 0
    f_start = max(1, int(math.floor(vertices[:, 1].min() - transition_bins)))
    f_stop = min(len(y) - (nt % 2 == 0), int(math.ceil(vertices[:, 1].max() + transition_bins)) + 1)
    bins = y[f_start:f_stop]
    k_min, k_max = vertices[:, 0].min() - transition_bins, vertices[:, 0].max() + transition_bins
    for i, k in enumerate(spectrum.wavenumber / dk):
        _check(cancel)
        if not k_min <= k <= k_max or (nx % 2 == 0 and i == nx // 2) or not bins.size:
            continue
        inside = np.zeros(bins.shape, dtype=bool)
        distance = np.full(bins.shape, np.inf)
        for (x1, y1), (x2, y2) in edges:
            dx, dy = x2 - x1, y2 - y1
            if dy:
                inside ^= ((y1 > bins) != (y2 > bins)) & (k < x1 + (bins - y1) * dx / dy)
            norm = dx * dx + dy * dy
            if norm:
                u = np.clip(((k - x1) * dx + (bins - y1) * dy) / norm, 0., 1.)
                distance = np.minimum(distance, np.hypot(k - x1 - u * dx, bins - y1 - u * dy))
        core = inside | (distance < 1e-9)
        selected += int(np.count_nonzero(core))
        weight = core.astype(float)
        if transition_bins:
            outside = ~core & (distance < transition_bins)
            weight[outside] = .5 + .5 * np.cos(np.pi * distance[outside] / transition_bins)
        residual[i, f_start:f_stop] = spectrum.transformed[i, f_start:f_stop] * weight * strength
    if not selected:
        raise ValueError('Çokgenin içinde filtrelenebilir FFT hücresi yok.')
    _check(cancel)
    shape = spectrum.matrix.shape
    removed = irfft2(residual, s=spectrum.fft_shape, workers=1)[:shape[0], :shape[1]]
    _check(cancel)
    wx, wt = _window(*shape)
    with np.errstate(over='ignore', invalid='ignore'):
        filtered = spectrum.matrix - (removed * wx * wt) * spectrum.peak
    if not np.isfinite(filtered).all():
        raise ValueError('Filtre sonucu float64 aralığını aştı.')
    filtered.setflags(write=False)
    return FKResult(replace(spectrum.original, samples=list(filtered)),
                    dict(spectrum.metadata, polygon_k_hz=(vertices * (dk, df)).tolist(),
                         attenuation_db=attenuation_db, transition_fft_bins=transition_bins,
                         selected_fft_cells=selected, dc_and_nyquist='preserved_in_frequency_mask'))

