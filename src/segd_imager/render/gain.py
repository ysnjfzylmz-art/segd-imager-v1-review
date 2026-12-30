"""Bounded float64 display gain; no sample, mask, spectrum or processing writes.

Statistics use loaded native samples after the caller's band/DC choice, before
gain or display decimation. This module returns coefficients, never a derived
seismic product. The numerical contract and inspected sources are recorded in
gain_schema.json and docs/implementation/GAIN_DESIGN.md.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
import hashlib
import math

import numpy as np

from segd_imager.render.preview_limits import ALL_TRACES_PREVIEW_LIMITS
from segd_imager.render.sample_grid import ceil_sample
from segd_imager.render.trace_identity import acquisition_group, native_blocks


ALGORITHM_VERSION = 'display-gain-1'
AGC_VERSION = 'display-centered-agc-2'
AGC_TARGET = .35
AGC_FLOOR = 1e-6
AGC_MIN_SAMPLES = 3
GAIN_MIN, GAIN_MAX = .001, 1000.
FIXED_MIN, FIXED_MAX = .1, 20.
MAX_TRACES = ALL_TRACES_PREVIEW_LIMITS.preview_traces
MAX_KNOTS = 128
MAX_SAMPLES = ALL_TRACES_PREVIEW_LIMITS.preview_samples
# Keep the aggregate allocation budget independent of the trace count cap.
MAX_TOTAL_SAMPLES = ALL_TRACES_PREVIEW_LIMITS.preview_bytes // 8
_LOG_MIN, _LOG_MAX = math.log(GAIN_MIN), math.log(GAIN_MAX)
_DB_TO_LOG = math.log(10.)/20.
_FLOAT_MAX = np.finfo(np.float64).max


@dataclass(frozen=True)
class GainParameters:
    balance_mode: str = 'off'
    target_level: float = 1.
    quantile_percent: float = 98.
    gate_seconds: tuple[float, float] | None = None
    minimum_valid_samples: int = 32
    minimum_valid_fraction: float = .8
    absolute_floor: float = 0.
    relative_floor: float = 1e-6
    curve_mode: str = 'off'
    anchor_mode: str = 'trace_start'
    anchor_seconds: float = 0.
    power_exponent: float = 0.
    power_floor_seconds: float = .01
    power_reference_seconds: float = 1.
    rate_db_per_second: float = 0.
    knots_db: tuple[tuple[float, float], ...] = ((0., 0.), (1., 0.))
    agc_mode: str = 'off'
    agc_window_ms: float = 500.
    agc_max_gain: float = 20.

    @property
    def varying(self):
        return self.balance_mode != 'off' or self.curve_mode != 'off' or self.agc_mode != 'off'


@dataclass(frozen=True)
class GainResult:
    multipliers: tuple[float | np.ndarray, ...]
    report: dict


def _number(value, name):
    if (isinstance(value, (bool, np.bool_)) or
            not isinstance(value, (int, float, np.integer, np.floating))):
        raise ValueError(f'{name}: sonlu gerçek sayı gerekli.')
    try:
        result = float(value)
    except (OverflowError, ValueError) as error:
        raise ValueError(f'{name}: float64 aralığı aşıldı.') from error
    if not math.isfinite(result):
        raise ValueError(f'{name}: sonlu gerçek sayı gerekli.')
    return result


def _json_value(value):
    """Canonical native Python values, including accepted NumPy scalar inputs."""
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def factor_to_db(factor):
    factor = _number(factor, 'Sabit çarpan')
    if not FIXED_MIN <= factor <= FIXED_MAX:
        raise ValueError('Sabit çarpan 0,1–20× aralığında olmalı.')
    return 20.*math.log10(factor)


def db_to_factor(db):
    db = _number(db, 'Genlik dB')
    if not factor_to_db(FIXED_MIN) <= db <= factor_to_db(FIXED_MAX):
        raise ValueError('Genlik dB mevcut 0,1–20× sabit çarpan sınırında olmalı.')
    return min(FIXED_MAX, max(FIXED_MIN, 10.**(db/20.)))


def validate_gain_parameters(parameters):
    """Validate the whole candidate atomically; booleans are never numbers."""
    if not isinstance(parameters, GainParameters):
        raise ValueError('GainParameters gerekli.')
    p = parameters
    if p.balance_mode not in ('off', 'rms', 'mean_abs', 'absolute_peak', 'absolute_quantile'):
        raise ValueError('Bilinmeyen iz dengeleme modu.')
    if p.curve_mode not in ('off', 'power', 'exponential_db', 'knots_db'):
        raise ValueError('Bilinmeyen zaman eğrisi.')
    if p.agc_mode not in ('off', 'rms', 'mean_abs'):
        raise ValueError('Bilinmeyen AGC yöntemi.')
    if not 1 <= _number(p.agc_window_ms, 'Window Length') <= 10000:
        raise ValueError('AGC Window Length 1–10.000 ms aralığında olmalı.')
    if not 1 <= _number(p.agc_max_gain, 'Maximum Gain') <= GAIN_MAX:
        raise ValueError('AGC Maximum Gain 1–1.000× aralığında olmalı.')
    if p.agc_mode != 'off' and (p.balance_mode != 'off' or p.curve_mode != 'off'):
        raise ValueError('AGC, iz dengeleme veya zaman eğrisiyle birlikte uygulanamaz.')
    if p.anchor_mode not in ('trace_start', 'record_time'):
        raise ValueError('Bilinmeyen zaman referansı.')
    for name in ('target_level', 'quantile_percent', 'minimum_valid_fraction',
                 'absolute_floor', 'relative_floor', 'anchor_seconds',
                 'power_exponent', 'power_floor_seconds', 'power_reference_seconds',
                 'rate_db_per_second'):
        _number(getattr(p, name), name)
    if p.target_level <= 0 or not 0 < p.quantile_percent <= 100:
        raise ValueError('Hedef pozitif, yüzdelik (0,100] aralığında olmalı.')
    if (isinstance(p.minimum_valid_samples, (bool, np.bool_)) or
            not isinstance(p.minimum_valid_samples, (int, np.integer)) or
            not 1 <= p.minimum_valid_samples <= MAX_SAMPLES):
        raise ValueError(f'Minimum örnek sayısı 1–{MAX_SAMPLES} arasında tam sayı olmalı.')
    if not 0 < p.minimum_valid_fraction <= 1:
        raise ValueError('Geçerli örnek oranı (0,1] aralığında olmalı.')
    if p.absolute_floor < 0 or p.relative_floor < 0:
        raise ValueError('İstatistik floor değerleri negatif olamaz.')
    if p.power_floor_seconds <= 0 or p.power_reference_seconds < p.power_floor_seconds:
        raise ValueError('Kuvvet tabanı pozitif; referans tabandan küçük olmamalı.')
    if p.gate_seconds is not None:
        if not isinstance(p.gate_seconds, tuple) or len(p.gate_seconds) != 2:
            raise ValueError('Zaman kapısı iki saniye değerli immutable tuple olmalı.')
        start, stop = (_number(v, 'Zaman kapısı') for v in p.gate_seconds)
        if start >= stop:
            raise ValueError('Zaman kapısı başlangıcı bitişten küçük olmalı.')
    if not isinstance(p.knots_db, tuple) or not 2 <= len(p.knots_db) <= MAX_KNOTS:
        raise ValueError('Eğri 2–128 immutable zaman–dB düğümü içermeli.')
    previous = None
    for pair in p.knots_db:
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise ValueError('Her düğüm immutable (saniye, dB) tuple olmalı.')
        time, _ = (_number(v, 'Eğri düğümü') for v in pair)
        if previous is not None and time <= previous:
            raise ValueError('Eğri zamanları kesin artan olmalı; tekrar kabul edilmez.')
        previous = time
    return parameters


def gain_parameters_dict(parameters):
    """Canonical finite JSON parameters, also for inactive/waiting viewers."""
    return _json_value(asdict(validate_gain_parameters(parameters)))


def _bounded(log_gain):
    if not np.isfinite(log_gain).all():
        raise ValueError('Gain log hesabı float64 aralığını aşıyor; işlem uygulanmadı.')
    limited = (log_gain < _LOG_MIN) | (log_gain > _LOG_MAX)
    # Explicit exact endpoints also avoid exp(log(1000)) rounding above the limit.
    effective = np.exp(np.clip(log_gain, _LOG_MIN, _LOG_MAX))
    effective = np.clip(effective, GAIN_MIN, GAIN_MAX)
    return effective, limited


def _finite_nominal(log_gain):
    """Unrepresentable nominal coefficient stays absent, with log value recorded."""
    if math.log(np.nextafter(0., 1.)) <= log_gain <= math.log(_FLOAT_MAX):
        return math.exp(log_gain)
    return None


def _statistic(values, mode, quantile_percent):
    amplitudes = np.abs(values)
    maximum = float(amplitudes.max())
    if maximum == 0:
        return 0.
    if mode == 'absolute_peak':
        return maximum
    scaled = amplitudes/maximum
    if mode == 'rms':
        return maximum*math.sqrt(float(np.mean(scaled*scaled)))
    if mode == 'mean_abs':
        return maximum*float(np.mean(scaled))
    # Scaling also prevents HF7's subtraction/interpolation overflowing on large
    # finite inputs; abs values are nonnegative and remain <= the finite maximum.
    return maximum*float(np.quantile(scaled, quantile_percent/100., method='linear', overwrite_input=False))


def _curve(trace, count, p):
    t0, dt = float(trace.t0), float(trace.dt)
    with np.errstate(over='ignore', invalid='ignore', under='ignore'):
        elapsed = np.arange(count, dtype=np.float64)*dt
        times = t0+elapsed
        # t0 is checked separately: no viewport/ROI start is allowed as an anchor.
        delta = elapsed if p.anchor_mode == 'trace_start' else times-p.anchor_seconds
        if p.curve_mode == 'power':
            tau = np.maximum(delta, p.power_floor_seconds)
            log_gain = p.power_exponent*(np.log(tau)-math.log(p.power_reference_seconds))
            floor_count = int(np.count_nonzero(delta < p.power_floor_seconds))
        elif p.curve_mode == 'exponential_db':
            # Check the specified r*delta arithmetic, rather than recovering a
            # sign from infinity and pretending it is a legitimate capped gain.
            db = p.rate_db_per_second*delta
            if not np.isfinite(db).all():
                raise ValueError('dB/zaman hesabı float64 aralığını aşıyor.')
            log_gain = db*_DB_TO_LOG
            floor_count = 0
        else:
            knots = np.asarray(p.knots_db, dtype=np.float64)
            # A convex combination avoids an unnecessary slope or db-difference
            # overflow between opposite, very large yet finite knot dB values.
            xp, fp = knots[:, 0], knots[:, 1]
            indices = np.searchsorted(xp, delta, side='right')
            db = np.empty(count, dtype=np.float64)
            db[indices == 0], db[indices == len(xp)] = fp[0], fp[-1]
            middle = (indices > 0) & (indices < len(xp))
            if middle.any():
                k = indices[middle]
                left, right = xp[k-1], xp[k]
                width = right-left
                if not np.isfinite(width).all():
                    raise ValueError('Düğüm zaman farkı float64 aralığını aşıyor.')
                weight = (delta[middle]-left)/width
                db[middle] = (1.-weight)*fp[k-1]+weight*fp[k]
            log_gain = db*_DB_TO_LOG
            floor_count = 0
    if not np.isfinite(times).all() or not np.isfinite(delta).all():
        raise ValueError('Native zaman hesabı float64 aralığını aşıyor.')
    gain, limited = _bounded(log_gain)
    return gain, log_gain, int(np.count_nonzero(limited)), floor_count


@lru_cache(maxsize=8)
def _agc_support(n, radius):
    points = np.arange(n)
    count = np.minimum(n, points + radius + 1) - np.maximum(0, points - radius)
    count.setflags(write=False)
    return count


def _agc_sums(values, radius):
    """Each row uses the original suffix + next prefix order, never subtracting large totals."""
    width = 2 * radius + 1
    rows, n = values.shape
    padded = np.zeros((rows, ((n + 2 * radius + width - 1) // width) * width))
    padded[:, radius:radius + n] = values
    tiles = padded.reshape(rows, -1, width)
    prefix = np.cumsum(tiles, axis=-1)
    reverse = tiles[:, :, ::-1]
    np.cumsum(reverse, axis=-1, out=reverse)
    # A window at offset i > 0 takes i samples from the next tile.
    tiles[:, :-1, 1:] += prefix[:, 1:, :-1]
    return padded[:, :n]


def _agc_runs(base, radius, reference, parameters):
    """Independent contiguous valid runs of equal length, one run per row."""
    n = base.shape[1]
    radius = min(radius, n - 1)
    count = _agc_support(n, radius)
    scaled = np.abs(base)
    peaks = scaled.max(axis=1, keepdims=True)
    np.divide(scaled, peaks, where=peaks > 0, out=scaled)
    rms = parameters.agc_mode == 'rms'
    if rms:
        np.square(scaled, out=scaled)
    level = _agc_sums(scaled, radius)
    level /= count
    if rms:
        np.sqrt(level, out=level)
    selected = (count >= AGC_MIN_SAMPLES) & (level > 0)
    floor = max(AGC_FLOOR * reference, np.nextafter(0., 1.))
    np.minimum(level, 1., out=level)
    level *= peaks
    np.maximum(level, floor, out=level)
    gain = np.ones_like(base)
    np.divide(AGC_TARGET * reference, level, where=selected, out=gain)
    limited = (gain > parameters.agc_max_gain) | (gain < GAIN_MIN)
    np.clip(gain, GAIN_MIN, parameters.agc_max_gain, out=gain)
    gain.setflags(write=False)
    return gain, np.count_nonzero(selected, axis=1), np.count_nonzero(limited, axis=1)


def _agc_radius(n, dt, parameters):
    return max(1, math.floor(min(n, parameters.agc_window_ms * .0005 / dt)))


def _agc_details(radius, valid_count, reference, adjusted, limited):
    return dict(window_radius_samples=radius, window_max_samples=2 * radius + 1,
                effective_sample_support='centered_clip_to_contiguous_valid_run',
                adjusted_samples=int(adjusted), limited_samples=int(limited),
                neutral_valid_samples=valid_count - int(adjusted), reference_available=reference is not None)


def _agc_coefficients(base, valid, reference, dt, parameters, cancel):
    """Fallback for masked, discontinuous, short or unreferenced traces."""
    gain = np.ones(base.size, dtype=np.float64)
    radius = _agc_radius(base.size, dt, parameters)
    valid_count = int(np.count_nonzero(valid))
    adjusted = limited = 0
    if reference is not None and valid_count:
        bounds = np.flatnonzero(np.diff(np.r_[False, valid, False]))
        for start, stop in zip(bounds[::2], bounds[1::2]):
            if cancel is not None and cancel.is_set():
                raise InterruptedError('Önizleme iptal edildi.')
            if stop - start >= AGC_MIN_SAMPLES:
                result, active, clipped = _agc_runs(base[None, start:stop], radius, reference, parameters)
                gain[start:stop] = result[0]
                adjusted += int(active[0])
                limited += int(clipped[0])
    return gain, _agc_details(radius, valid_count, reference, adjusted, limited)


def _agc_blocks(samples, traces, centers, shared, references, parameters, cancel):
    """Yield in original trace order. Never share the reference across groups."""
    for first, stop in native_blocks(traces, samples):
        if cancel is not None and cancel.is_set():
            raise InterruptedError('Önizleme iptal edildi.')
        trace = traces[first]
        ref = references[acquisition_group(trace)] if references else shared
        n = len(samples[first])
        if ref is not None and n >= AGC_MIN_SAMPLES and stop - first > 1:
            base = np.stack(samples[first:stop], dtype=np.float64)
            with np.errstate(over='ignore', invalid='ignore'):
                base -= np.asarray(centers[first:stop], dtype=np.float64)[:, None]
            if np.isfinite(base).all():
                radius = _agc_radius(n, trace.dt, parameters)
                gains, active, clipped = _agc_runs(base, radius, ref, parameters)
                for row, gain, adjusted, limited in zip(base, gains, active, clipped):
                    yield row, gain, _agc_details(radius, n, ref, adjusted, limited)
                continue
        for _ in range(first, stop):
            yield None


def compute_display_gain(samples, traces, centers, reference, parameters, *,
                         fixed_factor=1., masks=None, record_time_compatible=False,
                         group_references=None, cancel=None):
    """Return immutable scalar/vector multipliers and JSON-safe provenance.

    ``masks`` are optional boolean *validity* arrays (True contributes), combined
    with NumPy masked-array validity and finite samples. They are not an exclusion
    engine. Caller retains original masks/gaps when drawing. A failed candidate
    raises ValueError without changing any source or previously committed state.
    For balance or AGC, group_references can supply a separate pre-gain P98
    for each acquisition group. A group without a usable reference stays at 1×.
    """
    p = validate_gain_parameters(parameters)
    fixed = _number(fixed_factor, 'Sabit çarpan')
    factor_to_db(fixed)
    agc = p.agc_mode != 'off'
    if agc and fixed != 1.:
        raise ValueError('AGC ile sabit çarpan 1× olmalı.')
    if not isinstance(record_time_compatible, (bool, np.bool_)):
        raise ValueError('Kayıt zamanı uyumluluğu açık boolean olmalı.')
    if p.curve_mode != 'off' and p.anchor_mode == 'record_time' and not record_time_compatible:
        raise ValueError('Ortak kayıt zamanı uyumluluğu doğrulanmadı; kayıt referansı uygulanamaz.')
    if not isinstance(samples, (tuple, list)) or not 1 <= len(samples) <= MAX_TRACES:
        raise ValueError(f'Yüklenmiş 1–{MAX_TRACES} iz gerekli; iz bütçesi aşılamaz.')
    if len(traces) != len(samples) or len(centers) != len(samples):
        raise ValueError('Örnek, iz ve DC merkez sayıları aynı olmalı.')
    if masks is not None and len(masks) != len(samples):
        raise ValueError('Geçerlilik maskesi sayısı izlerle aynı olmalı.')
    balancing = p.balance_mode != 'off'
    shared_reference = None if reference is None else _number(reference, 'Gain öncesi referans')
    refs_by_group = {}
    if group_references is not None:
        if not (balancing or agc) or shared_reference is not None:
            raise ValueError('Grup referansları yalnız ayrı Trace Balancing veya AGC için kullanılabilir.')
        if set(group_references) != {acquisition_group(trace) for trace in traces}:
            raise ValueError('Gain referansları yüklenmiş kanal gruplarıyla eşleşmiyor.')
        refs_by_group = {group: None if value is None else _number(value, 'Grup P98')
                         for group, value in group_references.items()}
    elif balancing or agc:
        if balancing and shared_reference is None:
            raise ValueError('İz dengeleme için pozitif gain öncesi referans gerekli; 1 varsayılmadı.')
        if len({acquisition_group(trace) for trace in traces}) > 1:
            raise ValueError('Farklı tarama/kanal setleri için ayrı Gain referansları gerekli.')
    references = set(refs_by_group.values()) if refs_by_group else {shared_reference}
    if any(value is not None and value <= 0 for value in references):
        raise ValueError('Verilen gain öncesi referans pozitif olmalı.')
    floors = {}
    if balancing:
        for value in references - {None}:
            relative = float(p.relative_floor)*value
            if not math.isfinite(relative):
                raise ValueError('İstatistik floor hesabı float64 aralığını aşıyor.')
            floors[value] = max(float(p.absolute_floor), relative)
    # Validate all shapes and timing BEFORE allocating coefficient buffers.
    total_samples = 0
    checked_time_grids = set()
    for index, (values, trace, center) in enumerate(zip(samples, traces, centers)):
        if cancel is not None and cancel.is_set():
            raise InterruptedError('Önizleme iptal edildi.')
        if (not isinstance(values, np.ndarray) or values.ndim != 1 or
                values.dtype.kind not in 'fiu' or values.dtype.itemsize > 8 or
                not 1 <= len(values) <= MAX_SAMPLES):
            raise ValueError(f'Her iz gerçek sayısal, 1–{MAX_SAMPLES} örnekli NumPy dizisi olmalı.')
        total_samples += len(values)
        if total_samples > MAX_TOTAL_SAMPLES:
            raise ValueError('Toplam kazanç örneği bütçesi aşıldı.')
        _number(center, 'DC merkezi')
        try:
            t0, dt = _number(trace.t0, 't0'), _number(trace.dt, 'dt')
            nsamples = trace.nsamples
        except AttributeError as error:
            raise ValueError('Native t0/dt/nsamples başlığı gerekli.') from error
        if (isinstance(nsamples, (bool, np.bool_)) or not isinstance(nsamples, (int, np.integer)) or
                len(values) > nsamples or dt <= 0):
            raise ValueError('Pozitif dt ve yüklenmiş kapsamla tutarlı nsamples gerekli.')
        if not math.isfinite(t0+len(values)*dt) or t0+dt <= t0:
            raise ValueError('Native örnek zamanları float64 ile çözümlenemiyor.')
        time_grid = t0, dt, len(values)
        if time_grid not in checked_time_grids:
            with np.errstate(over='ignore', invalid='ignore'):
                native_times = t0+np.arange(len(values)+1, dtype=np.float64)*dt
            if not np.isfinite(native_times).all() or np.any(np.diff(native_times) <= 0):
                raise ValueError('Native örnek zamanları float64 ile ayrılamıyor.')
            checked_time_grids.add(time_grid)
        if masks is not None:
            mask = masks[index]
            if not isinstance(mask, np.ndarray) or mask.dtype.kind != 'b' or mask.shape != values.shape:
                raise ValueError('Geçerlilik maskesi aynı boyutta boolean NumPy dizisi olmalı.')
    multipliers, details = [], []
    curves = {}
    last_combination = last_summary = None
    has_array_mask = any(np.ma.isMaskedArray(a) for a in samples)
    blocks = (_agc_blocks(samples, traces, centers, shared_reference, refs_by_group, p, cancel)
              if agc and masks is None and not has_array_mask else None)
    for index, (values, trace, center) in enumerate(zip(samples, traces, centers)):
        if cancel is not None and cancel.is_set():
            raise InterruptedError('Önizleme iptal edildi.')
        group = acquisition_group(trace) if refs_by_group else None
        ref = refs_by_group[group] if refs_by_group else shared_reference
        epsilon = floors.get(ref)
        prepared = next(blocks) if blocks is not None else None
        if prepared is not None:
            base = valid_base = prepared[0]
            all_valid = True
        else:
            raw = np.asarray(values, dtype=np.float64)
            valid = np.isfinite(raw)
            if np.ma.isMaskedArray(values):
                valid &= ~np.ma.getmaskarray(values)
            if masks is not None:
                valid &= masks[index]
            with np.errstate(over='ignore', invalid='ignore'):
                base = raw-float(center)
            all_valid = valid.all()
            valid_base = base if all_valid else base[valid]
            if not np.isfinite(valid_base).all():
                raise ValueError('DC çıkarımı float64 aralığını aşıyor; gain uygulanmadı.')
        begin, end = 0, len(values)
        status, statistic, balance_nominal, balance_log, balance_effective = 'off', None, 1., 0., 1.
        balance_limited = False
        if p.gate_seconds is not None:
            start, stop = p.gate_seconds
            begin = ceil_sample(start, trace.t0, trace.dt)
            end = ceil_sample(stop, trace.t0, trace.dt)
            # Exact gate is never quietly intersected with the loaded preview.
            outside = begin < 0 or end > len(values) or start < trace.t0 or stop > trace.t0+len(values)*trace.dt
        else:
            outside = False
        requested_count = end-begin
        local_start = max(0, min(len(values), begin))
        local_stop = max(local_start, min(len(values), end))
        local_valid = slice(None) if all_valid else valid[local_start:local_stop]
        valid_count = local_stop - local_start if all_valid else int(local_valid.sum())
        valid_fraction = valid_count/requested_count if requested_count > 0 else 0.
        if balancing:
            if ref is None:
                status = 'reference_unavailable'
            elif outside:
                status = 'insufficient_loaded_coverage'
            elif valid_count < p.minimum_valid_samples or valid_fraction < p.minimum_valid_fraction:
                status = 'insufficient_valid'
            else:
                statistic = _statistic(base[begin:end][local_valid], p.balance_mode, p.quantile_percent)
                if not math.isfinite(statistic):
                    raise ValueError('İz istatistiği float64 aralığını aşıyor.')
                if statistic <= epsilon:
                    status = 'unscalable'
                else:
                    balance_log = math.log(p.target_level)+math.log(ref)-math.log(statistic)
                    bounded, flag = _bounded(np.float64(balance_log))
                    balance_effective, balance_limited = float(bounded), bool(flag)
                    balance_nominal = _finite_nominal(balance_log)
                    status = 'gain_limited' if balance_limited else 'ready'
        if p.curve_mode == 'off':
            curve, curve_log, curve_limited, floor_count = 1., 0., 0, 0
            curve_min = curve_max = 1.
        else:
            curve_key = len(values), float(trace.dt), float(trace.t0) if p.anchor_mode == 'record_time' else None
            if curve_key not in curves:
                if len(curves) >= 8:
                    curves.pop(next(iter(curves)))
                curves[curve_key] = _curve(trace, len(values), p)
            curve, curve_log, curve_limited, floor_count = curves[curve_key]
            curve_min, curve_max = float(curve.min()), float(curve.max())
        agc_details = None
        if agc:
            if prepared is None:
                combined, agc_details = _agc_coefficients(base, valid, ref, trace.dt, p, cancel)
            else:
                combined, agc_details = prepared[1:]
            compound_limited = None
        else:
            combination_key = (len(values), curve_key if p.curve_mode != 'off' else None, balance_effective, fixed)
            if last_combination is not None and last_combination[0] == combination_key:
                combined, compound_limited = last_combination[1:]
            else:
                with np.errstate(over='ignore', invalid='ignore'):
                    combined_log = math.log(fixed)+math.log(balance_effective)+np.log(curve)
                combined, compound_limited = _bounded(combined_log)
                last_combination = combination_key, combined, compound_limited
        if np.ndim(combined) == 0:
            combined = float(combined)
            combined_limited_count = len(values) if bool(compound_limited) else 0
            minimum = maximum = combined
            coefficient_hash = hashlib.sha256(np.float64(combined).tobytes()).hexdigest()
        else:
            combined.setflags(write=False)
            if not agc and last_summary is not None and last_summary[0] is combined:
                combined_limited_count, minimum, maximum, coefficient_hash = last_summary[1:]
            else:
                combined_limited_count = (agc_details['limited_samples'] if agc else int(np.count_nonzero(compound_limited)))
                minimum, maximum = float(combined.min()), float(combined.max())
                coefficient_hash = hashlib.sha256(combined.tobytes()).hexdigest()
                last_summary = combined, combined_limited_count, minimum, maximum, coefficient_hash
        with np.errstate(over='ignore', invalid='ignore'):
            product = valid_base * (combined if all_valid or np.isscalar(combined) else combined[valid])
        if not np.isfinite(product).all():
            raise ValueError('Örnek × gain float64 aralığını aşıyor; aday atomik reddedildi.')
        multipliers.append(combined)
        details.append({
            'page_trace_index': index, 'trace_number': int(trace.number),
            'channel_set': int(trace.channel_set), 'native_t0_s': float(trace.t0),
            'native_dt_s': float(trace.dt), 'loaded_sample_count': len(values),
            'header_sample_count': int(trace.nsamples), 'loaded_scope_truncated': len(values) < trace.nsamples,
            'dc_center': float(center), 'sample_start': begin, 'sample_stop': end,
            'requested_native_count': requested_count, 'valid_count': valid_count,
            'invalid_or_masked_count': local_stop-local_start-valid_count,
            'valid_fraction': valid_fraction, 'balance_status': status, 'statistic': statistic,
            'statistic_floor': epsilon, 'balance_factor_nominal': balance_nominal,
            'balance_log_gain_nominal': balance_log, 'balance_factor_effective': balance_effective,
            'balance_limited': balance_limited,
            'time_curve': {'gain_min': curve_min, 'gain_max': curve_max,
                           'log_gain_nominal_min': float(np.min(curve_log)),
                           'log_gain_nominal_max': float(np.max(curve_log)),
                           'floor_samples': floor_count, 'limited_samples': curve_limited},
            'combined_gain_min': minimum, 'combined_gain_max': maximum,
            'gain_limited_samples': combined_limited_count,
            'coefficient_sha256': coefficient_hash,
        })
        if group is not None:
            details[-1].update(scan_type=group[0], channel_type=group[2], group_reference=ref)
        if agc:
            details[-1]['agc'] = agc_details
    report = {
        'algorithm_version': AGC_VERSION if agc else ALGORITHM_VERSION, 'branch': 'display', 'processing_input': False,
        'parameters': gain_parameters_dict(p), 'fixed_factor': fixed, 'fixed_db': factor_to_db(fixed),
        'reference': {'value': shared_reference, 'stage': 'post_band_selected_DC_pre_gain',
                      'scope': 'caller_supplied_compatible_loaded_page_or_locked_reference',
                      'recomputed_after_gain': False},
        'input_scope': 'loaded_full_resolution_samples_not_display_decimation',
        'unit_component_scale_state': 'caller_owned; physical unit/calibration/orientation not inferred',
        'amplitude_state': ('display_local_agc' if agc else 'relative_normalized' if p.balance_mode != 'off' else
                            'display_time_scaled' if p.curve_mode != 'off' else 'display_fixed_scaled'),
        'mask_scope': ('finite_plus_explicit_validity' if masks is not None else
                       'finite_plus_numpy_mask' if has_array_mask else 'finite_only_no_exclusion_engine'),
        'record_time_compatible': bool(record_time_compatible),
        'limits': {'minimum': GAIN_MIN, 'maximum': GAIN_MAX,
                   'order': 'bound_balance_then_time_then_compound_including_fixed',
                   'engineering_limits_not_field_thresholds': True},
        'per_trace': details, 'time_axis_unchanged': True, 'source_buffers_unchanged': True,
        'spectra_input_unchanged': True, 'physical_calibration_applied': False,
        'AVO_verified': False, 'time_curve_preserves_spectrum_or_phase': False,
        'display_clip': 'renderer_owned_separate_from_gain_limiter',
        'source_refs': ['R19', 'R20', 'R21', 'R22', 'R23', 'R24', 'R25'],
    }
    if refs_by_group:
        report['reference'].update(scope='loaded_page_acquisition_group_p98',
            groups=[dict(scan_type=scan, channel_set=channel_set, channel_type=channel_type, value=value)
                    for (scan, channel_set, channel_type), value in refs_by_group.items()])
    if agc:
        report['agc'] = dict(method=p.agc_mode, window_ms=p.agc_window_ms, maximum_gain=p.agc_max_gain,
                             target_reference_multiple=AGC_TARGET, floor_reference_multiple=AGC_FLOOR,
                             minimum_valid_samples=AGC_MIN_SAMPLES, reference_available=any(value is not None for value in references),
                             edge_policy='clip_window_to_contiguous_valid_run',
                             limited_samples=sum(t['agc']['limited_samples'] for t in details),
                             neutral_valid_samples=sum(t['agc']['neutral_valid_samples'] for t in details))
        report['limits'].update(maximum=p.agc_max_gain, order='local_statistic_then_coefficient_limits')
    return GainResult(tuple(multipliers), report)
