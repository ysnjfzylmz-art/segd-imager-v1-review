"""Native-grid, forward/backward SOS filters for display inspection."""
from dataclasses import asdict, dataclass
import math

import numpy as np
import scipy
from scipy import signal

from segd_imager.render.display import bandpass_display, cosine_response, display_samples_with_gaps, validate_band
from segd_imager.render.trace_identity import native_blocks


VERSION = 'display-field-sos-1'
CHAIN_VERSION = 'display-filter-chain-1'
FILTER_NAMES = {
    'lowpass': 'Low-pass',
    'highpass': 'High-pass',
    'bandpass': 'Band-pass',
    'narrowband': 'Narrowband',
    'notch': 'Notch',
    'cosine': 'Cosine Bandpass',
    'dc': 'DC Removal (Mean)',
}
EDGE = 1
UNFILTERED = 2


@dataclass(frozen=True)
class FieldFilter:
    mode: str
    frequencies_hz: tuple[float, ...]
    order: int | None = None
    q: float | None = None

    def label(self):
        frequencies = self.frequencies_hz
        name = FILTER_NAMES.get(self.mode, 'Bilinmeyen filtre')
        if self.mode == 'cosine':
            return name + ' · ' + '/'.join(f'{value:g}' for value in frequencies) + ' Hz'
        if self.mode == 'notch' and len(frequencies) == 1 and self.q is not None:
            return f'Notch · {frequencies[0]:g} Hz · Q={self.q:g}'
        if self.mode == 'narrowband' and len(frequencies) == 2 and self.order is not None:
            return f'{name} · {frequencies[0]:g} Hz · BW={frequencies[1]:g} Hz · N={self.order}'
        corners = '–'.join(f'{value:g}' for value in frequencies)
        return f'{name} · {corners} Hz · N={self.order}' if frequencies and self.order is not None else name


@dataclass(frozen=True)
class FilterRecipe:
    first: FieldFilter | None = None
    second: FieldFilter | None = FieldFilter('dc', ())

    @property
    def spectral(self):
        return tuple(step for step in (self.first, self.second) if step is not None and step.mode != 'dc')

    @property
    def center_dc(self):
        return any(step is not None and step.mode == 'dc' for step in (self.first, self.second))


def validate_recipe(recipe: FilterRecipe):
    first, second = recipe.first, recipe.second
    for step in (first, second):
        if step is not None:
            _validate_parameters(step)
    if first is None or second is None:
        return
    if first.mode == 'dc':
        raise ValueError('DC Removal tek başına veya 2. filtre olarak kullanılabilir.')
    if second.mode == 'dc':
        return
    if first.mode == second.mode == 'notch':
        if first.frequencies_hz[0] == second.frequencies_hz[0]:
            raise ValueError('İki Notch için farklı merkez frekansları seçin.')
        return
    if 'notch' in (first.mode, second.mode):
        return
    if {first.mode, second.mode} == {'lowpass', 'highpass'}:
        high, low = (first, second) if first.mode == 'highpass' else (second, first)
        if high.frequencies_hz[0] < low.frequencies_hz[0]:
            return
        raise ValueError('High-pass kesimi Low-pass kesiminden düşük olmalı.')
    raise ValueError('Bu iki bant şekillendirme filtresi birlikte seçilemez. Birini Off, Notch veya son sırada DC Removal olarak seçin.')


def _validate_parameters(settings):
    mode, frequencies = settings.mode, settings.frequencies_hz
    expected = {'dc': 0, 'cosine': 4, 'bandpass': 2, 'narrowband': 2}.get(mode, 1)
    if mode not in FILTER_NAMES or len(frequencies) != expected:
        raise ValueError('Filtre türüne uygun frekans değerleri gerekli.')
    if not all(math.isfinite(value) and value > 0 for value in frequencies):
        raise ValueError('Frekanslar sonlu ve pozitif olmalı.')
    if mode == 'cosine' and any(left >= right for left, right in zip(frequencies, frequencies[1:])):
        raise ValueError('Cosine Bandpass için f1 < f2 < f3 < f4 gerekli.')
    if mode == 'bandpass' and frequencies[0] >= frequencies[1]:
        raise ValueError('Alt kesim üst kesimden küçük olmalı.')
    if mode == 'narrowband' and frequencies[0] <= frequencies[1] / 2:
        raise ValueError('Narrowband alt kesimi pozitif olmalı.')
    if mode == 'notch':
        if settings.q is None or not math.isfinite(settings.q) or settings.q <= 0:
            raise ValueError('Notch Q pozitif ve sonlu olmalı.')
    elif mode not in ('dc', 'cosine') and (type(settings.order) is not int or not 1 <= settings.order <= 8):
        raise ValueError('Butterworth derecesi 1–8 arasında tam sayı olmalı.')


@dataclass(frozen=True)
class FilterDesign:
    sos: np.ndarray
    sampling_hz: float
    pad_samples: int
    response_points_hz: tuple[float, ...]


@dataclass(frozen=True)
class CosineDesign:
    sampling_hz: float
    pad_samples: int
    response_points_hz: tuple[float, ...]


StageDesign = FilterDesign | CosineDesign


@dataclass
class FilteredTrace:
    values: np.ndarray
    flags: np.ndarray
    applied_segments: int
    short_samples: int
    failed_samples: int
    missing_samples: int


@dataclass
class FilteredPreview:
    traces: list[FilteredTrace]
    designs: dict[float, StageDesign | tuple[StageDesign, ...]]
    status: dict


def design_filter(settings: FieldFilter, dt: float) -> StageDesign:
    if dt is None or not math.isfinite(dt) or dt <= 0 or not math.isfinite(1 / dt):
        raise ValueError('Pozitif ve bilinen örnekleme aralığı (s) gerekli.')
    fs = 1 / dt
    nyquist = fs / 2
    mode = settings.mode
    frequencies = settings.frequencies_hz
    _validate_parameters(settings)
    if mode == 'cosine':
        return CosineDesign(fs, validate_band(dt, frequencies), frequencies)
    if mode == 'dc':
        raise ValueError('DC Removal çizim merkezlemesidir; SOS tasarımı yoktur.')
    corners = frequencies
    if mode == 'narrowband':
        center, width = frequencies
        corners = (center - width / 2, center + width / 2)
    if not all(0 < f < nyquist for f in corners):
        raise ValueError(f'0 < frekans < Nyquist ({nyquist:g} Hz) gerekli.')

    if mode == 'notch':
        q = settings.q
        width = corners[0] / q
        if not 0 < width < nyquist:
            raise ValueError(f'Notch için f₀/Q bant genişliği 0 ile Nyquist ({nyquist:g} Hz) arasında olmalı.')
        b, a = signal.iirnotch(corners[0], q, fs=fs)
        sos = np.array([np.r_[b, a]])
    else:
        kind = 'bandpass' if mode == 'narrowband' else mode
        sos = signal.butter(settings.order, corners if len(corners) == 2 else corners[0],
                            btype=kind, fs=fs, output='sos')
    if not np.isfinite(sos).all():
        raise ValueError('Bu ayarlarla sonlu SOS katsayıları oluşturulamadı.')
    _, poles, _ = signal.sos2zpk(sos)
    if np.any(np.abs(poles) >= 1.):
        raise ValueError('Bu ayarlarla kararlı bir IIR filtresi oluşturulamadı.')
    # Same odd-extension length as scipy.signal.sosfiltfilt's default.
    origin_pairs = min(np.count_nonzero(sos[:, 2] == 0), np.count_nonzero(sos[:, 5] == 0))
    pad = int(3 * (2 * len(sos) + 1 - origin_pairs))
    return FilterDesign(sos, fs, pad, tuple(sorted(set(corners + frequencies[:1]))))


def response_amplitude(design: StageDesign, frequencies_hz):
    """Return the combined amplitude ratio, before DC, gain and clipping."""
    if isinstance(design, CosineDesign):
        return cosine_response(np.asarray(frequencies_hz), design.response_points_hz)
    _, response = signal.freqz_sos(design.sos, worN=frequencies_hz, fs=design.sampling_hz)
    return np.abs(response) ** 2


def filter_trace(values, design: FilterDesign | None) -> FilteredTrace:
    source = display_samples_with_gaps(values)
    if source.ndim != 1:
        raise ValueError('Tek boyutlu iz gerekli.')
    output = np.full(source.shape, np.nan)
    flags = np.zeros(source.shape, dtype=np.uint8)
    finite = np.isfinite(source)
    applied = short = failed = 0
    if design is None:
        flags[finite] = UNFILTERED
        failed = int(np.count_nonzero(finite))
    else:
        boundaries = np.flatnonzero(np.diff(np.r_[False, finite, False]))
        pad = design.pad_samples
        for begin, end in zip(boundaries[::2], boundaries[1::2]):
            if end - begin <= pad + 1:
                flags[begin:end] = UNFILTERED
                short += end - begin
                continue
            with np.errstate(over='ignore', invalid='ignore'):
                filtered = signal.sosfiltfilt(design.sos, source[begin:end], padtype='odd', padlen=pad)
            if not np.isfinite(filtered).all():
                flags[begin:end] = UNFILTERED
                failed += end - begin
                continue
            output[begin:end] = filtered
            flags[begin:min(end, begin + pad)] = EDGE
            flags[max(begin, end - pad):end] = EDGE
            applied += 1
    output.setflags(write=False)
    flags.setflags(write=False)
    return FilteredTrace(output, flags, applied, int(short), int(failed), int(source.size - np.count_nonzero(finite)))


def _filter_stages(values, designs, dt):
    values = display_samples_with_gaps(values)
    shown = values
    short = 0
    for design in designs:
        if isinstance(design, CosineDesign):
            result = bandpass_display(shown, dt, design.response_points_hz)
            short += result.skipped_samples
        else:
            result = filter_trace(shown, design)
            short += result.short_samples
        shown = result.values

    original, available = np.isfinite(values), np.isfinite(shown)
    flags = np.zeros(shown.shape, dtype=np.uint8)
    unfiltered = original & ~available
    flags[unfiltered] = UNFILTERED
    pad = sum(design.pad_samples for design in designs)
    boundaries = np.flatnonzero(np.diff(np.r_[False, available, False]))
    for begin, end in zip(boundaries[::2], boundaries[1::2]):
        flags[begin:min(end, begin + pad)] = EDGE
        flags[max(begin, end - pad):end] = EDGE
    flags.setflags(write=False)
    missing = values.size - int(np.count_nonzero(original))
    return FilteredTrace(shown, flags, len(boundaries) // 2, short,
                         int(np.count_nonzero(unfiltered)) - short, missing)


def _filter_block(rows, design, dt):
    """Same SOS recurrence per time axis, with independent per-trace endpoints."""
    stages = design if isinstance(design, tuple) else (design,)
    if (len(rows) > 1 and all(isinstance(stage, FilterDesign) for stage in stages)
            and all(len(rows[0]) > stage.pad_samples + 1 for stage in stages)):
        data = np.stack([display_samples_with_gaps(row) for row in rows])
        if data.ndim != 2:
            raise ValueError('Tek boyutlu iz gerekli.')
        for stage in stages:
            if not np.isfinite(data).all():
                break
            with np.errstate(over='ignore', invalid='ignore'):
                data = signal.sosfiltfilt(stage.sos, data, axis=-1, padtype='odd',
                                          padlen=stage.pad_samples)
        else:
            if np.isfinite(data).all():
                pad = sum(stage.pad_samples for stage in stages)
                flags = np.zeros(data.shape, dtype=np.uint8)
                flags[:, :pad] = flags[:, -pad:] = EDGE
                data.setflags(write=False)
                flags.setflags(write=False)
                return [FilteredTrace(row, mark, 1, 0, 0, 0) for row, mark in zip(data, flags)]
    # Preserve finite-run boundaries, short/failed counts and chain semantics.
    if isinstance(design, (tuple, CosineDesign)):
        return [_filter_stages(row, stages, dt) for row in rows]
    return [filter_trace(row, design) for row in rows]


def filter_preview(preview, settings: FieldFilter | tuple[FieldFilter, ...], *, cancel=None) -> FilteredPreview:
    chained = isinstance(settings, tuple)
    if chained:
        if len(settings) != 2 or any(step.mode == 'dc' for step in settings):
            raise ValueError('Frekans zinciri iki spektral filtre gerektirir.')
        validate_recipe(FilterRecipe(*settings))
    designs, errors = {}, {}
    results = []
    empty = invalid_rate = 0
    for first, stop in native_blocks(preview.traces, preview.samples):
        if cancel is not None and cancel.is_set():
            raise InterruptedError('Önizleme iptal edildi.')
        trace = preview.traces[first]
        if not trace.timing_known or not len(preview.samples[first]):
            results.append(filter_trace((), None))
            empty += 1
            continue
        dt = trace.dt
        if dt not in designs and dt not in errors:
            try:
                if chained:
                    designs[dt] = tuple(design_filter(stage, dt) for stage in settings)
                else:
                    designs[dt] = design_filter(settings, dt)
            except ValueError as error:
                errors[dt] = str(error)
        design = designs.get(dt)
        if design is None:
            invalid_rate += stop - first
        results.extend(_filter_block(preview.samples[first:stop], design, dt))
    applied = sum(result.applied_segments for result in results)
    skipped = sum(result.short_samples + result.failed_samples for result in results)
    error = None
    if not applied:
        error = next(iter(errors.values()), 'Filtre için yeterli kesintisiz sonlu örnek yok.')
    if chained:
        description = dict(algorithm_version=CHAIN_VERSION, stages=[asdict(stage) for stage in settings],
                           label=' → '.join(stage.label() for stage in settings),
                           padding='per_stage', phase='per_stage_zero_phase_design')
    else:
        cosine = settings.mode == 'cosine'
        description = dict(algorithm_version='display-cosine-band-1' if cosine else VERSION,
                           parameters=asdict(settings), label=settings.label(),
                           padding='reflect' if cosine else 'odd',
                           phase='real_nonnegative_dft' if cosine else 'forward_backward')
    groups = []
    for dt, design in sorted(designs.items()):
        pad = sum(stage.pad_samples for stage in design) if isinstance(design, tuple) else design.pad_samples
        groups.append(dict(sampling_hz=1 / dt, nyquist_hz=.5 / dt, pad_samples=pad))
    status = dict(**description, scipy_version=scipy.__version__, input_scope='loaded_full_resolution_trace_segments',
                  truncated_preview=bool(preview.truncated_samples), sampling_groups=groups,
                  design_errors=list(dict.fromkeys(errors.values())), invalid_rate_traces=invalid_rate,
                  empty_or_untimed_traces=empty, applied_segments=applied, skipped_samples=skipped,
                  short_samples=sum(result.short_samples for result in results),
                  missing_samples=sum(result.missing_samples for result in results), error=error)
    return FilteredPreview(results, designs, status)
