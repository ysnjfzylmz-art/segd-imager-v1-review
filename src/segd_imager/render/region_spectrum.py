"""Bounded, float64 ROI power spectra of full-resolution decoded samples.

roi-spectrum-4 computes one Hann-windowed, demeaned periodogram per trace
and averages the linear PSDs. It never stacks waveforms, calibrates samples,
resamples, zero pads, fills gaps, or applies display gain/clip/P98 scaling.
The normalization follows SciPy's inspected Spectral Analysis equations:
https://docs.scipy.org/doc/scipy/tutorial/signal.html#spectral-analysis
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import numpy as np

from segd_imager.io.segd.reader import Preview
from segd_imager.render.display import display_samples_with_gaps, validate_band
from segd_imager.render.field_filter import EDGE, UNFILTERED
from segd_imager.render.preview_limits import ALL_TRACES_PREVIEW_LIMITS
from segd_imager.render.sample_grid import ceil_sample as _ceil_sample
from segd_imager.render.trace_identity import acquisition_group, trace_identity


ALGORITHM_VERSION = 'roi-spectrum-4'
MIN_SAMPLES = 16
MAX_FFT_SAMPLES = ALL_TRACES_PREVIEW_LIMITS.preview_samples
MAX_TRACES = ALL_TRACES_PREVIEW_LIMITS.preview_traces
MAX_SOURCE_BYTES = ALL_TRACES_PREVIEW_LIMITS.preview_bytes
DB_FLOOR = -120.0


@dataclass(frozen=True)
class RegionSelection:
    """Time gate on native sample centers and page-local trace edges [start, stop)."""

    time_start: float
    time_end: float
    trace_start: int
    trace_stop: int
    right_time_shift_s: float = 0.
    include_time_end: bool = False

    def time_bounds_at(self, trace_position):
        if not self.right_time_shift_s:
            return self.time_start, self.time_end
        fraction = (trace_position - self.trace_start) / (self.trace_stop - self.trace_start)
        shift = fraction * self.right_time_shift_s
        return self.time_start + shift, self.time_end + shift

    def sample_bounds(self, t0, dt, *, trace_position=None):
        """Return unclipped [start, stop) native indices for this time gate."""
        if not isinstance(self.include_time_end, bool):
            raise ValueError('Bitiş örneği seçimi mantıksal değer gerektirir.')
        if self.right_time_shift_s and trace_position is None:
            raise ValueError('Eğimli pencere için iz konumu gerekli.')
        start, end = self.time_bounds_at(trace_position)
        return (_ceil_sample(start, t0, dt),
                _ceil_sample(end, t0, dt, inclusive_end=self.include_time_end))


@dataclass(frozen=True)
class RegionSpectrumResult:
    frequencies: np.ndarray
    raw_psd: np.ndarray
    shown_psd: np.ndarray | None
    raw_db: np.ndarray | None
    shown_db: np.ndarray | None
    metadata: dict


def _array(values, *, name):
    """Inspect shape/budget before any float64 materialization or FFT."""
    if not isinstance(values, np.ndarray) or values.ndim != 1:
        raise ValueError(f'{name}: tek boyutlu NumPy örnek dizisi gerekli.')
    if values.dtype.kind not in 'fiu' or np.iscomplexobj(values):
        raise ValueError(f'{name}: gerçek sayısal örnekler gerekli.')
    if len(values) > MAX_FFT_SAMPLES:
        raise ValueError(f'{name}: örnek bütçesi {MAX_FFT_SAMPLES} aşıldı.')
    return values


def _missing(values):
    if np.ma.isMaskedArray(values) and np.ma.getmaskarray(values).any():
        return 'masked_samples'
    if not np.isfinite(np.asarray(values)).all():
        return 'nonfinite_samples'
    return None


def _periodogram(values, window, dt):
    source = np.asarray(values, dtype=np.float64)
    with np.errstate(over='ignore', invalid='ignore', under='ignore'):
        transformed = np.fft.rfft((source-source.mean())*window)
        result = (transformed.real**2+transformed.imag**2)*dt/float(window@window)
        # DC and an even-length Nyquist have no separate negative counterpart.
        result[1:-1 if len(source) % 2 == 0 else None] *= 2.
    if not np.isfinite(result).all():
        raise ValueError('Spektrum float64 aralığını aşıyor; ölçek varsayılmadı.')
    return result


def _readonly(values):
    values.setflags(write=False)
    return values


def _sample_span(trace, dt, begin, end):
    return {
        'sample_start': int(begin), 'sample_stop': int(end),
        'source_sample_start': int(trace.source_sample_start + begin),
        'source_sample_stop': int(trace.source_sample_start + end),
        'samples': int(end - begin), 'time_start_s': float(trace.t0 + begin * dt),
        'last_sample_time_s': float(trace.t0 + (end - 1) * dt) if end > begin else None,
        'time_end_exclusive_s': float(trace.t0 + end * dt),
    }


def _legacy_edge_indices(raw, begin, end, pad):
    # A raw contributor has a contiguous finite gate. Find the ends of
    # its containing finite run to define the legacy cosine taper guards.
    raw = display_samples_with_gaps(raw)
    left_bad = np.flatnonzero(~np.isfinite(raw[:begin]))
    right_bad = np.flatnonzero(~np.isfinite(raw[end:]))
    run_begin = int(left_bad[-1]) + 1 if left_bad.size else 0
    run_end = end + int(right_bad[0]) if right_bad.size else len(raw)
    indices = np.arange(begin, end)
    return (indices < run_begin + pad) | (indices >= run_end - pad)


def _comparison_span(preview, display_samples, contributors, count, flags, legacy_corners, cancel):
    if display_samples is None or len(display_samples) != len(preview.samples):
        raise ValueError('Görüntü dalı eksik veya iz sayısı uyumsuz.')
    if flags is not None and len(flags) != len(preview.samples):
        raise ValueError('Filtre örnek işaretleri yüklenen izlerle uyuşmuyor.')
    valid = np.ones(count, dtype=bool)
    edge_count = bypassed_count = 0
    for j, begin, end in contributors:
        _check_cancel(cancel)
        values = _array(display_samples[j], name='Görüntü verisi')
        if len(values) != len(preview.samples[j]):
            raise ValueError('Görüntü dalının örnek sayısı ham veriyle uyuşmuyor.')
        if flags is not None:
            trace_flags = flags[j]
            if trace_flags.ndim != 1 or trace_flags.shape != values.shape:
                raise ValueError('Filtre örnek işaretleri iz boyutuyla uyuşmuyor.')
            selected_flags = trace_flags[begin:end]
            edge_count += int(np.count_nonzero(selected_flags == EDGE))
            bypassed_count += int(np.count_nonzero(selected_flags == UNFILTERED))
            valid &= selected_flags == 0
        elif legacy_corners is not None:
            pad = validate_band(preview.traces[j].dt, legacy_corners)
            edges = _legacy_edge_indices(preview.samples[j], begin, end, pad)
            edge_count += int(np.count_nonzero(edges))
            valid &= ~edges
        reason = _missing(values[begin:end])
        if reason:
            if flags is None and legacy_corners is None:
                raise ValueError(f'Görüntü dalı: iz {j+1}, {reason}; ortak katkı kümesi korunuyor.')
            valid &= ~np.ma.getmaskarray(values[begin:end]) & np.isfinite(np.asarray(values[begin:end]))
    runs = np.flatnonzero(np.diff(np.r_[False, valid, False]))
    lengths = runs[1::2] - runs[::2]
    position = 2 * int(lengths.argmax()) if lengths.size else None
    span = tuple(map(int, runs[position:position + 2])) if position is not None else (0, 0)
    return span, edge_count, bypassed_count


def _check_cancel(cancel):
    if cancel is not None and cancel.is_set():
        raise InterruptedError('Spektrum analizi iptal edildi.')


def _mean_psd(samples, contributors, window, dt, cancel):
    total = np.zeros(len(window) // 2 + 1, dtype=np.float64)
    # Divide before accumulation to keep the running total within source range.
    for j, begin, end in contributors:
        _check_cancel(cancel)
        total += _periodogram(samples[j][begin:end], window, dt)/len(contributors)
    return total


def spectrum_reference_db(values, reference, *, power=True):
    if values is None or reference is None:
        return None
    # Difference of logs avoids overflow in ratio for extreme magnitudes.
    with np.errstate(divide='ignore'):
        factor = 10 if power else 20
        return _readonly(np.maximum(factor*(np.log10(values)-math.log10(reference)), DB_FLOOR))


def trace_amplitude_spectra(result):
    """Convert a single Hann periodogram to coherent-gain-corrected peak amplitude."""
    if result.metadata['used_trace_count'] != 1:
        raise ValueError('Genlik spektrumu tek iz gerektirir.')
    enbw = math.sqrt(result.metadata['window_enbw_hz'])
    def amplitude(psd):
        if psd is None:
            return None
        values = np.sqrt(psd) * enbw
        # Interior positive frequencies have a separate negative counterpart.
        even = result.metadata['samples_per_trace'] % 2 == 0
        values[1:-1 if even else None] *= math.sqrt(2)
        return _readonly(values)
    return amplitude(result.raw_psd), amplitude(result.shown_psd)


def analyze_region(preview: Preview, display_samples, region: RegionSelection,
                   display_error=None, *, group=None, display_flags=None,
                   legacy_band_corners=None, cancel=None) -> RegionSpectrumResult:
    """Average compatible periodograms from an explicit time/trace region.

    A tilted gate follows the original samples at each trace center. It skips
    clipped/incomplete gates and trims valid slices to the same native length.
    Compared branches use a common contiguous run of native samples. No input
    samples are shifted or filled.
    """
    if not isinstance(region, RegionSelection):
        raise ValueError('Açık bir RegionSelection gerekli.')
    if not all(isinstance(v, (float, int, np.floating, np.integer)) and
               not isinstance(v, (bool, np.bool_)) and math.isfinite(v)
               for v in (region.time_start, region.time_end, region.right_time_shift_s)):
        raise ValueError('Sonlu başlangıç, bitiş ve sağ kenar zaman kayması gerekli.')
    if not isinstance(region.include_time_end, bool):
        raise ValueError('Bitiş örneği seçimi mantıksal değer gerektirir.')
    _check_cancel(cancel)
    tilted = region.right_time_shift_s != 0.
    if region.time_start >= region.time_end:
        raise ValueError('Başlangıç zamanı bitişten küçük olmalı.')
    if not all(isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_))
               for v in (region.trace_start, region.trace_stop)):
        raise ValueError('İz sınırları tam sayı olmalı.')
    if preview is None or not preview.samples or len(preview.samples) != len(preview.traces):
        raise ValueError('Tutarlı, yüklenmiş tam çözünürlüklü önizleme gerekli.')
    if len(preview.samples) > MAX_TRACES:
        raise ValueError(f'İz bütçesi {MAX_TRACES} aşıldı.')
    if not 0 <= region.trace_start < region.trace_stop <= len(preview.samples):
        raise ValueError('İz aralığı yüklenmiş sayfanın dışında veya boş.')
    # Bound the loaded source as well as the ROI before any new sample buffers.
    total_bytes = 0
    for values in preview.samples:
        _check_cancel(cancel)
        _array(values, name='Ham veri')
        total_bytes += values.nbytes
        if total_bytes > MAX_SOURCE_BYTES:
            raise ValueError('Önizleme bellek bütçesi aşıldı.')

    traces = preview.traces[region.trace_start:region.trace_stop]
    groups = tuple(dict.fromkeys(acquisition_group(trace) for trace in traces))
    if group is None:
        if len(groups) != 1:
            raise ValueError('Farklı scan type / channel set / channel type grupları var. Spektrum için bir grup seçin.')
        group = groups[0]
    if group not in groups:
        raise ValueError('Seçilen tarama grubu analiz bölgesinde yok.')
    group_trace_count = sum(acquisition_group(trace) == group for trace in traces)
    first_timed = next((trace for trace in traces if trace.timing_known and acquisition_group(trace) == group), None)
    if first_timed is None:
        raise ValueError('Seçili bölgede başlangıç zamanı bilinen iz yok.')
    dt, channel_set, channel_type = first_timed.dt, first_timed.channel_set, first_timed.channel_type
    if not math.isfinite(dt) or dt <= 0 or not math.isfinite(1/dt):
        raise ValueError('Bilinen, pozitif dt gerekli.')
    descriptors, contributors, skipped = [], [], []
    first_time = count = None
    for j in range(region.trace_start, region.trace_stop):
        _check_cancel(cancel)
        trace, values = preview.traces[j], preview.samples[j]
        if acquisition_group(trace) != group or not trace.timing_known:
            reason = 'different_acquisition_group' if acquisition_group(trace) != group else 'unknown_trace_start'
            descriptors.append({**trace_identity(trace), 'page_trace_index': int(j),
                                'loaded_samples': int(len(values)),
                                'record_samples': int(trace.nsamples), 'used': False, 'skip_reason': reason})
            skipped.append({'page_trace_index': int(j), 'reason': reason})
            continue
        if not math.isfinite(trace.dt) or trace.dt <= 0 or not math.isclose(trace.dt, dt, rel_tol=1e-12, abs_tol=0):
            raise ValueError('Birleşik spektrum için aynı dt gerekli; yeniden örnekleme yapılmadı.')
        if not math.isfinite(trace.t0):
            raise ValueError('Bilinen, sonlu iz başlangıç zamanı gerekli.')
        if trace.t0+dt <= trace.t0 or not math.isfinite(trace.t0+len(values)*dt):
            raise ValueError('Örnek zamanları float64 ile çözümlenemiyor.')
        if len(values) > trace.nsamples:
            raise ValueError('Yüklenmiş örnek sayısı iz başlığı ile tutarsız.')
        requested_start, requested_stop = region.sample_bounds(trace.t0, dt, trace_position=j + .5)
        begin = max(0, min(len(values), requested_start))
        end = max(0, min(len(values), requested_stop))
        n = end - begin
        if n and (not math.isfinite(n * dt) or n * dt <= 0):
            raise ValueError('Seçili örnek süresi float64 aralığını aşıyor.')
        reason = None
        if tilted:
            if begin != requested_start or end != requested_stop:
                reason = 'tilted_gate_outside_loaded_samples'
            elif n < MIN_SAMPLES:
                reason = 'short_tilted_gate'
        else:
            if n < MIN_SAMPLES:
                raise ValueError(f'Spektrum için iz başına en az {MIN_SAMPLES} seçili örnek gerekli.')
            start_time = trace.t0 + begin * dt
            if count is None:
                count, first_time = n, start_time
            elif n != count or not math.isclose(start_time, first_time, rel_tol=0, abs_tol=dt * 1e-8):
                raise ValueError('İzlerin seçili örnek zamanları/sayıları uyuşmuyor; enterpolasyon yapılmadı.')
        reason = reason or _missing(values[begin:end])
        item = {**trace_identity(trace), **_sample_span(trace, dt, begin, end), 'page_trace_index': int(j),
                'loaded_samples': int(len(values)), 'record_samples': int(trace.nsamples),
                'clipped_to_loaded': begin != requested_start or end != requested_stop,
                'used': reason is None, 'skip_reason': reason}
        if tilted:
            gate_start, gate_end = region.time_bounds_at(j + .5)
            item.update(requested_gate_start_s=float(gate_start),
                        requested_gate_end_s=float(gate_end),
                        requested_gate_end_exclusive_s=None if region.include_time_end else float(gate_end),
                        samples_in_gate=int(n), trimmed_tail_samples=0)
        descriptors.append(item)
        if reason:
            skipped.append({'page_trace_index': int(j), 'reason': reason,
                            'invalid_samples': int(np.count_nonzero(~np.isfinite(np.asarray(values[begin:end])))),
                            'masked_samples': int(np.count_nonzero(np.ma.getmaskarray(values[begin:end])))})
        else:
            contributors.append((j, begin, end))
    if not contributors:
        if tilted:
            raise ValueError(f'Eğimli pencerenin tamamında en az {MIN_SAMPLES} kesintisiz sonlu örneği olan iz yok.')
        raise ValueError('Seçili bölgede kesintisiz sonlu örneklere sahip iz yok; boşluklar sıfır doldurulmadı.')

    if tilted:
        # Fractional gate boundaries can include one extra sample on some
        # grids. Keep native samples up to the shortest gate length.
        count = min(end - begin for _, begin, end in contributors)
        for index, (j, begin, end) in enumerate(contributors):
            common_stop = begin + count
            item = descriptors[j - region.trace_start]
            if common_stop != end:
                item.update(_sample_span(preview.traces[j], dt, begin, common_stop))
                item['trimmed_tail_samples'] = end - common_stop
                contributors[index] = j, begin, common_stop

    edge_count = bypassed_count = trimmed_head = trimmed_tail = 0
    omission = str(display_error) if display_error else None
    compared = None
    shown_psd = None
    if omission is None:
        try:
            (common_start, common_stop), edge_count, bypassed_count = _comparison_span(
                preview, display_samples, contributors, count, display_flags, legacy_band_corners, cancel)
            if common_stop - common_start < MIN_SAMPLES:
                raise ValueError(f'Ham ve filtreli karşılaştırma için en az {MIN_SAMPLES} ortak ve kesintisiz geçerli örnek gerekli.')
            candidate = [(j, begin + common_start, begin + common_stop) for j, begin, _ in contributors]
            window = np.hanning(common_stop - common_start)
            if not all(display_samples[j] is preview.samples[j] for j, _, _ in candidate):
                shown_psd = _mean_psd(display_samples, candidate, window, dt, cancel)
            compared = candidate
            trimmed_head, trimmed_tail = common_start, count - common_stop
        except ValueError as error:
            omission = str(error)
    if compared is not None:
        contributors = compared
        count -= trimmed_head + trimmed_tail
        if trimmed_head or trimmed_tail:
            for j, begin, end in contributors:
                item = descriptors[j - region.trace_start]
                item.update(_sample_span(preview.traces[j], dt, begin, end),
                            comparison_trimmed_head_samples=trimmed_head,
                            comparison_trimmed_tail_samples=trimmed_tail)

    used_slices = [descriptors[j - region.trace_start] for j, _, _ in contributors]
    first_time = min(item['time_start_s'] for item in used_slices)
    last_time = max(item['last_sample_time_s'] for item in used_slices)
    end_time = max(item['time_end_exclusive_s'] for item in used_slices)
    window = np.hanning(count)
    raw_psd = _mean_psd(preview.samples, contributors, window, dt, cancel)
    if compared is not None and shown_psd is None:
        shown_psd = raw_psd.copy()

    peak = float(raw_psd.max())
    reference = peak if peak > 0 else None
    frequencies = _readonly(np.fft.rfftfreq(count, dt))
    metadata = {
        'algorithm_version': ALGORITHM_VERSION,
        'method': 'mean_of_trace_hann_periodogram_psd', 'window': 'symmetric_hann',
        'detrend': 'per_trace_roi_mean', 'one_sided': True, 'zero_padding': False,
        'resampling': False, 'waveform_averaging': False, 'processing_input': False,
        'input_scope': 'loaded_full_resolution_preview_samples',
        'record_uid': str(preview.record_uid), 'preview_trace_start': int(preview.trace_start),
        'preview_truncated_samples': bool(preview.truncated_samples),
        'requested_region': {k: (int(v) if k.startswith('trace_') else v if isinstance(v, bool) else float(v))
                             for k, v in asdict(region).items()},
        'selection_shape': 'tilted_gate' if tilted else 'rectangle',
        'actual_time_scope': 'contributor_envelope' if tilted else 'shared_time_window',
        'actual_time_start_s': float(first_time),
        'actual_time_end_exclusive_s': float(end_time),
        'actual_last_sample_time_s': float(last_time),
        'samples_per_trace': int(count), 'sample_interval_s': float(dt),
        'duration_s': float(count*dt), 'frequency_bin_spacing_hz': float(1/(count*dt)),
        'nyquist_hz': float(.5/dt), 'highest_fft_bin_hz': float(frequencies[-1]),
        'window_enbw_hz': float((1/dt)*np.sum(window**2)/np.sum(window)**2),
        'selected_trace_count': int(len(traces)), 'group_trace_count': group_trace_count,
        'used_trace_count': int(len(contributors)),
        'skipped_trace_count': int(len(skipped)), 'skipped_traces': skipped,
        'trace_slices': descriptors, 'channel_set': int(channel_set), 'channel_type': int(channel_type),
        'scan_type': group[0], 'acquisition_group': list(group),
        'available_acquisition_groups': [list(item) for item in groups],
        'unit_state': 'uncalibrated_decode', 'psd_units': 'decoded_sample_unit_squared_per_hz',
        'physical_calibration_applied': False, 'display_gain_clip_p98_applied': False,
        'relative_reference_raw_psd_peak': reference, 'db_floor': DB_FLOOR,
        'reference_status': 'positive_raw_psd_peak' if reference is not None else 'no_positive_raw_psd_reference',
        'shown_branch_available': shown_psd is not None, 'shown_omission_reason': omission,
        'mask_policy': 'skip_whole_raw_trace_with_roi_gap; shown_requires_same_raw_contributors',
        'edge_policy': ('trace_center_gate; skip_incomplete; trim_tail_to_common_fft_length' if tilted
                        else 'sample_centers_in_requested_time; intersect_loaded; reject_misalignment'),
        'time_end_inclusive': region.include_time_end,
        'filter_comparison': {
            'policy': 'longest_contiguous_common_native_span; earliest_on_tie',
            'edge_trace_samples': edge_count, 'unfiltered_trace_samples': bypassed_count,
            'trimmed_head_samples_per_trace': trimmed_head,
            'trimmed_tail_samples_per_trace': trimmed_tail,
        },
        'source': 'https://docs.scipy.org/doc/scipy/tutorial/signal.html#spectral-analysis',
    }
    return RegionSpectrumResult(frequencies, _readonly(raw_psd),
                                _readonly(shown_psd) if shown_psd is not None else None,
                                spectrum_reference_db(raw_psd, reference),
                                spectrum_reference_db(shown_psd, reference), metadata)
