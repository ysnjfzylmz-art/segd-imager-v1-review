"""Read-only wiggle display. Pixel envelopes never become processing input."""
from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
import json
from math import ceil, floor
from struct import pack
from weakref import ref

import numpy as np
from PySide6.QtCore import QByteArray, QDataStream, Qt, QRectF, QPointF, Signal, QSignalBlocker
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QImage, QPolygonF
from PySide6.QtWidgets import QLabel, QWidget
from shiboken6 import VoidPtr

from segd_imager.io.segd.reader import Preview
from segd_imager.render.display import (DENSITY_PALETTES, DISPLAY_AMPLITUDE_MIN, DISPLAY_AMPLITUDE_MAX,
                                      bandpass_display, density_column, density_palette, display_samples_with_gaps)
from segd_imager.render.field_filter import EDGE, UNFILTERED, filter_preview
from segd_imager.render.viewport import bounded_window, axis_ticks
from segd_imager.render.traceplot import trace_segments
from segd_imager.render.region_spectrum import RegionSelection
from segd_imager.render.trace_identity import acquisition_group
from segd_imager.render.gain import GainParameters, compute_display_gain, validate_gain_parameters, factor_to_db, gain_parameters_dict


ZOOM_IN_FACTOR = .8
DENSITY_ALGORITHM = 'signed-density-extrema-4'
FRAME_PREPARATION_ALGORITHM = 'shot-viewport-frame-2'
_ASYNC_WT_VA_MIN_TRACES = 128
_FRAME_CACHE_BYTES = 64 * 1024 * 1024
_UNTIMED_SLOT = np.empty(0)
_UNTIMED_SLOT.setflags(write=False)


def automatic_drawing(width, dpr, visible_traces):
    """Presentation thresholds in physical pixels, independent of the sample grid."""
    pitch = max(1, width - 84) * dpr / max(1., visible_traces)
    return 'density' if pitch < 2. else 'wiggle' if pitch < 5. else 'wtva'


class _DisplayCache:
    def __init__(self, byte_limit, entry_limit=24):
        self.byte_limit = byte_limit
        self.entry_limit = entry_limit
        self.bytes = 0
        self.entries = OrderedDict()

    def clear(self):
        self.entries.clear()
        self.bytes = 0

    def get(self, preview, key):
        if preview is None:
            return None
        key = id(preview), key
        entry = self.entries.get(key)
        if entry is None or entry[0]() is not preview:
            return None
        self.entries.move_to_end(key)
        return entry[1]

    def put(self, preview, key, value, size):
        if preview is None or size > self.byte_limit:
            return
        key = id(preview), key
        previous = self.entries.pop(key, None)
        if previous is not None:
            self.bytes -= previous[2]
        while self.bytes + size > self.byte_limit or len(self.entries) >= self.entry_limit:
            _, oldest = self.entries.popitem(last=False)
            self.bytes -= oldest[2]
        cache_ref = ref(self)
        def expired(weak, key=key):
            cache = cache_ref()
            if cache is not None:
                entry = cache.entries.get(key)
                if entry is not None and entry[0] is weak:
                    cache.bytes -= entry[2]
                    del cache.entries[key]
        self.entries[key] = ref(preview, expired), value, size
        self.bytes += size


@dataclass(frozen=True)
class _NativeDisplay:
    samples: list
    centers: list
    local_scales: list
    scale: float
    usable: bool
    status: dict
    field_result: object = None
    band_result: tuple | None = None

    @property
    def nbytes(self):
        flags = sum(trace.flags.nbytes for trace in self.field_result.traces) if self.field_result is not None else 0
        return sum(array.nbytes for array in self.samples) + flags


def prepare_native_display(preview, settings, *, field_result=None, band_result=None, cancel=None):
    spectral, corners, center_dc, per_trace = settings
    display_samples = [display_samples_with_gaps(a) if trace.timing_known else _UNTIMED_SLOT
                       for trace, a in zip(preview.traces, preview.samples)] if preview and spectral is None else []
    status = {}
    if preview and spectral is not None:
        if field_result is None:
            field_result = filter_preview(preview, spectral, cancel=cancel) if cancel else filter_preview(preview, spectral)
        display_samples = [trace.values for trace in field_result.traces]
        field_status = field_result.status
        status.update(algorithm_version=field_status['algorithm_version'], field_filter=field_status,
                      edge_samples=max((group['pad_samples'] for group in field_status['sampling_groups']), default=0),
                      skipped_samples=field_status['skipped_samples'], error=field_status['error'])
    elif corners is not None and any(a.size for a in display_samples):
        if band_result is None:
            try:
                results = []
                for trace, values in zip(preview.traces, display_samples):
                    if cancel is not None and cancel.is_set():
                        raise InterruptedError('Önizleme iptal edildi.')
                    results.append(bandpass_display(values, trace.dt, corners) if trace.timing_known else None)
                band_result = ([r.values if r is not None else _UNTIMED_SLOT for r in results],
                               max((r.edge_samples for r in results if r is not None), default=0),
                               sum(r.skipped_samples for r in results if r is not None), None)
            except ValueError as error:
                invalid = [np.full(a.shape, np.nan) if a.size else a for a in display_samples]
                for values in invalid:
                    values.flags.writeable = False
                band_result = invalid, 0, 0, str(error)
        display_samples, edge, skipped, error = band_result
        status.update(edge_samples=edge, skipped_samples=skipped, error=error)
    magnitudes = np.empty(sum(a.size for a in display_samples), dtype=np.float64)
    centers = []
    local_scales = []
    cursor = 0
    for samples in display_samples:
        if cancel is not None and cancel.is_set():
            raise InterruptedError('Önizleme iptal edildi.')
        finite = np.isfinite(samples)
        valid = samples if finite.all() else samples[finite]
        center = float(np.mean(valid)) if center_dc and valid.size else 0.
        centers.append(center)
        segment = magnitudes[cursor:cursor + valid.size]
        np.subtract(valid, center, out=segment)
        np.abs(segment, out=segment)
        if per_trace:
            local_scales.append(float(np.percentile(segment, 98)) if segment.size else None)
        cursor += valid.size
    scale = float(np.percentile(magnitudes[:cursor], 98, overwrite_input=True)) if cursor else 1.
    usable = bool(cursor and np.isfinite(scale) and scale > 0 and not status.get('error'))
    return _NativeDisplay(display_samples, centers, local_scales, 1. if scale <= 0 else scale,
                          usable, status, field_result, band_result)


def _group_gain_references(traces, samples, centers, cancel):
    groups = {}
    for index, trace in enumerate(traces):
        groups.setdefault(acquisition_group(trace), []).append(index)
    if len(groups) < 2:
        return None

    references = {}
    for group, indices in groups.items():
        magnitudes = np.empty(sum(samples[index].size for index in indices), dtype=np.float64)
        cursor = 0
        for index in indices:
            if cancel is not None and cancel.is_set():
                raise InterruptedError('Önizleme iptal edildi.')
            values = samples[index]
            finite = np.isfinite(values)
            values = values if finite.all() else values[finite]
            segment = magnitudes[cursor:cursor + values.size]
            np.subtract(values, centers[index], out=segment)
            np.abs(segment, out=segment)
            cursor += values.size
        p98 = float(np.percentile(magnitudes[:cursor], 98, overwrite_input=True)) if cursor else 0.
        references[group] = p98 if np.isfinite(p98) and p98 > 0 else None
    return references


def prepare_page_gain(preview, samples, centers, scale, usable, parameters, fixed, positions, *, cancel=None):
    traces = [preview.traces[j] for j in positions]
    active_samples = [samples[j] for j in positions]
    active_centers = [centers[j] for j in positions]
    references = (_group_gain_references(traces, active_samples, active_centers, cancel)
                  if parameters.balance_mode != 'off' or parameters.agc_mode != 'off' else None)
    shared = scale if usable and references is None else None
    result = compute_display_gain(active_samples, traces, active_centers, shared, parameters,
                                  fixed_factor=fixed, group_references=references, cancel=cancel)
    normalized = [_UNTIMED_SLOT] * len(samples)
    for j, multiplier, detail in zip(positions, result.multipliers, result.report['per_trace']):
        if cancel is not None and cancel.is_set():
            raise InterruptedError('Önizleme iptal edildi.')
        source = samples[j]
        detail['page_trace_index'] = j
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            values = (source - centers[j]) * multiplier / scale
        if np.any(np.isfinite(source) & ~np.isfinite(values)):
            raise ValueError('Kazançlı ekran oranı float64 aralığını aşıyor; görünüm değiştirilmedi.')
        values.setflags(write=False)
        normalized[j] = values
    # The display ratios and coefficient hashes are sufficient after applying gain.
    return result.report, tuple(normalized)


def reference_signature(preview, settings, context):
    spectral, corners, center_dc, _ = settings
    groups = frozenset((acquisition_group(trace), trace.dt)
                       for trace in preview.traces if trace.timing_known) if preview else frozenset()
    return context, corners is not None, corners or (), spectral, center_dc, groups


def prepared_reference(preview, native, settings, context, locked, signature, scale):
    """Resolve the same native/locked reference on a worker and on the UI."""
    if (locked and not settings[3] and signature == reference_signature(preview, settings, context)
            and scale is not None and np.isfinite(scale) and scale > 0):
        return scale, True
    return native.scale, native.usable


def _trace_polygon(count, points):
    """Copy coordinates into a new, exclusively owned Qt polygon allocation.

    QPolygonF.data() exposes its contiguous QPointF storage. The local writable
    view never escapes this function; source bytes and Qt sharing are untouched.
    Qt 6 / PySide6 stores each QPointF as two native float64 values. The checked
    stream path remains available if the binding cannot expose a writable view.
    """
    if len(points) != count * 16 or count < 0:
        raise ValueError('Polygon coordinate byte count does not match its size')
    polygon = QPolygonF()
    if not count:
        return polygon
    polygon.resize(count)
    try:
        memory = np.frombuffer(VoidPtr(polygon.data(), count * 16, True), dtype=np.float64)
        memory[:] = np.frombuffer(points, dtype='<f8')
        return polygon
    except (TypeError, ValueError, BufferError):
        pass
    # QDataStream container format: 32-bit count, then QPointF pairs of doubles.
    stream = QDataStream(QByteArray(pack('<I', count) + points))
    stream.setVersion(QDataStream.Version.Qt_6_0)
    stream.setByteOrder(QDataStream.ByteOrder.LittleEndian)
    polygon = QPolygonF()
    stream >> polygon
    if stream.status() != QDataStream.Status.Ok or polygon.size() != count:
        return QPolygonF([QPointF(float(x), float(y))
                          for x, y in np.frombuffer(points, dtype='<f8').reshape(-1, 2)])
    return polygon


@lru_cache(maxsize=8)
def _full_trace_y(n, t0, dt, low, high, top, height):
    """One immutable coordinate vector for traces sharing the complete time grid."""
    ys = top + (t0 + np.arange(n, dtype=np.int64) * dt - low) / max(high - low, 1e-12) * height
    ys.setflags(write=False)
    return ys


def _clip_wiggle_path(amplitudes, times, limit):
    """Clip a piecewise-linear display path without shifting its crossings."""
    if amplitudes.min() >= -limit and amplitudes.max() <= limit:
        return amplitudes, times

    clipped = np.clip(amplitudes, -limit, limit)
    left, right = amplitudes[:-1], amplitudes[1:]
    bottom, top = np.minimum(left, right), np.maximum(left, right)
    lower = np.flatnonzero((bottom < -limit) & (-limit < top))
    upper = np.flatnonzero((bottom < limit) & (limit < top))
    edges = np.concatenate((lower, upper))
    thresholds = np.concatenate((np.full(len(lower), -limit), np.full(len(upper), limit)))
    # A numeric overflow in a normalized display ratio cannot define an
    # interpolation slope. Keep the bounded endpoints for such segments.
    finite = np.isfinite(left[edges]) & np.isfinite(right[edges])
    edges, thresholds = edges[finite], thresholds[finite]
    if not len(edges):
        return clipped, times

    a, b = left[edges], right[edges]
    scale = np.maximum(np.abs(a), np.abs(b))
    a, b = a / scale, b / scale
    fractions = (thresholds / scale - a) / (b - a)
    order = np.lexsort((fractions, edges))
    edges, fractions, thresholds = edges[order], fractions[order], thresholds[order]
    is_knee = np.zeros(len(amplitudes) + len(edges), dtype=bool)
    is_knee[edges + 1 + np.arange(len(edges))] = True
    draw_amplitudes = np.empty(len(is_knee))
    draw_times = np.empty_like(draw_amplitudes)
    draw_amplitudes[is_knee], draw_amplitudes[~is_knee] = thresholds, clipped
    draw_times[is_knee] = times[edges] + fractions * (times[edges + 1] - times[edges])
    draw_times[~is_knee] = times
    return draw_amplitudes, draw_times


def _positive_area(xs, ys, center, amplitudes):
    """Keep positive lobes with crossings computed in display amplitude units."""
    positive = amplitudes > 0.
    samples = np.flatnonzero(positive)
    if not samples.size:
        return None
    # A positive sample comes before the crossing on its outgoing segment.
    # Number both kinds of vertex in time order with one prefix count.
    crosses = np.zeros(len(positive), dtype=bool)
    crosses[:-1] = positive[:-1] != positive[1:]
    crossings = np.flatnonzero(crosses)
    vertex_count = np.add(positive, crosses, dtype=np.intp).cumsum()
    sample_rows = vertex_count[samples] - crosses[samples]
    cross_rows = vertex_count[crossings]
    left, right = amplitudes[crossings], amplitudes[crossings + 1]
    weights = -left / (right - left)
    points = np.empty((len(samples) + len(crossings) + 2, 2), dtype='<f8')
    points[:, 0] = center
    points[0, 1], points[-1, 1] = ys[0], ys[-1]
    points[sample_rows, 0], points[sample_rows, 1] = xs[samples], ys[samples]
    points[cross_rows, 1] = ys[crossings] + weights * (ys[crossings + 1] - ys[crossings])
    return points


def envelope(values: np.ndarray, pixels: int):
    """Return contiguous min/max bins; preserve extrema, skip invalid samples.

    Algorithm display-envelope-1; input/output amplitudes are decoded values.
    Partial final bin included, no interpolation across missing values.
    """
    step = max(1, (len(values) + max(1, pixels) - 1) // max(1, pixels))
    output = []
    for start in range(0, len(values), step):
        block = values[start:start + step]
        finite = block[np.isfinite(block)]
        if len(finite):
            output.append((start, min(len(values)-1, start + step-1), float(finite.min()), float(finite.max())))
    return output


class Waveform(QWidget):
    cursor = Signal(str)
    sample_hovered = Signal(object)
    sample_picked = Signal(object)
    display_changed = Signal()
    viewport_changed = Signal()
    trace_selected = Signal(int)
    region_changed = Signal(object)
    frame_requested = Signal(object)

    def __init__(self, parent=None, *, cache_bytes=128 * 1024 * 1024):
        super().__init__(parent)
        self.preview: Preview | None = None
        self._line_breaks = ()
        self._timed_indices = ()
        self._min_dt = 1.
        self.gain = 1.0
        self.gain_selection_method = None
        self.display_amplitude_factor = 1.0
        self.clip = 1.5
        self.message = 'SEG-D dosyası ekleyerek başlayın'
        self.window = (0.0, 1.0)
        self.extent = self.window
        self.trace_window = (0., 1.)
        self.aspect_locked = False
        self.aspect_limited = False
        self._has_view = False
        self._drag = None
        self.region_mode = False
        self.region_tilt_mode = False
        self.region: RegionSelection | None = None
        self._region_bounds = None
        self._region_drag = None
        self._region_draft = None
        self.scale = 1.0
        self.native_scale = 1.0
        self.native_scale_usable = False
        self._native_trace_scales = []
        self._scale_override_value = None
        self._scale_override_provenance = None
        self.center_dc = True
        self.centers = []
        self.display_samples = []
        self.trace_scales = []
        self.band_enabled = False
        self.band_corners = (10.,15.,180.,240.)
        self.density_palette = 'blue_red'
        self._band_cache = None
        self.field_filter = None
        self.filter_chain = ()
        self._field_filter_cache = None
        self.per_trace = False
        self.mode = 'wtva'
        self.reference_locked = False
        self.reference_scale = None
        self.reference_source = None
        self.reference_page = None
        self.reference_signature = None
        self.reference_context = None
        self.selected_trace = None
        self.inspection_sample = None
        self.display_status = {}
        self.gain_parameters = GainParameters()
        self.gain_status = {}
        self._gain_cache = None
        self._gain_normalized = None
        self.time_tick_pixels = 64
        self._render_frame = None
        self.async_wiggle_frames = False
        self._sync_frame_fallback = None
        self._display_cache = _DisplayCache(cache_bytes)
        self._frame_cache = _DisplayCache(min(cache_bytes // 2, 48 * 1024 * 1024), entry_limit=12)
        self._path_cache = _DisplayCache(min(cache_bytes // 2, 48 * 1024 * 1024), entry_limit=4096)
        # Only the serialized viewport jobs use this cache. No mutable Qt objects.
        self._worker_geometry = None
        self._density_cache = _DisplayCache(min(cache_bytes // 4, 24 * 1024 * 1024), entry_limit=4096)
        self._trace_hover_label = None
        self._trace_hover_formatter = None
        self._trace_hover_index = None
        self.setMinimumSize(320, 180)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def set_message(self, text):
        self._worker_geometry = None
        self.clear_trace_hover()
        self._drag = None
        self.inspection_sample = None
        self._band_cache = None
        self._field_filter_cache = None
        self.clear_region()
        self.setCursor(Qt.CursorShape.CrossCursor) if self.region_mode else self.unsetCursor()
        self.preview = None
        self._sync_frame_fallback = None
        self._region_bounds = None
        self._timed_indices = ()
        self.display_samples=[]
        self.centers=[]
        self.trace_scales=[]
        self._native_trace_scales=[]
        self._gain_cache = self._gain_normalized = None
        self._refresh_gain()
        self.message = text
        self.display_changed.emit()
        self.update()

    def set_preview(self, preview, *, native=None, gain=None):
        self._worker_geometry = _DisplayCache(self._path_cache.byte_limit, entry_limit=4096)
        self.clear_trace_hover()
        self._drag = None
        self.inspection_sample = None
        self._band_cache = None
        self._field_filter_cache = None
        self._gain_cache, self._gain_normalized = gain, None
        self._render_frame = None
        self._sync_frame_fallback = None
        self.clear_region()
        self.selected_trace=None
        self.preview = preview
        if not preview.samples:
            self.message = 'Görüntülenecek örnek içeren iz yok.'
        self._line_breaks = tuple(j for j, (left, right) in enumerate(zip(preview.traces, preview.traces[1:]), 1)
                                  if left.receiver_line != right.receiver_line)
        self._region_bounds = None
        self._timed_indices = tuple(j for j, (trace, samples) in enumerate(zip(preview.traces, preview.samples))
                                    if trace.timing_known and samples.size)
        self._min_dt = min((preview.traces[j].dt for j in self._timed_indices), default=1.)
        if self.has_timed_samples:
            bounds = [(preview.traces[j].t0, preview.traces[j].t0 + max(1, len(preview.samples[j])-1)*preview.traces[j].dt)
                      for j in self._timed_indices]
            self.extent = (min(left for left, _ in bounds), max(right for _, right in bounds))
        if preview.samples:
            prepared = native[1] if native is not None and native[0] == self._native_settings() else None
            self._refresh_scale(prepared=prepared)
        if self.has_timed_samples:
            if self._has_view:
                self.set_view(self.window, self.trace_window)
            else:
                self.reset_view()
            self._has_view = True
        self.update()

    @property
    def has_timed_samples(self):
        return bool(self._timed_indices)

    @property
    def filter_active(self):
        return self.band_enabled or self.spectral_settings is not None

    @property
    def spectral_settings(self):
        return self.filter_chain or self.field_filter

    @property
    def field_filter_result(self):
        cache = self._field_filter_cache
        if cache is not None and cache[0] is self.preview and cache[1] == self.spectral_settings:
            return cache[2]
        return None

    def set_region_mode(self, enabled, *, tilt=False):
        """Edit an inspection area instead of panning."""
        self.region_mode = bool(enabled)
        self.region_tilt_mode = self.region_mode and tilt
        self._drag = self._region_drag = self._region_draft = None
        self.setCursor(Qt.CursorShape.CrossCursor) if self.region_mode else self.unsetCursor()
        self.update()

    def _region_extent(self):
        if self._region_bounds is not None:
            return self._region_bounds
        if not self.preview or not self.preview.samples:
            raise ValueError('Bölge seçimi için örnek içeren bir kayıt gerekli.')
        bounds = [(trace.t0, trace.t0+len(values)*trace.dt)
                  for trace, values in zip(self.preview.traces, self.preview.samples)
                  if trace.timing_known and len(values) and np.isfinite(trace.t0) and np.isfinite(trace.dt) and trace.dt > 0]
        if not bounds:
            raise ValueError('Bölge seçimi için geçerli örnek zamanı gerekli.')
        self._region_bounds = min(left for left, _ in bounds), max(right for _, right in bounds)
        return self._region_bounds

    def _bounded_region(self, region):
        try:
            values = (region.time_start, region.time_end, region.trace_start, region.trace_stop,
                      region.right_time_shift_s)
            if any(isinstance(value, (bool, np.bool_)) for value in values):
                raise ValueError
            t0, t1, x0, x1, shift = map(float, values)
            if not np.all(np.isfinite((t0, t1, x0, x1, shift))):
                raise ValueError
            if t1 <= t0 or x1 <= x0 or x0 != int(x0) or x1 != int(x1):
                raise ValueError
        except (AttributeError, TypeError, ValueError, OverflowError) as error:
            raise ValueError('Bölge sonlu bir zaman aralığı ve tam sayı iz sınırları içermeli.') from error
        left, right = self._region_extent()
        t0 = max(left - min(0., shift), t0)
        t1 = min(right - max(0., shift), t1)
        x0, x1 = max(0, int(x0)), min(len(self.preview.samples), int(x1))
        if t1 <= t0 or x1 <= x0:
            raise ValueError('Bölge, yüklenen örneklerle kesişmiyor.')
        return RegionSelection(t0, t1, x0, x1, shift, include_time_end=region.include_time_end)

    def set_region(self, region):
        """Set a data-coordinate ROI clamped to this preview page.

        Trace boundaries are page-local ordinal positions, never channel numbers.
        Invalid/empty input leaves the previous selection unchanged.
        """
        normalized = None if region is None else self._bounded_region(region)
        self._region_drag = self._region_draft = None
        if normalized == self.region:
            self.update()
            return
        self.region = normalized
        self.region_changed.emit(normalized)
        self.update()

    def clear_region(self):
        self.set_region(None)

    def _region_position(self, position):
        r = self.plot_rect()
        x0, x1 = self.trace_window
        t0, t1 = self.window
        return (x0+(position.x()-r.left())/r.width()*(x1-x0),
                t0+(position.y()-r.top())/r.height()*(t1-t0))

    def region_pixel_polygon(self):
        selection = self._region_draft if self._region_draft is not None else self.region
        if selection is None:
            return None
        plot = self.plot_rect()
        x0, x1 = self.trace_window
        t0, t1 = self.window
        left, right = selection.trace_start, selection.trace_stop
        start, end = selection.time_bounds_at(right)

        def pixel(trace, time):
            return QPointF(plot.left() + (trace - x0) / (x1 - x0) * plot.width(),
                           plot.top() + (time - t0) / (t1 - t0) * plot.height())

        return QPolygonF([pixel(left, selection.time_start), pixel(right, start),
                          pixel(right, end), pixel(left, selection.time_end)])

    def region_pixel_rect(self):
        """Unclipped overlay bounds in logical pixels, following current view."""
        polygon = self.region_pixel_polygon()
        return polygon.boundingRect() if polygon is not None else None

    def _region_hit(self, position, modifiers):
        if modifiers & Qt.KeyboardModifier.ShiftModifier:
            return 'draw'
        if self.region is not None and modifiers & Qt.KeyboardModifier.ControlModifier:
            return 'move'
        polygon = self.region_pixel_polygon()
        if polygon is None:
            return 'draw'
        top_left, top_right, bottom_right, bottom_left = polygon
        width = top_right.x() - top_left.x()
        height = bottom_left.y() - top_left.y()
        if width <= 0 or height <= 0:
            return 'draw'
        x_grip = min(6., width / 4)
        y_grip = min(6., height / 4)
        x, y = position.x(), position.y()
        if not top_left.x() - x_grip <= x <= top_right.x() + x_grip:
            return 'draw'
        horizontal = 'l' if abs(x - top_left.x()) <= x_grip else 'r' if abs(x - top_right.x()) <= x_grip else ''
        if horizontal:
            top, bottom = (top_left, bottom_left) if horizontal == 'l' else (top_right, bottom_right)
            if abs(y - top.y()) <= y_grip or abs(y - bottom.y()) <= y_grip:
                if self.region_tilt_mode:
                    return 'tilt_' + horizontal
                return horizontal + ('t' if abs(y - top.y()) <= y_grip else 'b')
        fraction = min(1., max(0., (x - top_left.x()) / width))
        top_y = top_left.y() + fraction * (top_right.y() - top_left.y())
        bottom_y = top_y + height
        if not top_y - y_grip <= y <= bottom_y + y_grip:
            return 'draw'
        vertical = 't' if abs(y - top_y) <= y_grip else 'b' if abs(y - bottom_y) <= y_grip else ''
        return horizontal + vertical or 'move'

    def _region_cursor(self, kind):
        if kind in ('lt', 'rb'):
            return Qt.CursorShape.SizeFDiagCursor
        if kind in ('rt', 'lb'):
            return Qt.CursorShape.SizeBDiagCursor
        if kind in ('l', 'r'):
            return Qt.CursorShape.SizeHorCursor
        if kind in ('t', 'b', 'tilt_l', 'tilt_r'):
            return Qt.CursorShape.SizeVerCursor
        return Qt.CursorShape.SizeAllCursor if kind == 'move' else Qt.CursorShape.CrossCursor

    def _update_region_drag(self, position):
        drag = self._region_drag
        if drag is None:
            return
        origin, kind, original = drag['origin'], drag['kind'], drag['original']
        if (origin-position).manhattanLength() < 4 and not drag['moved']:
            return
        drag['moved'] = True
        x, time = self._region_position(position)
        ox, ot = drag['data_origin']
        left, right = self._region_extent()
        n = len(self.preview.samples)
        shift = original.right_time_shift_s if original is not None and kind != 'draw' else 0.
        base_min, base_max = left - min(0., shift), right - max(0., shift)
        if kind == 'draw':
            if abs(position.x()-origin.x()) < 4 or abs(position.y()-origin.y()) < 4:
                self._region_draft = None
                self.update()
                return
            x0, x1 = int(np.floor(min(ox, x))), int(np.ceil(max(ox, x)))
            t0, t1 = min(ot, time), max(ot, time)
        elif kind == 'move':
            # Whole trace-cell shifts preserve the selected trace count.
            dx = int(np.rint(x-ox))
            dx = min(n-original.trace_stop, max(-original.trace_start, dx))
            dt = min(base_max - original.time_end, max(base_min - original.time_start, time - ot))
            x0, x1 = original.trace_start + dx, original.trace_stop + dx
            t0, t1 = original.time_start + dt, original.time_end + dt
        elif kind in ('tilt_l', 'tilt_r'):
            x0, x1 = original.trace_start, original.trace_stop
            t0, t1 = original.time_start, original.time_end
            right_edge = kind == 'tilt_r'
            offset = shift if right_edge else 0.
            dt = min(right - (t1 + offset), max(left - (t0 + offset), time - ot))
            flat = -shift if right_edge else shift
            if abs(dt - flat) < (self.window[1] - self.window[0]) / self.plot_rect().height():
                dt = flat
            if right_edge:
                shift += dt
            else:
                t0, t1 = t0 + dt, t1 + dt
                shift -= dt
        else:
            x0, x1 = original.trace_start, original.trace_stop
            t0, t1 = original.time_start, original.time_end
            dx = int(np.rint(x-ox))
            dt = time-ot
            if 'l' in kind:
                x0 = min(x1-1, max(0, x0+dx))
            if 'r' in kind:
                x1 = max(x0+1, min(n, x1+dx))
            minimum = min(self._min_dt, original.time_end-original.time_start)
            if 't' in kind:
                t0 = max(base_min, min(t1 - minimum, t0 + dt))
            if 'b' in kind:
                t1 = min(base_max, max(t0 + minimum, t1 + dt))
        try:
            self._region_draft = self._bounded_region(RegionSelection(t0, t1, x0, x1, shift))
        except ValueError:
            self._region_draft = None
        self.update()

    def _paint_region(self, painter):
        polygon = self.region_pixel_polygon()
        if polygon is None:
            return
        r, plot = polygon.boundingRect(), self.plot_rect()
        if not r.intersects(plot):
            return
        painter.save()
        painter.setClipRect(plot)
        painter.setBrush(QColor(28, 112, 191, 32))
        painter.setPen(QPen(QColor('#176db1'), 1.6, Qt.PenStyle.DashLine))
        painter.drawPolygon(polygon)
        if self.region_mode:
            painter.setPen(QPen(QColor('#176db1'), 1.2))
            painter.setBrush(QColor('#ffffff'))
            for i, vertex in enumerate(polygon):
                midpoint = (vertex + polygon[(i + 1) % 4]) / 2
                painter.drawRect(QRectF(midpoint.x() - 3, midpoint.y() - 3, 6, 6))
                if self.region_tilt_mode:
                    painter.drawEllipse(vertex, 4., 4.)
                else:
                    painter.drawRect(QRectF(vertex.x() - 3, vertex.y() - 3, 6, 6))
        selection = self._region_draft if self._region_draft is not None else self.region
        count = selection.trace_stop - selection.trace_start
        if selection.right_time_shift_s:
            slope = selection.right_time_shift_s * 1000 / count
            label = f'Eğimli bölge · {count} iz · {slope:+.2f} ms/iz'
        else:
            label = f'Bölge · {count} iz · {selection.time_start*1000:.1f}–{selection.time_end*1000:.1f} ms'
        width = min(plot.width()-8, painter.fontMetrics().horizontalAdvance(label)+14)
        label_rect = QRectF(max(plot.left()+4, min(r.left()+4, plot.right()-width-4)),
                            max(plot.top()+4, min(r.top()+5, plot.bottom()-24)), width, 21)
        painter.fillRect(label_rect, QColor(239, 247, 255, 235))
        painter.setPen(QColor('#13598f'))
        painter.drawText(label_rect.adjusted(6, 0, -4, 0), Qt.AlignmentFlag.AlignVCenter, label)
        painter.restore()

    def _native_settings(self):
        return (self.spectral_settings, self.band_corners if self.band_enabled else None,
                self.center_dc, self.per_trace)

    def prepared_native(self, preview, settings):
        return self._display_cache.get(preview, ('native', settings))

    def remember_native(self, preview, settings, prepared):
        if preview is None:
            return
        # Raw buffers are already owned/budgeted by the preview cache. A weak
        # preview callback removes these entries immediately when it expires.
        borrowed = sum(a.nbytes for a, raw in zip(prepared.samples, preview.samples)
                       if a is raw or np.shares_memory(a, raw))
        self._display_cache.put(preview, ('native', settings), prepared, prepared.nbytes - borrowed)

    def _prepare_native_display(self, settings):
        band = self._band_cache
        if band is None or band[0] is not self.preview or band[1] != settings[1]:
            band = None
        return prepare_native_display(self.preview, settings, field_result=self.field_filter_result,
                                      band_result=band[2:] if band is not None else None)

    def _refresh_scale(self, *, prepared=None):
        if self.per_trace and self._scale_override_value is not None:
            raise ValueError('Ortak karşılaştırma ölçeği iz başına normalizasyonla birlikte kullanılamaz.')
        self.display_status = {'algorithm_version':'display-cosine-band-1','band_enabled':self.band_enabled,
            'corners_hz':list(self.band_corners),'per_trace_p98':self.per_trace,'center_dc':self.center_dc,
            'gain':self.gain,'display_amplitude_factor':self.display_amplitude_factor,
            'clip':self.clip,'clip_unit':'effective_reference_multiple',
            'mode':self.mode,'density_palette':self.density_palette,'processing_input':False,'edge_samples':0,'skipped_samples':0,'error':None}
        spectral = self.spectral_settings
        settings = self._native_settings()
        saved = self.prepared_native(self.preview, settings)
        if prepared is None:
            prepared = saved or self._prepare_native_display(settings)
        if prepared is not saved:
            self.remember_native(self.preview, settings, prepared)
        self.display_samples = prepared.samples
        self.centers = prepared.centers
        local_scales = prepared.local_scales
        self.scale = prepared.scale
        usable_reference = prepared.usable
        self.display_status.update(prepared.status)
        if prepared.field_result is not None:
            self._field_filter_cache = (self.preview, spectral, prepared.field_result)
        if prepared.band_result is not None:
            self._band_cache = (self.preview, settings[1], *prepared.band_result)
        signature=reference_signature(self.preview, settings, self.reference_context)
        if self.reference_locked and not self.per_trace and self.preview:
            if self.reference_signature != signature:
                self.reference_scale = self.reference_source = None
                self.reference_page = None
                self.reference_signature = signature
            if self.reference_scale is None and usable_reference:
                self.reference_scale = self.scale
                self.reference_source = self.preview.record_uid
                self.reference_page=dict(trace_start=self.preview.trace_start,trace_count=len(self.preview.samples),
                    sample_counts=[len(a) for a in self.preview.samples],statistic='P98_finite_display_samples_after_band_and_DC')
            if self.reference_scale is not None:
                self.scale = self.reference_scale
        floor=max(self.scale*1e-6,np.finfo(np.float64).tiny)
        self.native_scale = self.scale
        self.native_scale_usable = bool(usable_reference or
            (self.reference_locked and not self.per_trace and self.reference_scale is not None
             and np.isfinite(self.reference_scale) and self.reference_scale>0))
        self._native_trace_scales = ([max(value, floor) if value is not None else self.native_scale
                                      for value in local_scales] if self.per_trace else
                                     [self.native_scale] * len(self.display_samples))
        scope='per_trace' if self.per_trace else ('locked_reference' if self.reference_scale is not None else 'awaiting_reference') if self.reference_locked else 'record_page'
        self.display_status.update(amplitude_scope=scope,
            reference_scale=None if scope=='awaiting_reference' else self.native_scale,reference_record_uid=self.reference_source if self.reference_locked and not self.per_trace else None,
            reference_page=self.reference_page if scope=='locked_reference' else None,reference_context=self.reference_context,
            reference_unit='uncalibrated_decode',render_algorithm='trace-extrema-path-1' if self.mode!='density' else DENSITY_ALGORITHM,
            frame_preparation_algorithm=FRAME_PREPARATION_ALGORITHM)
        if self.preview:
            self.display_status['untimed_trace_positions'] = [j for j, t in enumerate(self.preview.traces) if not t.timing_known]
        self._apply_scale_override()
        self.display_changed.emit()

    def _apply_scale_override(self):
        """Change amplitude coordinates only; never touch samples or run DSP."""
        self.scale = self.native_scale if self._scale_override_value is None else self._scale_override_value
        self.trace_scales = (list(self._native_trace_scales) if self._scale_override_value is None
                             else [self.scale]*len(self.display_samples))
        self.display_status.update(native_reference_scale=self.native_scale,native_scale_usable=self.native_scale_usable,
            effective_display_scale=self.scale,
            comparison_reference=None if self._scale_override_value is None else
                {'value':self._scale_override_value,'provenance':deepcopy(self._scale_override_provenance)})
        self._refresh_gain()

    @property
    def gain_active(self):
        return self.gain_parameters.varying

    def _gain_key(self, parameters, fixed):
        return (self._native_settings(), self.scale, self.native_scale_usable, fixed, parameters)

    def _prepare_gain(self, parameters, fixed):
        if self.per_trace:
            raise ValueError('Yeni kazanç için Reference & Clip bölümünde Record / Page P98 seçin; Per-Trace P98 (Legacy) korunur.')
        if self._scale_override_value is not None:
            raise ValueError('Dengeleme/zaman eğrisi/AGC için ortak karşılaştırmayı kapatın veya ayrı şekil ölçeğini seçin.')
        key = self._gain_key(parameters, fixed)
        if self._gain_cache is not None and self._gain_cache[0] == key:
            return self._gain_cache
        saved = self.prepared_gain(self.preview, key)
        if saved is not None:
            return saved
        report, normalized = prepare_page_gain(self.preview, self.display_samples, self.centers, self.scale,
                                                self.native_scale_usable, parameters, fixed, self._timed_indices)
        prepared = key, report, normalized
        self.remember_gain(self.preview, prepared)
        return prepared

    def prepared_gain(self, preview, key):
        return self._display_cache.get(preview, ('gain', key))

    def remember_gain(self, preview, prepared):
        key, _, normalized = prepared
        size = sum(array.nbytes for array in normalized)
        self._display_cache.put(preview, ('gain', key), prepared, size)

    def _refresh_gain(self):
        self._render_frame = None
        parameters = self.gain_parameters
        self._gain_normalized = None
        base = dict(algorithm_version='display-gain-1' if self.gain_active else 'display-fixed-gain-1',
                    branch='display', processing_input=False, parameters=gain_parameters_dict(parameters),
                    fixed_factor=self.gain, fixed_db=factor_to_db(self.gain),
                    active=self.gain_active, status='ready', error=None,
                    legacy_trace_p98=self.per_trace, mask_scope='finite_only_no_exclusion_engine')
        if self.preview:
            base['source_scope'] = dict(record_uid=self.preview.record_uid, trace_start=self.preview.trace_start,
                loaded_trace_count=len(self.preview.samples), loaded_sample_counts=[len(a) for a in self.preview.samples],
                truncated_samples=self.preview.truncated_samples, reference_context=self.reference_context,
                untimed_trace_positions=self.display_status.get('untimed_trace_positions', []),
                input_stage='post_band_selected_DC_pre_gain', unit='uncalibrated_decode', component='unknown')
        if not self.has_timed_samples:
            base['status'] = 'waiting'
        elif self.gain_active:
            try:
                cache = self._prepare_gain(parameters, self.gain)
                self._gain_cache, self._gain_normalized = cache, cache[2]
                if self.prepared_gain(self.preview, cache[0]) is not cache:
                    self.remember_gain(self.preview, cache)
                base.update(deepcopy(cache[1]))
                base.update(active=True, status='ready', error=None)
            except ValueError as error:
                base.update(status='blocked', error=str(error))
        if self._gain_normalized is not None:
            clip_key = 'clip_count', self._gain_cache[0], self.clip
            clipped = self._display_cache.get(self.preview, clip_key)
            if clipped is None:
                clipped = sum(int(np.count_nonzero(np.isfinite(a) & (np.abs(a) > self.clip)))
                              for a in self._gain_normalized)
                self._display_cache.put(self.preview, clip_key, clipped, 0)
            # A reference count at 1×, independent of the interactive amplitude
            # slider. It describes native samples, not pixels or ADC saturation.
            base.update(display_clipped_samples=clipped,
                        display_clipped_samples_scope='loaded_native_after_gain_before_display_amplitude',
                        display_clipped_samples_amplitude_factor=1.)
        self.gain_status = base
        if self.gain_selection_method is not None:
            base.update(selection_method=self.gain_selection_method, selection_policy='single-method-1')
        self.display_status['gain_settings'] = base

    def set_gain_state(self, parameters, fixed_factor=1., *, per_trace=False, selection_method=None):
        """Compute a complete candidate with signals blocked; commit or roll back.

        No event loop is entered. Cached band buffers and raw samples stay
        immutable; observers only see the final fixed/method/reference state.
        """
        validate_gain_parameters(parameters)
        factor_to_db(fixed_factor)
        active = parameters.varying
        if parameters.balance_mode != 'off' and parameters.curve_mode != 'off':
            raise ValueError('Yalnız tek Gain yöntemi uygulanabilir.')
        if (active or per_trace) and fixed_factor != 1.:
            raise ValueError('Bu yönteme ayrıca Fixed Gain eklenemez.')
        if active and per_trace:
            raise ValueError('Trace Balancing / Time-Variant Gain ile Legacy P98 birleştirilemez.')
        if (active or per_trace) and self._scale_override_value is not None:
            raise ValueError('Bu yöntem için ortak genlik karşılaştırmasını kapatın veya ayrı şekil ölçeğini seçin.')
        names = ('gain_parameters','gain','per_trace','gain_selection_method','display_samples',
                 'display_status','centers','scale','native_scale','native_scale_usable',
                 '_native_trace_scales','trace_scales','reference_scale','reference_source',
                 'reference_signature','reference_page','_gain_cache','_gain_normalized','gain_status','_band_cache',
                 '_field_filter_cache')
        previous = {name: getattr(self, name) for name in names}
        with QSignalBlocker(self):
            try:
                self.gain_parameters = parameters
                self.gain = float(fixed_factor)
                self.per_trace = bool(per_trace)
                self.gain_selection_method = selection_method
                self._refresh_scale()
                if self.gain_status.get('error'):
                    raise ValueError(self.gain_status['error'])
                if not active:
                    for index, source in enumerate(self.display_samples):
                        values = self.render_amplitudes(index)
                        if np.any(np.isfinite(source) & ~np.isfinite(values)):
                            raise ValueError('Kazançlı gösterim float64 aralığını aşıyor; önceki görünüm korundu.')
            except Exception:
                for name, value in previous.items():
                    setattr(self, name, value)
                raise
        self.display_changed.emit()
        self.update()

    def set_gain_parameters(self, parameters):
        """Commit a validated renderer recipe; failed edits retain all old state."""
        validate_gain_parameters(parameters)
        if parameters == self.gain_parameters:
            return
        active = parameters.varying
        candidate = self._prepare_gain(parameters, self.gain) if active and self.has_timed_samples else None
        if active and self.per_trace:
            raise ValueError('Önce Record / Page P98 seçin; Per-Trace P98 (Legacy) otomatik değiştirilmez.')
        if active and self._scale_override_value is not None:
            raise ValueError('Ortak genlik karşılaştırması yeni dengeleme/zaman eğrisiyle birlikte kullanılamaz.')
        self.gain_parameters = parameters
        self._gain_cache = candidate
        self._refresh_gain()
        self.display_changed.emit()
        self.update()

    def render_amplitudes(self, index):
        """Unclipped, full-resolution renderer ratios; never spectrum input."""
        if self.gain_active:
            if self._gain_normalized is None:
                raise ValueError(self.gain_status.get('error') or 'Kazanç için örnek bekleniyor.')
            return self._gain_normalized[index]
        values = (self.display_samples[index]-self.centers[index])/self.trace_scales[index]*self.gain
        values.setflags(write=False)
        return values

    def set_scale_override(self, value: float | None, provenance: dict | None = None):
        """Use an external global display denominator, with separate evidence.

        None restores the current panel's own P98/locked reference. Evidence is
        copied and must be finite JSON data so it can be written in reports.
        Reapplying equal value/evidence is a no-op for comparison signal loops.
        """
        if value is None:
            normalized, evidence = None, None
        else:
            if isinstance(value,(bool,np.bool_)):
                raise ValueError('Karşılaştırma ölçeği pozitif, sonlu bir sayı olmalı.')
            try:
                normalized = float(value)
            except (TypeError,ValueError,OverflowError) as error:
                raise ValueError('Karşılaştırma ölçeği pozitif, sonlu bir sayı olmalı.') from error
            if not np.isfinite(normalized) or normalized <= 0:
                raise ValueError('Karşılaştırma ölçeği pozitif, sonlu bir sayı olmalı.')
            if self.per_trace:
                raise ValueError('Ortak karşılaştırma ölçeği iz başına normalizasyonla birlikte kullanılamaz.')
            if self.gain_active:
                raise ValueError('Ortak genlik karşılaştırması dengeleme/zaman eğrisiyle birlikte kullanılamaz.')
            if provenance is not None and not isinstance(provenance,dict):
                raise ValueError('Karşılaştırma kanıtı bir sözlük veya None olmalı.')
            try:
                json.dumps(provenance,allow_nan=False)
            except (TypeError,ValueError,OverflowError) as error:
                raise ValueError('Karşılaştırma kanıtı sonlu JSON verisi içermeli.') from error
            evidence = deepcopy(provenance)
        if normalized == self._scale_override_value and evidence == self._scale_override_provenance:
            return
        self._scale_override_value = normalized
        self._scale_override_provenance = evidence
        self._apply_scale_override()
        self.display_changed.emit()
        self.update()

    def set_reference_locked(self, enabled):
        self.reference_locked = bool(enabled)
        self.reference_scale = self.reference_signature = self.reference_source = None
        self.reference_page = None
        self._refresh_scale()
        self.update()

    def reset_reference(self):
        self.reference_scale = self.reference_signature = self.reference_source = None
        self.reference_page = None
        self._refresh_scale()
        self.update()

    def set_selected_trace(self, index):
        if self.preview and 0 <= index < len(self.preview.traces) and self.selected_trace != index:
            self.selected_trace = index
            self.trace_selected.emit(index)
            self.update()

    def set_band(self, enabled, corners):
        self.band_enabled=bool(enabled)
        self.filter_chain = ()
        if enabled:
            self.field_filter = None
        self.band_corners=tuple(float(v) for v in corners)
        self._refresh_scale()
        self.update()

    def set_per_trace(self, enabled):
        if enabled and self._scale_override_value is not None:
            raise ValueError('Ortak karşılaştırma ölçeği iz başına normalizasyonla birlikte kullanılamaz.')
        if enabled and self.gain_active:
            raise ValueError('Yeni kazanç açıkken eski İz P98 birlikte kullanılamaz; önce kazancı kapatın.')
        self.per_trace=bool(enabled)
        self._refresh_scale()
        self.update()

    def set_mode(self, mode):
        self.mode=mode
        self.display_status['mode']=mode
        self.display_status['render_algorithm']=DENSITY_ALGORITHM if mode=='density' else 'trace-extrema-path-1'
        self.display_changed.emit()
        self.update()

    def set_density_palette(self, name):
        if name not in DENSITY_PALETTES:
            raise ValueError('Bilinmeyen yoğunluk renk paleti.')
        if name != self.density_palette:
            self.density_palette = name
            self.display_status['density_palette'] = name
            self._render_frame = None
            self.update()

    def set_center_dc(self, enabled):
        self.center_dc = bool(enabled)
        self._refresh_scale()
        self.update()

    def set_gain(self, value):
        factor_to_db(value)
        value = float(value)
        candidate = self._prepare_gain(self.gain_parameters, value) if self.gain_active and self.has_timed_samples else None
        self.gain = value
        if candidate is not None:
            self._gain_cache = candidate
        self.display_status['gain']=self.gain
        self._refresh_gain()
        self.display_changed.emit()
        self.update()

    def set_clip(self, value: float):
        """Clip in effective reference multiples, without modifying amplitudes."""
        if isinstance(value,(bool,np.bool_)):
            raise ValueError('Gösterim clip değeri 0.1–10 arasında sonlu bir sayı olmalı.')
        try:
            normalized = float(value)
        except (TypeError,ValueError,OverflowError) as error:
            raise ValueError('Gösterim clip değeri 0.1–10 arasında sonlu bir sayı olmalı.') from error
        if not np.isfinite(normalized) or not .1 <= normalized <= 10.:
            raise ValueError('Gösterim clip değeri 0.1–10 arasında sonlu bir sayı olmalı.')
        if normalized == self.clip:
            return
        self.clip = normalized
        self.display_status.update(clip=self.clip,clip_unit='effective_reference_multiple')
        self._refresh_gain()
        self.display_changed.emit()
        self.update()

    def set_display_amplitude(self, factor: float):
        """Change only the final plot scale, leaving prepared Gain and trace paths intact."""
        if not DISPLAY_AMPLITUDE_MIN <= factor <= DISPLAY_AMPLITUDE_MAX:
            raise ValueError('Ekran genliği 0,01× ile 100× arasında olmalı.')
        if factor != self.display_amplitude_factor:
            self.display_amplitude_factor = factor
            self.display_status['display_amplitude_factor'] = factor
            self.update()

    def reset_view(self):
        n = len(self.preview.samples) if self.preview else 1
        self.set_view(self.extent, (0., float(n)))

    def set_aspect_locked(self, enabled):
        self.aspect_locked = bool(enabled)
        self.aspect_limited = False
        self.viewport_changed.emit()

    def set_view(self, time_window=None, trace_window=None):
        self.clear_trace_hover()
        if not self.has_timed_samples:
            return
        t = time_window if time_window is not None else self.window
        x = trace_window if trace_window is not None else self.trace_window
        dt = self._min_dt
        time_result = bounded_window(t[0], t[1]-t[0], self.extent, dt)
        trace_result = bounded_window(x[0], x[1]-x[0], (0., float(len(self.preview.samples))), 1.)
        self.window, self.trace_window = time_result, trace_result
        self.aspect_limited = False
        self.viewport_changed.emit()
        self.update()

    def zoom(self, factor, time_fraction=.5, trace_fraction=.5, horizontal=False, *, both_axes=False):
        if not self.has_timed_samples:
            return
        if not 0 < factor < float('inf'):
            raise ValueError('Zoom factor must be positive and finite')

        def anchored_window(window, fraction, minimum):
            lo, hi = window
            span = hi - lo
            zoomed_span = max(minimum, span * factor)
            start = lo + fraction * (span - zoomed_span)
            return start, start + zoomed_span

        self.set_view(
            time_window=anchored_window(self.window, time_fraction, self._min_dt) if both_axes or not horizontal else None,
            trace_window=anchored_window(self.trace_window, trace_fraction, 1.) if both_axes or horizontal else None,
        )

    def trace_index_at(self, position):
        """Shared cell-edge transform for the raw cursor and trace metadata."""
        r = self.plot_rect()
        if not self.preview or not self.preview.traces or not r.contains(position) or r.width() <= 0:
            return None
        lo, hi = self.trace_window
        return min(len(self.preview.traces)-1, int(np.floor(lo+(position.x()-r.left())/r.width()*(hi-lo))))

    def sample_at(self, position):
        j = self.trace_index_at(position)
        if j is None:
            return None
        trace, a = self.preview.traces[j], self.preview.samples[j]
        if not trace.timing_known:
            return None
        r = self.plot_rect()
        time = self.window[0]+(position.y()-r.top())/r.height()*(self.window[1]-self.window[0])
        k = int(round((time-trace.t0)/trace.dt))
        return (j, k) if 0 <= k < len(a) else None

    def enable_trace_hover(self, formatter):
        self._trace_hover_formatter = formatter
        label = self._trace_hover_label = QLabel(self)
        label.setObjectName('traceHoverCard')
        label.setAccessibleName('İmleç altındaki iz bilgisi')
        label.setTextFormat(Qt.TextFormat.PlainText)
        label.setWordWrap(True)
        label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        label.setStyleSheet('QLabel#traceHoverCard { background: #fff; color: #203b50; '
                            'border: 1px solid #a3b5c4; border-radius: 5px; padding: 7px; font-size: 9pt; }')
        label.hide()

    def clear_trace_hover(self):
        self._trace_hover_index = None
        if self._trace_hover_label is not None:
            self._trace_hover_label.hide()

    def update_trace_hover(self, position):
        label = self._trace_hover_label
        if label is None:
            return
        index = self.trace_index_at(position)
        if index is None:
            self.clear_trace_hover()
            return
        if index != self._trace_hover_index:
            text = self._trace_hover_formatter(self.preview, self.preview.traces[index])
            if not text:
                self.clear_trace_hover()
                return
            self._trace_hover_index = index
            label.setText(text)
            width = min(254, self.width()-12)
            label.resize(width, label.heightForWidth(width))
        x, y = int(position.x())+16, int(position.y())+18
        if x + label.width() > self.width()-6:
            x = int(position.x()) - label.width()-12
        if y + label.height() > self.height()-6:
            y = int(position.y()) - label.height()-10
        label.move(max(6, x), max(6, y))
        if not label.isVisible():
            label.show()
            label.raise_()

    def viewport_report(self):
        r = self.plot_rect()
        duration = self.window[1]-self.window[0]
        count = self.trace_window[1]-self.trace_window[0]
        time_available = self.preview is None or self.has_timed_samples
        return dict(algorithm_version='display-viewport-1', time_window_seconds=list(self.window) if time_available else None,
                    trace_edge_indices=list(self.trace_window), aspect_locked=self.aspect_locked,
                    aspect_limited=self.aspect_limited,
                    logical_pixels_per_second=r.height()/duration if time_available else None, logical_pixels_per_trace=r.width()/count,
                    seconds_per_trace_at_equal_pixel_length=duration*r.width()/(count*r.height()) if time_available else None,
                    horizontal_axis='station' if self.has_station_labels() else 'trace_order',
                    vertical_axis='time_ms',
                    horizontal_unit='ordinal_trace_cell_not_distance', processing_input=False,
                    samples_per_logical_pixel=duration/r.height()/self._min_dt if self.has_timed_samples else None,
                    four_pixels_per_cycle_hz=r.height()/(4*duration) if time_available else None,
                    trace_page_start=getattr(self.preview,'trace_start',0),
                    receiver_lines=self.preview.receiver_lines if self.preview else None,
                    total_eligible_traces=self.preview.total_traces if self.preview else 0)

    def resizeEvent(self, event):
        self.clear_trace_hover()
        old = event.oldSize()
        if self.aspect_locked and self.has_timed_samples and old.width()>84 and old.height()>66:
            old_w, old_h = old.width()-84, old.height()-66
            r = self.plot_rect()
            x0, x1 = self.trace_window
            t0, t1 = self.window
            ratio = old_w*(t1-t0)/(old_h*(x1-x0))
            duration = ratio*r.height()*(x1-x0)/r.width()
            dt = self._min_dt
            duration = min(self.extent[1]-self.extent[0], max(dt, duration))
            count = r.width()*duration/(ratio*r.height())
            self.set_view((t0, t0+duration), (x0, x0+count))
            self.aspect_limited = not np.isclose(self.viewport_report()['seconds_per_trace_at_equal_pixel_length'],ratio,rtol=1e-9,atol=0.)
        self.viewport_changed.emit()
        super().resizeEvent(event)

    def plot_rect(self):
        return QRectF(64, 36, max(1, self.width()-84), max(1, self.height()-66))

    def has_station_labels(self):
        return self.preview is not None and any(t.receiver_station is not None for t in self.preview.traces)

    @staticmethod
    def station_label(trace, include_line=False):
        if trace.receiver_station is None:
            return '—'
        station = str(trace.receiver_station).removesuffix('.0')
        if include_line and trace.receiver_line is not None:
            return f"{str(trace.receiver_line).removesuffix('.0')}/{station}"
        return station

    def paintEvent(self, event):
        p = QPainter(self)
        dpr = self.devicePixelRatioF()
        width, height = ceil(self.width() * dpr), ceil(self.height() * dpr)
        key = self.render_key()
        if self._render_frame is None or self._render_frame[0] != key:
            self._render_frame = self._frame_cache.get(self.preview, key)
            if self._render_frame is None and self._uses_frame_worker(key):
                self.clear_trace_hover()
                p.fillRect(self.rect(), QColor('#ffffff'))
                p.setPen(QColor('#748291'))
                p.drawText(self.plot_rect(), Qt.AlignmentFlag.AlignCenter, 'Atış görünümü hazırlanıyor…')
                self.frame_requested.emit(self)
                return
            if self._render_frame is None and 0 < width * height * 4 <= _FRAME_CACHE_BYTES:
                image = QImage(width, height, QImage.Format.Format_RGB32)
                if not image.isNull():
                    image.setDevicePixelRatio(dpr)
                    image.setDotsPerMeterX(round(self.logicalDpiX() / .0254))
                    image.setDotsPerMeterY(round(self.logicalDpiY() / .0254))
                    frame_painter = QPainter(image)
                    frame_painter.setFont(self.font())
                    try:
                        self._paint_frame(frame_painter)
                    finally:
                        frame_painter.end()
                    self._render_frame = (key, image)
                    self._frame_cache.put(self.preview, key, self._render_frame, image.sizeInBytes())
        if self._render_frame is not None:
            p.drawImage(QPointF(0, 0), self._render_frame[1])
        else:
            self._paint_frame(p)
        if self.has_timed_samples and not self.gain_status.get('error'):
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            self._paint_trace_selection(p)
            self._paint_region(p)
            self._paint_inspection_sample(p)

    def _uses_frame_worker(self, key):
        return (self.async_wiggle_frames and self.mode == 'wtva' and self.has_timed_samples
                and not self.gain_status.get('error')
                and ceil(self.trace_window[1]) - floor(self.trace_window[0]) >= _ASYNC_WT_VA_MIN_TRACES
                and 0 < key[0] * key[1] * 4 <= _FRAME_CACHE_BYTES
                and self._sync_frame_fallback != key)

    def frame_pending(self, key=None):
        if not self.async_wiggle_frames or self.mode != 'wtva' or not self.has_timed_samples:
            return False
        key = self.render_key() if key is None else key
        return (self._uses_frame_worker(key)
                and (self._render_frame is None or self._render_frame[0] != key)
                and self._frame_cache.get(self.preview, key) is None)

    def use_sync_frame(self, key):
        self._sync_frame_fallback = key
        self.update()

    def render_key(self):
        dpr = self.devicePixelRatioF()
        return (ceil(self.width() * dpr), ceil(self.height() * dpr), dpr,
                self.font().key(), self.logicalDpiX(), self.logicalDpiY(),
                self.window, self.trace_window, self.mode, self.density_palette,
                self._native_settings(), self.scale, self.gain, self.clip, self.gain_parameters,
                self.display_amplitude_factor,
                self.display_status.get('error'), self.gain_status.get('error'), FRAME_PREPARATION_ALGORITHM)

    def render_recipe(self):
        """Capture widget properties on the UI thread for a data-only worker."""
        return dict(_width=self.width(), _height=self.height(), _dpr=self.devicePixelRatioF(),
                    _font=QFont(self.font()), _dpi_x=self.logicalDpiX(), _dpi_y=self.logicalDpiY(),
                    mode=self.mode, density_palette=self.density_palette,
                    gain_parameters=self.gain_parameters, gain=self.gain, clip=self.clip,
                    display_amplitude_factor=self.display_amplitude_factor,
                    time_tick_pixels=self.time_tick_pixels)

    def remember_frame(self, preview, frame):
        if frame is not None:
            self._frame_cache.put(preview, frame[0], frame, frame[1].sizeInBytes())

    def prepared_frames(self, preview):
        frames = {}
        for (identity, key), entry in self._frame_cache.entries.items():
            if identity == id(preview) and entry[0]() is preview:
                frames[key] = entry[1]
        return frames

    def _paint_frame(self, p):
        p.fillRect(self.rect(), QColor('#ffffff'))
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if not self.preview or not self.preview.samples:
            p.setPen(QColor('#748291'))
            p.drawText(self.rect().adjusted(35, 20, -35, -20), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                       self.message)
            return
        if not self.has_timed_samples:
            p.setPen(QColor('#748291'))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, 'Başlangıç zamanı bilinen iz yok.')
            return
        r = self.plot_rect()
        tmin, tmax = self.window
        span = max(tmax-tmin, 1e-12)
        p.setPen(QColor('#758192'))
        p.drawText(5, 14, 'Time (ms)')
        ticks, step = axis_ticks(tmin, tmax, r.height(), self.time_tick_pixels)
        decimals = max(0, int(-np.floor(np.log10(step*1000))))
        for time in ticks:
            y = r.top() + (time-tmin)/span*r.height()
            p.setPen(QColor('#e8edf2'))
            p.drawLine(QPointF(r.left(), y), QPointF(r.right(), y))
            p.setPen(QColor('#758192'))
            p.drawText(QRectF(2, y-9, 53, 18), Qt.AlignmentFlag.AlignRight, f'{time*1000:.{decimals}f}')
        if self.gain_status.get('error'):
            p.setPen(QColor('#a33331'))
            p.drawText(r.adjusted(12,12,-12,-12),Qt.AlignmentFlag.AlignCenter|Qt.TextFlag.TextWordWrap,
                       'Kazanç uygulanamadı: '+self.gain_status['error'])
            return
        n = len(self.preview.samples)
        xlo, xhi = self.trace_window
        first, trace_stop = max(0, int(np.floor(xlo))), min(n, int(np.ceil(xhi)))
        spacing = r.width()/(xhi-xlo)
        field_result = self.field_filter_result
        if field_result is not None:
            height = max(1, int(r.height()))
            flag_times = tmin + (np.arange(height) + .5) * span / height
            previous_flags = None
        p.save()
        p.setClipRect(r)
        if self.mode == 'density':
            self._paint_density(p, r, first, trace_stop, xlo, spacing)
        pad = self.display_status.get('edge_samples', 0)
        overlay = field_result is not None or (self.band_enabled and pad)
        grid_pen = QPen(QColor('#dce2e7'), 0.45)
        ink = QColor('#161a1e')
        for j in range(first, trace_stop) if self.mode != 'density' or overlay else ():
            cancel = getattr(self, '_render_cancel', None)
            if cancel is not None and cancel.is_set():
                raise InterruptedError('Önizleme çizimi iptal edildi.')
            trace = self.preview.traces[j]
            x = r.left() + (j+.5-xlo)*spacing
            if not trace.timing_known:
                if self.mode == 'density':
                    continue
                p.fillRect(QRectF(x-spacing/2,r.top(),spacing,r.height()),QColor('#f2f4f7'))
                continue
            samples = self._gain_normalized[j] if self.gain_active else self.display_samples[j]
            if field_result is not None:
                flags = field_result.traces[j].flags
                # Common edge masks need a single time-to-row projection.
                flag_key = (trace.t0, trace.dt, flags.tobytes())
                if previous_flags != flag_key:
                    runs = self._filter_flag_runs(trace, flags, flag_times, r)
                    previous_flags = flag_key
                for top, height, color in runs:
                    p.fillRect(QRectF(x - spacing / 2, top, spacing, height), color)
            elif self.band_enabled and pad:
                for low,high in ((trace.t0,trace.t0+pad*trace.dt),
                                 (trace.t0+(len(samples)-pad)*trace.dt,trace.t0+len(samples)*trace.dt)):
                    y1=r.top()+(low-tmin)/span*r.height()
                    y2=r.top()+(high-tmin)/span*r.height()
                    p.fillRect(QRectF(x-spacing/2,y1,spacing,y2-y1),QColor(100,110,120,24))
            if self.mode=='density':
                continue
            p.setPen(grid_pen)
            p.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))
            self._paint_wiggle(p, r, j, samples, x, spacing, ink)
        p.restore()
        if self.mode == 'density':
            p.setPen(QPen(QColor(125,145,162,65),.6))
            for time in ticks:
                y = r.top()+(time-tmin)/span*r.height()
                p.drawLine(QPointF(r.left(),y),QPointF(r.right(),y))
        if self._line_breaks:
            p.setPen(QPen(QColor(77, 103, 128, 155), .8))
            last_x = r.left() - 6
            for boundary in self._line_breaks:
                x = r.left() + (boundary - xlo) * spacing
                if r.left() < x < r.right() and x - last_x >= 6:
                    p.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))
                    last_x = x
        if self.display_status.get('error'):
            p.setPen(QColor('#a33331'))
            p.drawText(r.adjusted(10,10,-10,-10),Qt.AlignmentFlag.AlignCenter|Qt.TextFlag.TextWordWrap,
                       'Filtre uygulanmadı: '+self.display_status['error'])
        elif self.band_enabled and not any(np.any(np.isfinite(a)) for a in self.display_samples):
            p.setPen(QColor('#a33331'))
            p.drawText(r,Qt.AlignmentFlag.AlignCenter,'Bant uygulanmadı: sonlu veri parçaları çok kısa.')
        p.setPen(QColor('#758192'))
        station_axis = self.has_station_labels()
        lines = {t.receiver_line for t in self.preview.traces if t.receiver_line is not None} if station_axis else set()
        axis_title = ('Line / Station' if len(lines) > 1 else 'Station') if station_axis else 'İz sırası'
        p.drawText(QRectF(r.left(), 0, r.width(), 16), Qt.AlignmentFlag.AlignCenter, axis_title)
        visible_labels = []
        label_step = max(1, ceil((trace_stop - first) / max(2, r.width() / 28)))
        label_indices = list(range(first, trace_stop, label_step))
        if label_indices and label_indices[-1] != trace_stop - 1:
            label_indices.append(trace_stop - 1)
        for j in label_indices:
            center = r.left() + (j + .5 - xlo) * spacing
            if r.left() <= center <= r.right():
                trace = self.preview.traces[j]
                label = self.station_label(trace, len(lines) > 1) if station_axis else str(trace.number)
                visible_labels.append((center, label))
        if visible_labels:
            label_width = min(r.width(), max(46, max(p.fontMetrics().horizontalAdvance(label) + 12
                                                     for _, label in visible_labels)))
            left_limit, right_limit = r.left(), r.right() - label_width
            last_left = min(right_limit, max(left_limit, visible_labels[-1][0] - label_width / 2))
            previous_right = r.left()
            for index, (center, label) in enumerate(visible_labels):
                left = min(right_limit, max(left_limit, center - label_width / 2))
                if left < previous_right:
                    continue
                if 0 < index < len(visible_labels) - 1 and left + label_width > last_left:
                    continue
                p.drawText(QRectF(left, 16, label_width, 18), Qt.AlignmentFlag.AlignCenter, label)
                previous_right = left + label_width
        axis_note = 'Station · kayıt sırası, eşit iz hücreleri' if station_axis else 'İz numarası · eşit sıra aralığı, mesafe değildir'
        footer = axis_note + ' · ' + (DENSITY_PALETTES[self.density_palette][-1] + ' · 0 merkez' if self.mode=='density' else ('WT / VA · pozitif sağa ve siyah dolgu' if self.mode=='wtva' else 'Wiggle · pozitif sağa'))
        crowded = self.mode != 'density' and spacing * self.devicePixelRatioF() < 1
        if crowded:
            footer += ' · <1 px/iz · Hat seçin veya yakınlaştırın'
        if p.fontMetrics().horizontalAdvance(footer) > r.width():
            footer = ('<1 px/iz · Ayrıntı için yakınlaştırın' if crowded else
                      'Station · kayıt sırası' if station_axis else 'İz sırası · mesafe değildir')
        p.drawText(QRectF(r.left(), self.height()-24, r.width(), 20), Qt.AlignmentFlag.AlignCenter, footer)

    def _paint_density(self, painter, rect, first, stop, xlo, spacing):
        height = max(2, ceil(rect.height() * self.devicePixelRatioF()))
        palette = density_palette(self.density_palette)
        limit = self.clip / self.display_amplitude_factor
        traces = self.preview.traces
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        # Overlap bounded strips within each line to avoid seams at tile edges.
        start = first
        while start < stop:
            trace = traces[start]
            group = trace.receiver_line, trace.timing_known
            end = start + 1
            while end < stop and (traces[end].receiver_line, traces[end].timing_known) == group:
                end += 1
            if not trace.timing_known:
                painter.fillRect(QRectF(rect.left() + (start - xlo) * spacing, rect.top(),
                                        (end - start) * spacing, rect.height()), QColor('#e1e7ef'))
                start = end
                continue
            for left in range(start, end, 256):
                cancel = getattr(self, '_render_cancel', None)
                if cancel is not None and cancel.is_set():
                    raise InterruptedError('Önizleme çizimi iptal edildi.')
                right = min(left + 256, end)
                tile_start, tile_end = max(start, left - 1), min(end, right + 1)
                columns = [self._density_column(j, height)
                           for j in range(tile_start, tile_end)]
                matrix = np.column_stack(columns)
                valid = np.isfinite(matrix)
                matrix[~valid] = 0.
                np.clip(matrix, -limit, limit, out=matrix)
                matrix /= limit
                matrix *= 255
                matrix += 255
                np.rint(matrix, out=matrix)
                indices = matrix.astype(np.uint16)
                indices[~valid] = 511
                rgba = palette[indices]
                raster = QImage(rgba.data, tile_end - tile_start, height, rgba.strides[0],
                                QImage.Format.Format_RGBA8888)
                painter.save()
                painter.setClipRect(QRectF(rect.left() + (left - xlo) * spacing, rect.top(),
                                           (right - left) * spacing, rect.height()),
                                    Qt.ClipOperation.IntersectClip)
                painter.drawImage(QRectF(rect.left() + (tile_start - xlo) * spacing, rect.top(),
                                         (tile_end - tile_start) * spacing, rect.height()), raster)
                painter.restore()
            start = end

    def _density_column(self, index, height):
        key = (index, self._native_settings(), self.scale, self.gain,
               self._gain_cache[0] if self.gain_active else None, self.window, height)
        column = self._density_cache.get(self.preview, key)
        if column is None:
            trace = self.preview.traces[index]
            column = density_column(self.render_amplitudes(index), trace.t0, trace.dt, self.window, height)
            column.setflags(write=False)
            self._density_cache.put(self.preview, key, column, column.nbytes)
        return column

    def _paint_wiggle(self, p, plot, j, samples, center, spacing, color):
        trace = self.preview.traces[j]
        low, high = self.window
        if (min(len(samples), ceil((high - trace.t0) / trace.dt) + 1)
                <= max(0, int(np.floor((low - trace.t0) / trace.dt)))):
            return
        excursion = .85 if self.mode == 'wtva' else .65
        limit = self.clip / self.display_amplitude_factor
        pen = QPen(color, .75)
        # Device-pixel LOD preserves HiDPI detail. These paths are independent
        # of fixed gain, clip, horizontal pan and stroke/fill mode.
        height = max(1, ceil(plot.height() * self.devicePixelRatioF()))
        path_key = (j, self._native_settings(), self._gain_cache[0] if self.gain_active else None,
                    self.window, height)
        cache = getattr(self, '_geometry_cache', None)
        geometry = None
        if cache is not None:
            # The horizontal origin and spacing are applied only at paint time.
            key = (path_key, self.mode, limit, self.gain, self.trace_scales[j],
                   self.centers[j], plot.height(), plot.top())
            geometry = cache.get(self.preview, key)
        if geometry is None:
            if (not self._path_cache.byte_limit and 0 < len(samples) <= 4 * height
                    and low <= trace.t0 and high >= trace.t0 + (len(samples) - 1) * trace.dt
                    and np.isfinite(samples).all()):
                # Exactly the same points as trace_segments, without a copy or
                # a new index/time vector for every row of a dense gather.
                segments = ((None, samples),)
            else:
                segments = self._path_cache.get(self.preview, path_key)
                if segments is None:
                    segments = trace_segments(samples, trace.t0, trace.dt, self.window, height)
                    if self._path_cache.byte_limit:
                        self._path_cache.put(self.preview, path_key, segments,
                                             sum(i.nbytes + a.nbytes for i, a in segments))
            geometry = []
            for indices, amplitudes in segments:
                ratios = (amplitudes if self.gain_active else
                          (amplitudes - self.centers[j]) / self.trace_scales[j] * self.gain)
                if indices is None:
                    ys = _full_trace_y(len(samples), trace.t0, trace.dt, low, high, plot.top(), plot.height())
                else:
                    ys = plot.top() + (trace.t0 + indices * trace.dt - low) / max(high - low, 1e-12) * plot.height()
                clipped, ys = _clip_wiggle_path(ratios, ys, limit)
                fill = (_positive_area(clipped, ys, 0., clipped)
                        if cache is not None and self.mode == 'wtva' and len(clipped) > 1 else None)
                geometry.append((clipped, ys, fill))
            if cache is not None:
                cache.put(self.preview, key, geometry, sum(a.nbytes for run in geometry for a in run if a is not None))
        for clipped, ys, fill in geometry:
            xs = center + clipped * self.display_amplitude_factor * spacing * excursion
            count = len(xs)
            if count == 1:
                p.setPen(pen)
                p.drawPoint(QPointF(float(xs[0]), float(ys[0])))
                continue
            if count > 2 and np.all(xs == xs[0]):
                # An exactly vertical path needs only its two end points.
                clipped, xs, ys = clipped[[0, -1]], xs[[0, -1]], ys[[0, -1]]
                count = 2
            coordinates = np.empty((count, 2), dtype='<f8')
            coordinates[:, 0], coordinates[:, 1] = xs, ys
            points = coordinates.tobytes()
            if cache is None or count == 2:
                area = _positive_area(xs, ys, center, clipped) if self.mode == 'wtva' else None
            elif fill is not None:
                area = fill.copy()
                area[:, 0] = center + fill[:, 0] * self.display_amplitude_factor * spacing * excursion
            else:
                area = None
            if area is not None:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(color)
                p.drawPolygon(_trace_polygon(len(area), area.tobytes()))
            p.setPen(pen)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPolyline(_trace_polygon(count, points))

    def _paint_trace_selection(self, p):
        j = self.selected_trace
        left, right = self.trace_window
        if self.mode == 'density' or j is None or not (j + 1 > left and j < right):
            return
        if not self.preview.traces[j].timing_known:
            return
        plot = self.plot_rect()
        spacing = plot.width() / (right - left)
        center = plot.left() + (j + .5 - left) * spacing
        p.save()
        p.setClipRect(plot)
        p.fillRect(QRectF(center - spacing * .48, plot.top(), spacing * .96, plot.height()), QColor(41, 111, 167, 18))
        samples = self._gain_normalized[j] if self.gain_active else self.display_samples[j]
        self._paint_wiggle(p, plot, j, samples, center, spacing, QColor('#174e74'))
        p.restore()

    def _paint_inspection_sample(self, p):
        if self.inspection_sample is not None:
            j, k = self.inspection_sample
            trace = self.preview.traces[j]
            r = self.plot_rect()
            xlo, xhi = self.trace_window
            tmin, tmax = self.window
            marker = QPointF(r.left() + (j + .5 - xlo) / (xhi - xlo) * r.width(),
                             r.top() + (trace.t0 + k * trace.dt - tmin) / (tmax - tmin) * r.height())
            if r.contains(marker):
                p.setPen(QPen(QColor('#146497'), 1.6))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawEllipse(marker, 4., 4.)

    @staticmethod
    def _filter_flag_runs(trace, flags, times, plot):
        if not flags.size:
            return ()
        indices = np.rint((times - trace.t0) / trace.dt).astype(np.int64)
        inside = (0 <= indices) & (indices < flags.size)
        rows = np.zeros(times.size, dtype=np.uint8)
        rows[inside] = flags[indices[inside]]
        scale = plot.height() / times.size
        runs = []
        for flag, color in ((EDGE, QColor(100, 110, 120, 24)), (UNFILTERED, QColor(223, 155, 57, 110))):
            boundaries = np.flatnonzero(np.diff(np.r_[False, rows == flag, False]))
            for start, stop in zip(boundaries[::2], boundaries[1::2]):
                runs.append((plot.top() + start * scale, (stop - start) * scale, color))
        return runs

    def wheelEvent(self, event):
        position = event.position()
        plot = self.plot_rect()
        delta = event.angleDelta().y() or event.pixelDelta().y()
        if (not self.has_timed_samples or not delta or not plot.contains(position)
                or self._drag is not None or self._region_drag is not None):
            event.ignore()
            return
        steps = max(-20., min(20., delta / 120.))
        modifiers = event.modifiers()
        trace_only = bool(modifiers & Qt.KeyboardModifier.ControlModifier)
        time_only = bool(modifiers & Qt.KeyboardModifier.ShiftModifier)
        self.zoom(
            ZOOM_IN_FACTOR ** steps,
            time_fraction=(position.y() - plot.top()) / plot.height(),
            trace_fraction=(position.x() - plot.left()) / plot.width(),
            horizontal=trace_only,
            both_axes=not (trace_only or time_only),
        )
        event.accept()

    def mousePressEvent(self, event):
        self.clear_trace_hover()
        if self.region_mode and self.frame_pending():
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and self.has_timed_samples and self.plot_rect().contains(event.position()):
            self.setFocus(Qt.FocusReason.MouseFocusReason)
            if self.region_mode:
                kind = self._region_hit(event.position(), event.modifiers())
                self._region_drag = dict(origin=QPointF(event.position()), kind=kind,
                    data_origin=self._region_position(event.position()), original=self.region, moved=False)
                self._region_draft = None
                self.setCursor(self._region_cursor(kind))
                event.accept()
                return
            self._drag = (event.position(), self.window, self.trace_window, self.plot_rect())
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()

    def mouseReleaseEvent(self, event):
        if self._region_drag is not None and event.button() == Qt.MouseButton.LeftButton:
            self._update_region_drag(event.position())
            candidate = self._region_draft
            self._region_drag = self._region_draft = None
            if candidate is not None:
                self.set_region(candidate)
            self.setCursor(Qt.CursorShape.CrossCursor)
            self.update()
            event.accept()
            return
        if self._drag and (self._drag[0]-event.position()).manhattanLength()<4 and not self.frame_pending():
            hit=self.sample_at(event.position())
            if hit:
                self.set_selected_trace(hit[0])
                self.sample_picked.emit(hit)
        self._drag = None
        self.unsetCursor()
        super().mouseReleaseEvent(event)

    def mouseMoveEvent(self, event):
        if self._region_drag is not None:
            self._update_region_drag(event.position())
        elif self._drag:
            origin, (t0,t1), (x0,x1), r = self._drag
            dx = (origin.x()-event.position().x())/r.width()*(x1-x0)
            dt = (origin.y()-event.position().y())/r.height()*(t1-t0)
            self.set_view((t0+dt,t1+dt), (x0+dx,x1+dx))
        elif self.region_mode:
            self.setCursor(self._region_cursor(self._region_hit(event.position(), event.modifiers())))
        pending = self.frame_pending()
        if not pending and self._drag is None and self._region_drag is None:
            self.update_trace_hover(event.position())
        hit = None if pending else self.sample_at(event.position())
        if hit:
            j, k = hit
            trace, a = self.preview.traces[j], self.preview.samples[j]
            station = f' · Station {self.station_label(trace)}' if trace.receiver_station is not None else ''
            line = f" · Line {str(trace.receiver_line).removesuffix('.0')}" if trace.receiver_line is not None else ''
            self.cursor.emit(f'İz {trace.number}{station}{line} · CS {trace.channel_set} · t={trace.t0+k*trace.dt:.6f} s · örnek {k} · ham decode={a[k]:.7g}')
        self.sample_hovered.emit(hit)

    def leaveEvent(self, event):
        self.clear_trace_hover()
        self.sample_hovered.emit(None)
        super().leaveEvent(event)

    def hideEvent(self, event):
        self.clear_trace_hover()
        super().hideEvent(event)

    def mouseDoubleClickEvent(self, event):
        if self.region_mode:
            event.accept()
            return
        self.reset_view()
