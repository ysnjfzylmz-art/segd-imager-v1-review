"""Render a shot viewport into a private QImage without constructing a QWidget.

Qt supports QPainter on independent QImages in workers. All widget dimensions,
font and display settings are copied on the UI thread. Read-only seismic
buffers may be shared. No QWidget method or UI cache is called by the worker.
The UI accepts the image only through the complete Waveform.render_key.
"""
from math import ceil

import numpy as np
from PySide6.QtCore import QRect
from PySide6.QtGui import QImage, QPainter

from segd_imager.ui.waveform import Waveform, _DisplayCache, _FRAME_CACHE_BYTES, automatic_drawing


class _RenderState:
    # These methods read only the explicit state below; they make no QWidget
    # calls. Keeping one implementation gives exactly the same pixels on both
    # execution paths, including gap flags and positive-only variable area.
    plot_rect = Waveform.plot_rect
    render_key = Waveform.render_key
    _native_settings = Waveform._native_settings
    _paint_frame = Waveform._paint_frame
    _paint_wiggle = Waveform._paint_wiggle
    _paint_density = Waveform._paint_density
    _density_column = Waveform._density_column
    _filter_flag_runs = staticmethod(Waveform._filter_flag_runs)
    has_station_labels = Waveform.has_station_labels
    station_label = staticmethod(Waveform.station_label)
    render_amplitudes = Waveform.render_amplitudes
    gain_active = Waveform.gain_active
    spectral_settings = Waveform.spectral_settings

    def width(self): return self._width
    def height(self): return self._height
    def rect(self): return QRect(0, 0, self._width, self._height)
    def devicePixelRatioF(self): return self._dpr
    def font(self): return self._font
    def logicalDpiX(self): return self._dpi_x
    def logicalDpiY(self): return self._dpi_y
    @property
    def has_timed_samples(self): return bool(self._timed_indices)
    @property
    def field_filter_result(self): return self._field_result


def _render_state(recipe):
    width, height = ceil(recipe['_width'] * recipe['_dpr']), ceil(recipe['_height'] * recipe['_dpr'])
    if not 0 < width * height * 4 <= _FRAME_CACHE_BYTES:
        return None
    state = _RenderState()
    state.__dict__.update(recipe)
    # Private caches keep worker rendering independent of the GUI cache.
    state._path_cache, state._density_cache = _DisplayCache(0), _DisplayCache(0)
    return state


def capture_viewport(waveform):
    """Capture the active view on the GUI thread before queuing a render."""
    if not waveform.has_timed_samples:
        return None
    state = _render_state(waveform.render_recipe())
    if state is None:
        return None
    state.preview = waveform.preview
    state.window, state.trace_window = waveform.window, waveform.trace_window
    state._timed_indices, state._line_breaks = waveform._timed_indices, waveform._line_breaks
    state.scale = waveform.scale
    state.trace_scales = tuple(waveform.trace_scales)
    state.centers = tuple(waveform.centers)
    state.display_samples = tuple(waveform.display_samples)
    state.band_enabled, state.band_corners = waveform.band_enabled, waveform.band_corners
    state.center_dc, state.per_trace = waveform.center_dc, waveform.per_trace
    state.filter_chain, state.field_filter = waveform.filter_chain, waveform.field_filter
    state._field_result = waveform.field_filter_result
    state.display_status = {key: waveform.display_status.get(key) for key in ('edge_samples', 'error')}
    state.gain_status = {'error': waveform.gain_status.get('error')}
    state._gain_cache = waveform._gain_cache
    state._gain_normalized = waveform._gain_normalized
    return state


def _overview_state(preview, native, settings, gain, reference, recipe):
    if recipe is None or (recipe['gain_parameters'].varying and gain is None):
        return None
    state = _render_state(recipe)
    if state is None:
        return None
    state.preview = preview
    state.display_samples, state.centers = native.samples, native.centers
    state.scale, _ = reference
    spectral, corners, state.center_dc, state.per_trace = settings
    state.filter_chain = spectral if isinstance(spectral, tuple) else ()
    state.field_filter = None if isinstance(spectral, tuple) else spectral
    state.band_enabled = corners is not None
    state.band_corners = corners
    state._field_result = native.field_result
    state.display_status = dict(native.status)
    state.gain_status = {}
    state._gain_cache, state._gain_normalized = gain, gain[2] if gain is not None else None
    floor = max(state.scale * 1e-6, np.finfo(float).tiny)
    state.trace_scales = ([max(v, floor) if v is not None else state.scale for v in native.local_scales]
                          if state.per_trace else [state.scale] * len(native.samples))
    state._timed_indices = tuple(j for j, (t, a) in enumerate(zip(preview.traces, preview.samples))
                                 if t.timing_known and a.size)
    if not state._timed_indices:
        return None
    state.window = (min(preview.traces[j].t0 for j in state._timed_indices),
                    max(preview.traces[j].t0 + max(1, len(preview.samples[j]) - 1) * preview.traces[j].dt
                        for j in state._timed_indices))
    state.trace_window = 0., float(len(preview.samples))
    if recipe.get('auto_display'):
        state.mode = automatic_drawing(state.width(), state._dpr, len(preview.samples))
    state._line_breaks = tuple(j for j, (a, b) in enumerate(zip(preview.traces, preview.traces[1:]), 1)
                               if a.receiver_line != b.receiver_line)
    return state


def overview_frame_key(preview, native, settings, gain, reference, recipe):
    state = _overview_state(preview, native, settings, gain, reference, recipe)
    return state.render_key() if state is not None else None


def prepare_overview_frame(preview, native, settings, gain, reference, recipe, *, cancel=None, saved=None):
    state = _overview_state(preview, native, settings, gain, reference, recipe)
    if state is None:
        return None
    key = state.render_key()
    if saved and key in saved:
        return saved[key]
    return prepare_viewport_frame(state, cancel=cancel)


def prepare_viewport_frame(state, *, cancel=None):
    """Paint the captured scene in a worker and return the matching render key."""
    if state is None:
        return None
    if cancel is not None and cancel.is_set():
        raise InterruptedError('Önizleme çizimi iptal edildi.')
    state._render_cancel = cancel
    key = state.render_key()
    image = QImage(key[0], key[1], QImage.Format.Format_RGB32)
    if image.isNull():
        return None
    image.setDevicePixelRatio(state._dpr)
    image.setDotsPerMeterX(round(state._dpi_x / .0254))
    image.setDotsPerMeterY(round(state._dpi_y / .0254))
    painter = QPainter(image)
    painter.setFont(state._font)
    try:
        state._paint_frame(painter)
    finally:
        painter.end()
    return key, image
