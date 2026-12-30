"""Ordered, display-only trace paths; algorithm_version trace-extrema-path-1.

The coordinates remain original sample indices and decoded amplitudes. At
high vertical compression, first/last/min/max samples are kept per pixel row
in their original time order. This retains spikes, but makes no claim that
phase or individual cycles remain readable below the display resolution.
The result is render LOD and must never become a processing input.
"""
from __future__ import annotations

from math import ceil, floor, isfinite

import numpy as np

from segd_imager.render.display import display_samples_with_gaps


def trace_segments(values, t0, dt, time_window, pixels):
    """Return separate finite paths as ``(int64 indices, float64 values)``.

    ``t0``, ``dt`` and ``time_window`` are seconds; ``pixels`` is a positive
    integer height. The visible floor/ceil sample range includes one further
    neighbor on either side for clipping. Missing samples split paths before
    LOD selection, so neither missing intervals nor their polarity are filled.
    All returned arrays are read-only. The source and its flags are unchanged.
    """
    if not isfinite(t0) or not isfinite(dt) or dt <= 0:
        raise ValueError('Trace path requires finite t0 and positive dt')
    if len(time_window) != 2:
        raise ValueError('Trace path requires two time bounds')
    low, high = time_window
    if not all(isfinite(v) for v in (low, high)) or high <= low:
        raise ValueError('Trace path requires a finite increasing time window')
    if isinstance(pixels, (bool, np.bool_)) or not isfinite(pixels) or pixels < 1 or int(pixels) != pixels:
        raise ValueError('Trace path requires a positive integer pixel height')
    pixels = int(pixels)
    duration = high-low
    relative_low, relative_high = (low-t0)/dt, (high-t0)/dt
    if not all(isfinite(v) for v in (duration, relative_low, relative_high)):
        raise ValueError('Trace path coordinate range is not representable')
    if np.iscomplexobj(values):
        raise ValueError('Trace path requires real amplitudes')
    source = display_samples_with_gaps(values)
    if source.ndim != 1:
        raise ValueError('Trace path requires one-dimensional amplitudes')
    first = max(0, floor(relative_low)-1)
    stop = min(len(source), ceil(relative_high)+2)
    if first >= stop:
        return []

    finite = np.isfinite(source[first:stop])
    if finite.all():
        spans = ((first, stop),)
    else:
        boundaries = np.flatnonzero(np.diff(np.r_[False, finite, False]))
        spans = zip(boundaries[::2] + first, boundaries[1::2] + first)
    segments = []
    for begin, end in spans:
        indices = np.arange(begin, end, dtype=np.int64)
        if len(indices) > 4*pixels:
            # Relative sample coordinates avoid subtracting two large absolute
            # times for every sample. Neighbors may occupy rows -1 or pixels.
            rows = np.floor((indices-relative_low)/(relative_high-relative_low)*pixels).astype(np.int64)
            cuts = np.r_[0, np.flatnonzero(np.diff(rows)) + 1, len(indices)]
            starts, counts = cuts[:-1], np.diff(cuts)
            amplitudes = source[begin:end]
            keep = np.zeros(len(indices), dtype=bool)
            keep[starts] = keep[cuts[1:] - 1] = True
            # First tied extremum per row, matching argmin/argmax. The mask
            # emits points in original time order without a sort.
            for reduction in (np.minimum, np.maximum):
                extrema = reduction.reduceat(amplitudes, starts)
                candidates = np.where(amplitudes == np.repeat(extrema, counts), indices, end)
                keep[np.minimum.reduceat(candidates, starts) - begin] = True
            indices = indices[keep]
            amplitudes = source[indices]
        else:
            amplitudes = source[begin:end].copy()
        indices.setflags(write=False)
        amplitudes.setflags(write=False)
        segments.append((indices, amplitudes))
    return segments
