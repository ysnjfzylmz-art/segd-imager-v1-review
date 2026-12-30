"""Float64 display-only transforms, never processing/stack input.

display-cosine-band-1: real nonnegative cosine-ramp DFT transfer function,
reflect padding, finite segments independently. Zero phase in the interior;
finite record edges are marked and are not an acquisition timing reference.
"""
from dataclasses import dataclass
import math

from functools import lru_cache

import numpy as np


DISPLAY_AMPLITUDE_MIN = .01
DISPLAY_AMPLITUDE_MAX = 100.
DISPLAY_AMPLITUDE_DECIMALS = 4


def display_samples_with_gaps(values):
    """Preserve missing samples for display operations that consume plain arrays.

    Borrow the original decoded float64 ndarray. Only a NumPy mask needs
    materializing as NaN so the hidden payload cannot affect neighboring data.
    """
    if not np.ma.isMaskedArray(values):
        return np.asarray(values, dtype=np.float64)
    samples = np.array(values, dtype=np.float64, copy=True)
    samples[np.ma.getmaskarray(values)] = np.nan
    samples.setflags(write=False)
    return samples


@dataclass
class BandResult:
    values: np.ndarray
    edge_samples: int
    applied_segments: int
    skipped_samples: int


def validate_band(dt, corners):
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError('Pozitif, bilinen dt gerekli.')
    if len(corners) != 4 or not all(math.isfinite(v) for v in corners):
        raise ValueError('Dört sonlu bant köşesi gerekli.')
    if not 0 < corners[0] < corners[1] < corners[2] < corners[3] < .5/dt:
        raise ValueError(f'0 < f1 < f2 < f3 < f4 < Nyquist ({.5/dt:g} Hz) gerekli.')
    pad = math.ceil(1/(min(corners[1]-corners[0], corners[3]-corners[2])*dt))
    if pad > 2048:
        raise ValueError('Geçiş bandı çok dar: display padding bütçesi 2048 örnek.')
    return pad


def cosine_response(frequencies, corners):
    f1,f2,f3,f4 = corners
    result = np.zeros_like(frequencies,dtype=np.float64)
    result[(frequencies>=f2)&(frequencies<=f3)] = 1.
    lo=(frequencies>f1)&(frequencies<f2)
    hi=(frequencies>f3)&(frequencies<f4)
    result[lo]=.5-.5*np.cos(np.pi*(frequencies[lo]-f1)/(f2-f1))
    result[hi]=.5+.5*np.cos(np.pi*(frequencies[hi]-f3)/(f4-f3))
    return result


@lru_cache(maxsize=8)
def _cosine_grid(size, dt, corners):
    """Only the transfer function is reusable across traces, never the signal."""
    response = cosine_response(np.fft.rfftfreq(size, dt), corners)
    response.setflags(write=False)
    return response


def bandpass_display(values, dt, corners=(10.,15.,180.,240.)):
    pad=validate_band(dt,corners)
    source=display_samples_with_gaps(values)
    if source.ndim != 1:
        raise ValueError('Tek boyutlu iz gerekli.')
    output=np.full(source.shape,np.nan,dtype=np.float64)
    finite=np.isfinite(source)
    if finite.all() and source.size:
        spans = ((0, source.size),)
    else:
        changes=np.flatnonzero(np.diff(np.r_[False,finite,False].astype(np.int8)))
        spans = zip(changes[::2],changes[1::2])
    applied=skipped=0
    for begin,end in spans:
        segment=source[begin:end]
        if len(segment)<max(32,2*pad+3):
            skipped+=len(segment)
            continue
        centered=segment-float(np.mean(segment))
        padded=np.pad(centered,(pad,pad),mode='reflect')
        response = _cosine_grid(len(padded), dt, tuple(corners))
        transformed=np.fft.irfft(np.fft.rfft(padded)*response,n=len(padded))
        output[begin:end]=transformed[pad:pad+len(segment)]
        applied+=1
    output.setflags(write=False)
    return BandResult(output,pad,applied,skipped)


# Endpoint colors are ordered as negative, zero and positive amplitudes.
DENSITY_PALETTES = {
    'blue_red': ('Mavi / Kırmızı', (169, 53, 49), (255, 255, 255), (35, 87, 133), 'kırmızı (−) / mavi (+)'),
    'gray': ('Gri tonlama', (250, 250, 250), (145, 145, 145), (12, 12, 12), 'açık (−) / koyu (+)'),
    'blue_orange': ('Mavi / Turuncu', (26, 70, 112), (255, 255, 255), (164, 68, 15), 'mavi (−) / turuncu (+)'),
}


@lru_cache(maxsize=3)
def density_palette(name):
    _, negative, center, positive, _ = DENSITY_PALETTES[name]
    ramp = np.concatenate((np.linspace(negative, center, 256)[:-1], np.linspace(center, positive, 256)))
    colors = np.full((512, 4), 255, dtype=np.uint8)
    colors[:511, :3] = np.rint(ramp).astype(np.uint8)
    colors[511, :3] = (225, 231, 239)
    colors.setflags(write=False)
    return colors


@lru_cache(maxsize=32)
def _density_grid(size, t0, dt, time_window, pixels):
    edges = (np.linspace(*time_window, pixels + 1) - t0) / dt + .5
    grid = np.arange(size + 1, dtype=np.float64)
    if edges[-1] - edges[0] < pixels:
        positions = (edges[:-1] + edges[1:]) * .5 - .5
        valid = (positions >= -.5) & (positions < size - .5)
        return grid, positions, valid, None
    return grid, edges, (edges[:-1] >= 0) & (edges[1:] <= size), np.diff(edges)


@lru_cache(maxsize=32)
def _density_extrema_grid(size, t0, dt, time_window, pixels):
    edges = (np.linspace(*time_window, pixels // 2 + 1) - t0) / dt
    nearest = np.rint(edges)
    tolerance = 8 * np.finfo(float).eps * np.maximum(1., np.maximum(np.abs(edges), abs(t0 / dt)))
    edges = np.where(np.abs(edges - nearest) <= tolerance, nearest, edges)
    starts = np.clip(np.ceil(edges[:-1]), 0, size).astype(np.int64)
    stops = np.clip(np.ceil(edges[1:]), 0, size).astype(np.int64)
    stops[-1] = min(size, max(stops[-1], int(np.floor(edges[-1])) + 1))
    selected = np.flatnonzero((edges[:-1] >= -.5) & (edges[1:] <= size - .5) & (stops > starts))
    begin, end = (starts[selected[0]], stops[selected[-1]]) if selected.size else (0, 0)
    cuts = starts[selected] - begin
    counts = stops[selected] - starts[selected]
    indices = np.arange(end - begin)
    for values in (selected, cuts, counts, indices):
        values.setflags(write=False)
    return begin, end, selected, cuts, counts, indices


def density_column(values, t0, dt, time_window, pixels):
    """Paired signed extrema in time order at overview; interpolation at detail.

    Two physical rows represent each compressed time bin. Both polarities
    survive without averaging or rectification; sub-bin timing is unresolved.
    Any missing sample in the bin invalidates both rows. An odd trailing row
    repeats the last row. This raster is display-only, never spectral input.
    """
    a = display_samples_with_gaps(values)
    if not a.size:
        return np.full(pixels, np.nan)
    grid, coordinates, in_bounds, width = _density_grid(len(a), t0, dt, tuple(time_window), pixels)
    finite = np.isfinite(a)
    complete = bool(finite.all())
    if width is None:
        samples = np.interp(coordinates, grid[:-1], a if complete else np.where(finite, a, np.nan))
        samples[~in_bounds] = np.nan
        return samples
    if pixels < 2:
        raise ValueError('Bipolar density overview requires at least two physical rows')
    # Sample centers are assigned to half-open bins, including the final
    # displayed endpoint. Outside half-cell acquisition coverage stays blank.
    begin, end, selected, cuts, counts, indices = _density_extrema_grid(len(a), t0, dt, tuple(time_window), pixels)
    result = np.full(pixels, np.nan)
    if selected.size:
        source = a[begin:end]
        source = source if complete else np.where(finite[begin:end], source, np.nan)
        minimum, maximum = np.minimum.reduceat(source, cuts), np.maximum.reduceat(source, cuts)
        imin = np.minimum.reduceat(np.where(source == np.repeat(minimum, counts), indices, source.size), cuts)
        imax = np.minimum.reduceat(np.where(source == np.repeat(maximum, counts), indices, source.size), cuts)
        first_minimum = imin <= imax
        result[2 * selected] = np.where(first_minimum, minimum, maximum)
        result[2 * selected + 1] = np.where(first_minimum, maximum, minimum)
    if pixels % 2:
        result[-1] = result[-2]
    return result
