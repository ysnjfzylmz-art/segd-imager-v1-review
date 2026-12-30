"""Display coordinates only: time in seconds, trace edges in ordinal indices."""
from math import ceil, floor, isfinite, log10


def bounded_window(start, span, extent, minimum):
    """Clamp without zero filling or changing sample coordinates."""
    low, high = extent
    if not all(isfinite(v) for v in (start, span, low, high, minimum)) or high <= low or span <= 0:
        raise ValueError('Viewport requires finite, positive ranges')
    span = min(high-low, max(minimum, span))
    start = min(high-span, max(low, start))
    return start, start+span


def axis_ticks(low, high, pixels, minimum_pixels=70):
    """Readable 1/2/5 ticks; no synthetic time-origin shift."""
    target = (high-low)/max(1, pixels/minimum_pixels)
    power = 10.**floor(log10(max(target, 1e-12)))
    step = next(v*power for v in (1, 2, 5, 10) if v*power >= target)
    first, last = ceil(low/step-1e-10), floor(high/step+1e-10)
    return [i*step for i in range(first, last+1)], step
