"""Map time boundaries in seconds to indices on a validated native sample grid."""
import math
import sys


def ceil_sample(seconds, t0, dt, *, inclusive_end=False):
    """First index at or after the boundary, or strictly after an inclusive end."""
    value = (seconds - t0) / dt
    if not math.isfinite(value):
        raise ValueError('Zaman/örnek indeksi sonlu değil.')
    scale = max(1., abs(seconds / dt), abs(t0 / dt), abs(value))
    if not math.isfinite(scale):
        raise ValueError('Zaman/örnek oranı float64 aralığını aşıyor.')
    # Snap only arithmetic roundoff at a sample boundary, not arbitrary time.
    nearest = round(value)
    if abs(value - nearest) <= 8 * sys.float_info.epsilon * scale:
        value = nearest
    return math.floor(value) + 1 if inclusive_end else math.ceil(value)
