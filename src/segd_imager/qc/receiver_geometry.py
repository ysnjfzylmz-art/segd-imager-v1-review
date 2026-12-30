"""Validate the receiver coordinate used by a conventional 2-D FFT.

No interpolation or coordinate transformation. The 1% station-position
tolerance bounds the phase-coordinate error at spatial Nyquist to 1.8 degrees.
The 1 mm floor accommodates coordinate serialization precision.
"""
import math

import numpy as np

from segd_imager.render.trace_identity import acquisition_group


GEOMETRY_VERSION = 'fk-receiver-grid-1'
RELATIVE_POSITION_TOLERANCE = .01
ABSOLUTE_POSITION_TOLERANCE_M = .001


def verified_line_geometry(traces):
    if len(traces) < 2:
        raise ValueError('Fiziksel F–K için en az iki alıcı konumu gerekli.')
    first = traces[0]
    if (first.receiver_line is None or not math.isfinite(first.receiver_line) or
            any(t.receiver_line != first.receiver_line or acquisition_group(t) != acquisition_group(first)
                for t in traces)):
        raise ValueError('Metre ölçeği tek alıcı hattı ve tek tarama grubu gerektirir.')
    positions = [t.receiver_position for t in traces]
    if any(p is None for p in positions):
        raise ValueError('SEG-D içinde geçerli, iyi kaliteli ve metre birimli alıcı geometrisi eksik.')
    if len({p.crs_signature for p in positions}) != 1:
        raise ValueError('Alıcıların koordinat sistemi tanımları uyuşmuyor.')
    if len({p.position_type for p in positions}) != 1:
        raise ValueError('Planlanan ve ölçülen alıcı konum türleri aynı ızgarada birleştirilemez.')
    coordinates = np.array([(p.easting_m, p.northing_m) for p in positions], dtype=np.float64)
    if not np.isfinite(coordinates).all():
        raise ValueError('Alıcı koordinatları sonlu olmalı.')
    # Least-squares 2-D line against ordinal, keeping the existing trace order.
    # Checking all residuals catches skips, reversals and bends as well as
    # spacing errors. Euclidean-neighbor lengths alone would miss curved lines.
    x = np.arange(len(traces), dtype=np.float64)
    centered = x - x.mean()
    local = coordinates - coordinates[0]
    center = local.mean(axis=0)
    vector = (centered @ local) / (centered @ centered)
    dx = float(np.linalg.norm(vector))
    if not math.isfinite(dx) or dx <= 0 or not math.isfinite(1 / dx):
        raise ValueError('Alıcı aralığı pozitif ve sonlu olmalı.')
    residual = local - (center + centered[:, None] * vector)
    maximum = float(np.linalg.norm(residual, axis=1).max())
    tolerance = max(ABSOLUTE_POSITION_TOLERANCE_M, RELATIVE_POSITION_TOLERANCE * dx)
    if maximum > tolerance:
        raise ValueError(f'Alıcı geometrisi düzenli doğrusal ızgaraya uymuyor. '
                         f'En büyük konum farkı {maximum:.3g} m, tolerans {tolerance:.3g} m.')
    steps = np.linalg.norm(np.diff(coordinates, axis=0), axis=1)
    return dict(algorithm_version=GEOMETRY_VERSION, spacing_m=dx, receiver_line=first.receiver_line,
                position_type=positions[0].position_type,
                crs_id=positions[0].crs_id, crs_signature=positions[0].crs_signature,
                max_position_error_m=maximum, position_tolerance_m=tolerance,
                nyquist_coordinate_phase_error_degrees=180 * maximum / dx,
                minimum_neighbor_distance_m=float(steps.min()), maximum_neighbor_distance_m=float(steps.max()),
                direction_easting=float(vector[0] / dx), direction_northing=float(vector[1] / dx),
                coordinate_source='segd_receiver_position_blocks',
                resampling=False, distance_definition='horizontal_projected_line_in_trace_order')
