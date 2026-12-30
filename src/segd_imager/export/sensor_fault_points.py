"""Export confirmed Daily Sensor QC faults as projected point observations."""

import csv
from pathlib import Path
from tempfile import NamedTemporaryFile


_POINT_COLUMNS = ('ffid', 'easting_m', 'northing_m', 'fault_name')


def fault_export_rows(report, criterion, *, include_recovered=False):
    """Select fault observations that have no strictly later verified pass."""
    last_pass = {} if include_recovered else report.get('last_receiver_pass', {})
    rows = []
    for row in report.get('fault_rows', ()):
        if criterion not in row['criteria']:
            continue
        # An observation from a different position layer cannot clear a fault.
        # Only after recovery is resolved do we deduplicate XY for the map.
        location = row['crs_signature'], row['easting_m'], row['northing_m'], row.get('position_type')
        passed_at = last_pass.get((*location, criterion))
        if passed_at is None or row['shot_order'] >= passed_at:
            rows.append(row)
    return tuple(rows)


def write_fault_points(path, rows, fault_name) -> int:
    """Write one row per exact coordinate pair, using the first matching observation."""
    target = Path(path)
    temporary = None
    frame = None
    locations = set()
    try:
        with NamedTemporaryFile(mode='w', encoding='utf-8', newline='',
                                dir=target.parent, suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
            writer = csv.writer(stream, delimiter='\t', lineterminator='\n')
            writer.writerow(_POINT_COLUMNS)
            for row in rows:
                if frame is None:
                    frame = row['crs_signature']
                elif frame != row['crs_signature']:
                    raise ValueError('Seçili hatalar birden fazla koordinat sisteminde. '
                                     'Her koordinat sistemini ayrı değerlendirip TXT olarak kaydedin.')
                location = row['easting_m'], row['northing_m']
                if location in locations:
                    continue
                writer.writerow((row['ffid'], *location, fault_name))
                locations.add(location)
        temporary.replace(target)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return len(locations)
