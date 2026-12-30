"""Bounded, explicitly declared horizontal geometry; no SEG-D/sample changes.

The CSV is a user supplied override, not evidence that survey geometry is verified.
It joins full record metadata by UID and zero-based trace index, never FFID or name.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
import io
import json
import math
from pathlib import Path
import re
from typing import Iterable

from segd_imager.io.segd.reader import Record


ALGORITHM_VERSION = 'geometry-csv-1'
MAX_FILE_BYTES = 64 * 1024 * 1024
MAX_ROWS = 100_000
MAX_FIELD_CHARS = 4096
MAX_DIAGNOSTICS = 20
MAX_INTEGER = 2**31 - 1
CSV_COLUMNS = ('record_uid', 'trace_index', 'trace_number', 'channel_set',
               'source_id', 'receiver_id', 'sx_m', 'sy_m', 'rx_m', 'ry_m')


class GeometryError(ValueError):
    """A controlled geometry schema, budget or I/O failure."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _identity(value: str, name: str) -> str:
    if (not isinstance(value, str) or not value or value != value.strip()
            or len(value) > MAX_FIELD_CHARS or any(ord(c) < 32 for c in value)):
        raise GeometryError('InvalidIdentity', f'{name}: boş/geçersiz veya çok uzun kimlik.')
    return value


def _integer(value: int, name: str, maximum: int = MAX_INTEGER) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= maximum:
        raise GeometryError('InvalidInteger', f'{name}: 0..{maximum} aralığında tamsayı gerekli.')
    return value


def _coordinate(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise GeometryError('InvalidCoordinate', f'{name}: sonlu metre değeri gerekli.')
    try:
        result = float(value)
    except (ValueError, OverflowError) as exc:
        raise GeometryError('InvalidCoordinate', f'{name}: sonlu metre değeri gerekli.') from exc
    if not math.isfinite(result):
        raise GeometryError('InvalidCoordinate', f'{name}: NaN/Infinity kabul edilmez.')
    return result


@dataclass(frozen=True)
class GeometryFrame:
    frame_id: str
    kind: str

    def __post_init__(self):
        _identity(self.frame_id, 'frame_id')
        if self.frame_id.casefold() in {'unknown', 'none', 'null', 'unset', 'bilinmiyor'}:
            raise GeometryError('UnknownFrame', 'Koordinat çerçevesi açıkça tanımlanmalı.')
        if not isinstance(self.kind, str) or self.kind not in {'local_metric', 'projected_metric'}:
            raise GeometryError('InvalidFrame', 'Yerel veya projeksiyonlu metrik çerçeve gerekli.')

    def report(self) -> dict:
        return {'frame_id': self.frame_id, 'kind': self.kind, 'units': 'm',
                'axis_order': ['Easting', 'Northing']}


@dataclass(frozen=True)
class GeometryRow:
    record_uid: str
    trace_index: int
    trace_number: int
    channel_set: int
    source_id: str
    receiver_id: str
    sx_m: float
    sy_m: float
    rx_m: float
    ry_m: float

    def __post_init__(self):
        for name in ('record_uid', 'source_id', 'receiver_id'):
            _identity(getattr(self, name), name)
        _integer(self.trace_index, 'trace_index', MAX_ROWS - 1)
        _integer(self.trace_number, 'trace_number')
        _integer(self.channel_set, 'channel_set')
        for name in ('sx_m', 'sy_m', 'rx_m', 'ry_m'):
            object.__setattr__(self, name, _coordinate(getattr(self, name), name))


@dataclass(frozen=True)
class GeometryTable:
    rows: tuple[GeometryRow, ...]
    frame: GeometryFrame
    source_path: str
    source_sha256: str
    geometry_version: str

    def __post_init__(self):
        if not isinstance(self.rows, tuple) or len(self.rows) > MAX_ROWS:
            raise GeometryError('RowBudget', 'Geometri satır bütçesi aşıldı veya rows tuple değil.')
        if not isinstance(self.frame, GeometryFrame):
            raise GeometryError('InvalidFrame', 'Açık GeometryFrame gerekli.')
        keys = set()
        for row in self.rows:
            if not isinstance(row, GeometryRow):
                raise GeometryError('InvalidRow', 'GeometryRow gerekli.')
            key = (row.record_uid, row.trace_index)
            if key in keys:
                raise GeometryError('DuplicateTraceKey', 'Aynı UID/trace_index birden fazla satırda.')
            keys.add(key)


def _csv_path(path: str | Path) -> Path:
    result = Path(path)
    if result.suffix.casefold() != '.csv':
        raise GeometryError('InvalidPath', 'Geometri dosyası .csv uzantılı olmalı.')
    return result


def _parse_integer(value: str, name: str, maximum: int = MAX_INTEGER) -> int:
    if not re.fullmatch(r'[0-9]+', value):
        raise GeometryError('InvalidInteger', f'{name}: negatif olmayan ondalık tamsayı gerekli.')
    # Bound string conversion as well as the resulting number.
    if len(value) > 10:
        raise GeometryError('InvalidInteger', f'{name}: tamsayı sınırı aşıldı.')
    return _integer(int(value), name, maximum)


def load_geometry_csv(path: str | Path, frame: GeometryFrame) -> GeometryTable:
    """Load strict UTF-8/BOM CSV in metres in the caller-declared horizontal frame."""
    if not isinstance(frame, GeometryFrame):
        raise GeometryError('InvalidFrame', 'CSV için açık GeometryFrame gerekli.')
    source = _csv_path(path)
    try:
        before = source.stat()
        if before.st_size > MAX_FILE_BYTES:
            raise GeometryError('FileBudget', 'Geometri CSV 64 MiB sınırını aşıyor.')
        with source.open('rb') as handle:
            raw = handle.read(MAX_FILE_BYTES + 1)
        after = source.stat()
    except OSError as exc:
        raise GeometryError('GeometryIO', f'Geometri okunamadı: {exc}') from exc
    if len(raw) > MAX_FILE_BYTES:
        raise GeometryError('FileBudget', 'Geometri CSV 64 MiB sınırını aşıyor.')
    if (before.st_size, before.st_mtime_ns, before.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino):
        raise GeometryError('SourceChanged', 'Geometri CSV okunurken değişti; yeniden yükleyin.')
    try:
        decoded = raw.decode('utf-8-sig')
    except UnicodeError as exc:
        raise GeometryError('InvalidEncoding', 'Geometri CSV UTF-8 olmalı.') from exc
    rows = []
    keys = set()
    try:
        reader = csv.reader(io.StringIO(decoded, newline=''), strict=True)
        header = next(reader, None)
        if header != list(CSV_COLUMNS):
            raise GeometryError('InvalidHeader', 'CSV başlıkları gerekli sırada ve tekil olmalı.')
        for line_number, cells in enumerate(reader, 2):
            if len(rows) >= MAX_ROWS:
                raise GeometryError('RowBudget', 'Geometri CSV satır bütçesini aşıyor.')
            if len(cells) != len(CSV_COLUMNS):
                raise GeometryError('InvalidRow', f'Satır {line_number}: alan sayısı yanlış.')
            if any(not cell or len(cell) > MAX_FIELD_CHARS or '\x00' in cell for cell in cells):
                raise GeometryError('InvalidField', f'Satır {line_number}: boş/geçersiz veya uzun alan.')
            values = dict(zip(CSV_COLUMNS, cells))
            try:
                coords = [float(values[name]) for name in ('sx_m', 'sy_m', 'rx_m', 'ry_m')]
            except (ValueError, OverflowError) as exc:
                raise GeometryError('InvalidCoordinate', f'Satır {line_number}: koordinat sayı olmalı.') from exc
            row = GeometryRow(values['record_uid'], _parse_integer(values['trace_index'], 'trace_index', MAX_ROWS - 1),
                              _parse_integer(values['trace_number'], 'trace_number'),
                              _parse_integer(values['channel_set'], 'channel_set'),
                              values['source_id'], values['receiver_id'], *coords)
            key = (row.record_uid, row.trace_index)
            if key in keys:
                raise GeometryError('DuplicateTraceKey', f'Satır {line_number}: yinelenen UID/trace_index.')
            keys.add(key)
            rows.append(row)
    except csv.Error as exc:
        raise GeometryError('InvalidCSV', f'Geometri CSV çözümlenemedi: {exc}') from exc
    digest = hashlib.sha256(raw).hexdigest()
    content = {'algorithm_version': ALGORITHM_VERSION, 'source_sha256': digest, 'frame': frame.report()}
    version = hashlib.sha256(json.dumps(content, sort_keys=True, ensure_ascii=False,
                                        separators=(',', ':')).encode('utf-8')).hexdigest()
    return GeometryTable(tuple(rows), frame, str(source.resolve()), digest, version)


def _record_index(records: Iterable[Record]) -> dict:
    requested = {}
    record_uids = set()
    for ordinal, record in enumerate(records):
        if ordinal >= MAX_ROWS:
            raise GeometryError('RecordBudget', 'Kayıt metadata bütçesi aşıldı.')
        _identity(record.uid, 'record_uid')
        if record.uid in record_uids:
            raise GeometryError('DuplicateRecordUID', 'Aynı kayıt UID birden fazla kez seçildi.')
        record_uids.add(record.uid)
        for index, trace in enumerate(record.traces):
            if len(requested) >= MAX_ROWS:
                raise GeometryError('TraceBudget', 'Geometri eşleme iz bütçesi aşıldı.')
            _integer(trace.number, 'trace_number')
            _integer(trace.channel_set, 'channel_set')
            requested[(record.uid, index)] = trace
    return requested


def write_geometry_template(path: str | Path, records: Iterable[Record]) -> None:
    """Exclusively create a blank-geometry template from full trace metadata only."""
    destination = _csv_path(path)
    # Snapshot only record objects/metadata, never sample buffers.
    source_records = []
    for ordinal, record in enumerate(records):
        if ordinal >= MAX_ROWS:
            raise GeometryError('RecordBudget', 'Kayıt metadata bütçesi aşıldı.')
        source_records.append(record)
        if destination.resolve() == Path(record.path).resolve():
            raise GeometryError('SourceOverwrite', 'Ham SEG-D dosyasının üzerine yazılamaz.')
    requested = _record_index(source_records)
    if destination.exists():
        raise GeometryError('DestinationExists', 'Şablon mevcut dosyanın üzerine yazmaz; yeni ad seçin.')
    created = False
    try:
        with destination.open('x', encoding='utf-8-sig', newline='') as handle:
            created = True
            writer = csv.writer(handle)
            writer.writerow(CSV_COLUMNS)
            for (uid, index), trace in requested.items():
                writer.writerow((uid, index, trace.number, trace.channel_set, '', '', '', '', '', ''))
                if handle.tell() > MAX_FILE_BYTES:
                    raise GeometryError('FileBudget', 'Şablon 64 MiB geometri dosyası bütçesini aşıyor.')
    except (OSError, GeometryError) as exc:
        if created:
            destination.unlink(missing_ok=True)
        if isinstance(exc, GeometryError):
            raise
        raise GeometryError('GeometryIO', f'Şablon yazılamadı: {exc}') from exc


def join_geometry(records: Iterable[Record], table: GeometryTable) -> dict:
    """Join explicit geometry to all requested full traces and report safe diagnostics.

    Missing/conflicting rows prevent completeness. Extra rows support selecting a
    subset from a survey table and do not alone invalidate the requested subset.
    Geometry is user-declared; no CRS transform, elevation, bin or stack is applied.
    """
    if not isinstance(table, GeometryTable):
        raise GeometryError('InvalidTable', 'GeometryTable gerekli.')
    requested = _record_index(records)
    rows = {(row.record_uid, row.trace_index): row for row in table.rows}
    source_events = {}
    source_positions = {}
    receiver_positions = {}
    bad_events, bad_sources, bad_receivers = set(), set(), set()
    for row in table.rows:
        source = (row.sx_m, row.sy_m)
        receiver = (row.rx_m, row.ry_m)
        event_value = (row.source_id, *source)
        if source_events.setdefault(row.record_uid, event_value) != event_value:
            bad_events.add(row.record_uid)
        if source_positions.setdefault(row.source_id, source) != source:
            bad_sources.add(row.source_id)
        if receiver_positions.setdefault(row.receiver_id, receiver) != receiver:
            bad_receivers.add(row.receiver_id)
    matched, missing, conflicts = [], [], []
    missing_count = conflict_count = 0
    for key, trace in requested.items():
        row = rows.get(key)
        if row is None:
            missing_count += 1
            if len(missing) < MAX_DIAGNOSTICS:
                missing.append({'record_uid': key[0], 'trace_index': key[1]})
            continue
        reasons = []
        if (trace.number, trace.channel_set) != (row.trace_number, row.channel_set):
            reasons.append('trace_metadata_mismatch')
        if row.record_uid in bad_events:
            reasons.append('source_event_conflict')
        if row.source_id in bad_sources:
            reasons.append('source_position_conflict')
        if row.receiver_id in bad_receivers:
            reasons.append('receiver_occupation_conflict')
        # Dividing before summing avoids spurious midpoint overflow. An offset
        # whose true value is not finite remains a controlled conflict.
        midpoint_x = row.sx_m / 2 + row.rx_m / 2
        midpoint_y = row.sy_m / 2 + row.ry_m / 2
        offset = math.hypot(row.rx_m - row.sx_m, row.ry_m - row.sy_m)
        if not all(map(math.isfinite, (midpoint_x, midpoint_y, offset))):
            reasons.append('derived_geometry_overflow')
        if reasons:
            conflict_count += 1
            if len(conflicts) < MAX_DIAGNOSTICS:
                conflicts.append({'record_uid': key[0], 'trace_index': key[1], 'reasons': reasons,
                                  'expected_trace_number': trace.number,
                                  'expected_channel_set': trace.channel_set,
                                  'csv_trace_number': row.trace_number, 'csv_channel_set': row.channel_set})
            continue
        matched.append({'record_uid': row.record_uid, 'trace_index': row.trace_index,
                        'trace_number': row.trace_number, 'channel_set': row.channel_set,
                        'source_id': row.source_id, 'receiver_id': row.receiver_id,
                        'sx_m': row.sx_m, 'sy_m': row.sy_m, 'rx_m': row.rx_m, 'ry_m': row.ry_m,
                        'midpoint_x_m': midpoint_x, 'midpoint_y_m': midpoint_y, 'offset_m': offset})
    return {'algorithm_version': ALGORITHM_VERSION,
            'geometry_version': table.geometry_version, 'frame': table.frame.report(),
            'source_path': table.source_path, 'source_sha256': table.source_sha256,
            'source_snapshot': 'immutable loaded CSV bytes; current disk file is not re-read',
            'matched_trace_count': len(matched), 'missing_trace_count': missing_count,
            'extra_row_count': sum(key not in requested for key in rows),
            'conflict_count': conflict_count, 'complete': bool(requested) and not missing_count and not conflict_count,
            'traces': matched, 'missing': missing, 'conflicts': conflicts}
