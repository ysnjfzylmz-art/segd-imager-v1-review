"""Record-bound sensor test metadata and inclusive, display-only limits."""
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import csv
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np

from segd_imager.io.segd.reader import Limits, SegdError, fingerprint, read_preview
from segd_imager.io.segd.registry import SCHEMA as READER_SCHEMA

SCHEMA = json.loads(Path(__file__).with_name('sensor_qc_schema.json').read_text(encoding='utf-8'))
METRICS = SCHEMA['metrics']
WIRED_METRICS = tuple(SCHEMA['wired_metrics'])
WIRED_DEFAULT_LIMIT_TEXT = {
    'leakage_mohm': ('1', '5'),
    'resistance_ohm': ('900', '1250'),
    'tilt_pct': ('-10', '10'),
}
IDENTIFIERS = ('scan_type', 'channel_set', 'trace_number', 'receiver_line', 'receiver_station')
BASE_FIELDS = ('record_uid', 'trace_index', *IDENTIFIERS, *METRICS, 'noise_unit', 'test_reference', 'test_time_utc')
FIELDS = (*BASE_FIELDS, *SCHEMA['optional_hover_fields'])


@dataclass(frozen=True)
class TestMeasurements:
    rows: dict[int, dict[str, float]]
    noise_unit: str
    reference: str
    test_times_utc: dict[int, str]
    sha256: str
    filename: str
    noise_db_reference: str = ''
    source_path: Path | None = field(default=None, compare=False, repr=False)


def recorder_status(trace):
    if trace.sensor_test is None:
        return 'ambiguous' if trace.sensor_test_blocks > 1 else 'unknown'
    codes = READER_SCHEMA['trace_inspection']['sensor_info']['result_codes']
    return codes.get(str(trace.sensor_test.result_code), 'unknown')


def number(text, key):
    value = float(text)
    spec = METRICS[key]
    if not math.isfinite(value) or value < spec.get('min_value', 0) or value > spec.get('max_value', math.inf):
        raise ValueError(f'{METRICS[key]["label"]} için sonlu ve geçerli bir büyüklük gerekli.')
    return value


def trace_identifiers(trace):
    return trace.scan_type, trace.channel_set, trace.number, trace.receiver_line, trace.receiver_station


def seismic_channel_type(record):
    return 0x10 if record.revision.startswith('3.') else 1


def wired_header_metrics(record):
    if record is None or not record.revision.startswith('3.'):
        return False
    seismic = seismic_channel_type(record)
    keys = {m.key for trace in record.traces if trace.channel_type == seismic
            for m in trace.sensor_measurements}
    return {'leakage_mohm', 'tilt_pct', 'resistance_ohm'} <= keys and 'tilt_deg' not in keys


def measurement_values(trace, csv_source, ordinal, *, wired=False):
    if csv_source is not None and not wired:
        return csv_source.rows.get(ordinal, {})
    values = {measurement.key: measurement.value for measurement in trace.sensor_measurements
              if measurement.value is not None}
    if csv_source is not None:
        external = csv_source.rows.get(ordinal, {})
        values.update({key: external[key] for key in ('noise_rms', 'noise_db') if key in external})
    return values


def dead_channel_reason(trace, values, rules, zero_offsets):
    if trace.nsamples == 0:
        return 'no_samples'
    if trace.header_offset in zero_offsets:
        return 'zero_filled'
    for key in WIRED_METRICS:
        value = values.get(key)
        if value is None or not math.isfinite(value):
            return None
        if value != 0 and (key not in rules or classify(values, {key: rules[key]}) != 'fail'):
            return None
    return 'four_metrics'


def zero_filled_seismic_traces(record, cancel, current_preview=None):
    """Use full raw traces only, including every page when the viewer is zoomed or paged."""
    seismic = seismic_channel_type(record)
    expected = sum(t.nsamples > 0 and t.channel_type == seismic for t in record.traces)
    if not expected:
        return frozenset(), 0, 0
    limits = Limits(preview_traces=256, preview_samples=65_536)
    offsets = set()
    checked = 0
    preview = current_preview
    if (preview is None or preview.record_uid != record.uid or preview.trace_start != 0
            or len(preview.traces) != expected or preview.truncated_samples
            or preview.receiver_lines is not None):
        preview = read_preview(record, limits, cancel)
    while preview.traces:
        for trace, samples in zip(preview.traces, preview.samples, strict=True):
            if cancel.is_set():
                return frozenset(), 0, expected
            if trace.channel_type == seismic and samples.size == trace.nsamples:
                checked += 1
                if not np.any(samples):
                    offsets.add(trace.header_offset)
        next_start = preview.trace_start + len(preview.traces)
        if next_start >= expected:
            break
        preview = read_preview(record, limits, cancel, trace_start=next_start)
    if fingerprint(Path(record.path)) != record.fingerprint:
        raise SegdError('SourceChanged', 'Kaynak değişti. Dosyayı yeniden tarayın.')
    return frozenset(offsets), checked, expected


def load_test_csv(path, record_uid, trace_count, cancel=None, *, traces=None):
    path = Path(path)
    with path.open('rb') as stream:
        raw = stream.read(SCHEMA['max_csv_bytes'] + 1)
    if len(raw) > SCHEMA['max_csv_bytes']:
        raise ValueError('Test CSV dosyası 32 MiB sınırını aşıyor.')
    reader = csv.DictReader(io.StringIO(raw.decode('utf-8-sig'), newline=''), strict=True)
    fields = set(reader.fieldnames or ())
    if len(fields) != len(reader.fieldnames or ()) or not set(BASE_FIELDS) <= fields <= set(FIELDS):
        raise ValueError('CSV sütunları uyuşmuyor. Bu kayıt için CSV şablonunu kullanın.')
    rows, seen = {}, set()
    references, noise_units = set(), set()
    noise_db_references = set()
    times = {}
    for row in reader:
        if cancel is not None and cancel.is_set():
            raise ValueError('CSV okuma iptal edildi.')
        try:
            if None in row or any(value is None for value in row.values()):
                raise ValueError('Sütun sayısı uyuşmuyor.')
            if row['record_uid'] != record_uid:
                raise ValueError('Kayıt UID eşleşmiyor. Seçili kaydın şablonunu kullanın.')
            index = int(row['trace_index'])
            if not 1 <= index <= trace_count or index in seen:
                raise ValueError('İz sırası yinelenmiş veya kayıt sınırları dışında.')
            seen.add(index)
            if traces is not None:
                for key, expected in zip(IDENTIFIERS, trace_identifiers(traces[index - 1]), strict=True):
                    declared = row[key].strip()
                    if declared and (expected is None or float(declared) != expected):
                        raise ValueError(f'{key} seçili izin başlığıyla uyuşmuyor.')
            values = {key: number(row[key].strip(), key) for key in METRICS if row[key].strip()}
            for key in SCHEMA['hover_units']:
                text = row.get(key, '').strip()
                if text:
                    value = float(text)
                    if not math.isfinite(value):
                        raise ValueError(f'{key} sonlu bir sayı olmalı.')
                    values[key] = value
            if 'noise_db' in values:
                level_reference = row.get('noise_db_reference', '').strip()
                if not level_reference or len(level_reference) > 48 or not level_reference.isprintable():
                    raise ValueError('Noise dB için açık bir noise_db_reference gerekli (en çok 48 karakter).')
                noise_db_references.add(level_reference)
            if not values:
                continue
            reference = row['test_reference'].strip()
            if not reference or len(reference) > 200:
                raise ValueError('Her ölçüm için test raporu/protokol referansı gerekli (en çok 200 karakter).')
            references.add(reference)
            stamp = row['test_time_utc'].strip()
            if stamp:
                when = datetime.fromisoformat(stamp)
                if when.utcoffset() != timedelta(0):
                    raise ValueError('Test zamanı ISO 8601 UTC olmalı. Örnek 2026-11-10T12:00:00Z.')
                times[index] = when.isoformat()
            if 'noise_rms' in values:
                unit = row['noise_unit'].strip()
                if unit not in SCHEMA['noise_units']:
                    raise ValueError('Noise RMS için desteklenen açık bir RMS birimi gerekli.')
                noise_units.add(unit)
            rows[index] = values
        except ValueError as error:
            raise ValueError(f'CSV satır {reader.line_num} · {error}') from error
    if not rows:
        raise ValueError('CSV içinde ölçüm bulunamadı.')
    if len(references) > 1 or len(noise_units) > 1:
        raise ValueError('Bir CSV tek test referansı ve Noise RMS birimi içermeli.')
    if len(noise_db_references) > 1:
        raise ValueError('Bir CSV tek Noise dB referansı içermeli.')
    return TestMeasurements(rows, next(iter(noise_units), ''), next(iter(references)), times,
                            hashlib.sha256(raw).hexdigest(), path.name, next(iter(noise_db_references), ''),
                            source_path=path.resolve())


def limits_from_text(fields):
    rules = {}
    for key, (low, high) in fields.items():
        minimum = number(low, key) if low else None
        maximum = number(high, key) if high else None
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(f'{METRICS[key]["label"]} · alt sınır üst sınırı aşıyor.')
        if minimum is not None or maximum is not None:
            rules[key] = minimum, maximum
    return rules


def classify(values, rules):
    """Inclusive limits. A missing or nonfinite value cannot prove a pass."""
    if not rules:
        return 'unconfigured'
    missing = False
    for key, (minimum, maximum) in rules.items():
        value = values.get(key)
        if value is None or not math.isfinite(value):
            missing = True
        elif (minimum is not None and value < minimum) or (maximum is not None and value > maximum):
            return 'fail'
    return 'unknown' if missing else 'pass'
