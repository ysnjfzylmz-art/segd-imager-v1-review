"""Bounded, experimental raw-demultiplexed SEG-D inspection.

Offsets/encodings are declared in profiles.json, with standard section references.
Samples are decoded only: recorder scaling and physical calibration are NOT applied.
No production/vendor support is implied by synthetic fixtures.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
import hashlib
import math
from pathlib import Path
import re
import struct
from threading import Event
from typing import BinaryIO

import numpy as np

from segd_imager.io.segd.registry import SCHEMA, READER_ALGORITHM_VERSION, profile_selections
from segd_imager.io.segd.sample_codec import decode_samples, payload_bytes
from segd_imager.io.segd.position import ReceiverPosition, projected_crs_blocks, receiver_position


class SegdError(Exception):
    def __init__(self, code: str, message: str, offset: int = 0):
        super().__init__(message)
        self.code, self.offset = code, offset


@dataclass(frozen=True)
class Limits:
    header_bytes: int = 32 * 1024 * 1024
    traces: int = 400_000
    descriptors: int = 4096
    records: int = 10_000
    indexed_traces: int = 600_000
    preview_traces: int = 96
    preview_samples: int = 20_000
    preview_bytes: int = 32 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class SensorTestHeader:
    offset: int
    result_code: int
    timestamp_us: int | None
    serial: str


@dataclass(frozen=True, slots=True)
class SensorMeasurement:
    key: str
    value: float | None
    minimum: float | None
    maximum: float | None
    offset: int
    timestamp_us: int | None


@dataclass(frozen=True, slots=True)
class Trace:
    number: int
    channel_set: int
    channel_type: int
    data_offset: int
    nsamples: int
    dt: float
    t0: float
    edit_code: int
    timing_known: bool = True
    receiver_station: float | None = None
    receiver_line: float | None = None
    header_offset: int | None = None
    scan_type: int | None = None
    sensor_test: SensorTestHeader | None = None
    sensor_test_blocks: int = 0
    sensor_measurements: tuple[SensorMeasurement, ...] = ()
    record_trace_index: int | None = None
    receiver_position: ReceiverPosition | None = None
    source_sample_start: int = 0


@dataclass
class Record:
    path: str
    offset: int
    end: int
    ordinal: int
    ffid: int
    revision: str
    format_code: str
    sequence: int | None
    uid: str
    fingerprint: tuple[int, int]
    traces: list[Trace] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


@dataclass
class Inspection:
    path: str
    records: list[Record] = field(default_factory=list)
    errors: list[dict] = field(default_factory=list)
    cancelled: bool = False
    quarantine: list[dict] = field(default_factory=list)

    def report(self) -> dict:
        return {'path': self.path, 'cancelled': self.cancelled,
                'records': [asdict(r) for r in self.records], 'errors': self.errors,
                'quarantine': self.quarantine,
                'summary': {'safe_records':len(self.records),'quarantined_regions':len(self.quarantine)},
                'algorithm_version': READER_ALGORITHM_VERSION,
                'support': 'experimental preview; profile-specific evidence; vendor unverified'}


@dataclass
class Preview:
    record_uid: str
    traces: list[Trace]
    samples: list[np.ndarray]
    total_traces: int
    truncated_samples: bool
    trace_start: int = 0
    receiver_lines: tuple[float, ...] | None = None


def natural_key(value: str):
    return tuple((1, int(p)) if p.isdigit() else (0, p.casefold())
                 for p in re.split(r'(\d+)', value))


def fingerprint(path: Path) -> tuple[int, int]:
    s = path.stat()
    return s.st_size, s.st_mtime_ns


def _read(f: BinaryIO, offset: int, length: int, size: int) -> bytes:
    if offset < 0 or length < 0 or offset + length > size:
        raise SegdError('TruncatedRecord', 'İstenen byte aralığı dosya sınırını aşıyor.', offset)
    f.seek(offset)
    result = f.read(length)
    if len(result) != length:
        raise SegdError('TruncatedRecord', 'Dosya okunurken beklenmeyen son.', offset)
    return result


def bcd(data: bytes) -> int:
    value = 0
    for byte in data:
        for nibble in (byte >> 4, byte & 15):
            if nibble > 9:
                raise SegdError('InvalidBCD', 'Ondalık BCD alanında geçersiz nibble.')
            value = value * 10 + nibble
    return value


def _value(block: bytes, name: str, revision: str) -> int:
    spec = SCHEMA['profiles'][revision]['decoded_fields'][name]
    start,length,encoding=spec['byte_start'],spec['byte_length'],spec['encoding']
    data = block[start - 1:start - 1 + length]
    if len(data) != length:
        raise SegdError('TruncatedHeader', f'Eksik alan: {name}')
    if encoding == 'bcd':
        return bcd(data)
    return int.from_bytes(data, 'big', signed=encoding == 'signed')


def _expanded(raw: int, sentinel: int, block: bytes, start: int, length: int) -> int:
    return int.from_bytes(block[start - 1:start - 1 + length], 'big') if raw == sentinel else bcd(bytes([raw]))


def _receiver_identifier(block: bytes, name: str, revision: str) -> float | None:
    fields = SCHEMA['profiles'][revision]['decoded_fields']
    value = _value(block, name, revision)
    if value == fields[name]['extended_sentinel']:
        extended = 'extended_' + name
        value = _value(block, extended, revision) / (1 << fields[extended]['fraction_bits'])
    return float(value) if value else None


def _sensor_test_header(extensions: bytes, offset: int) -> tuple[SensorTestHeader | None, int]:
    schema = SCHEMA['trace_inspection']['sensor_info']
    width = SCHEMA['trace_inspection']['extension_bytes']
    starts = [i for i in range(width, len(extensions), width)
              if extensions[i + width - 1] == schema['block_type']]
    if len(starts) != 1:
        return None, len(starts)
    start = starts[0]
    block = extensions[start:start + width]
    first, length = schema['timestamp_bytes']
    stamp = int.from_bytes(block[first - 1:first - 1 + length], 'big', signed=True)
    first, length = schema['serial_bytes']
    serial = block[first - 1:first - 1 + length].rstrip(b' \x00').decode('ascii', errors='replace')
    return SensorTestHeader(offset + start, block[schema['result_byte'] - 1], stamp or None, serial), 1


def _sercel_sensor_measurements(extensions: bytes, offset: int) -> tuple[SensorMeasurement, ...]:
    """Resolve only the documented Sercel measurement-description and unit tuples."""
    layout = SCHEMA['trace_inspection']['sercel_measurement']
    results = {}
    for start in range(32, len(extensions), 32):
        block = extensions[start:start + 32]
        if block[-1] != layout['block_type']:
            continue
        codes = struct.unpack_from('>HHH', block, layout['codes_byte'] - 1)
        mapping = layout['mappings'].get('/'.join(map(str, codes)))
        if mapping is None:
            continue
        key, factor = mapping['key'], mapping['factor']
        if key in results:
            results[key] = None  # Ambiguous repeated measurements. Raw blocks stay inspectable.
            continue
        values = [value * factor if math.isfinite(value) else None for value in
                  struct.unpack_from('>fff', block, layout['value_byte'] - 1)]
        if values[0] is not None and (values[0] < mapping['valid_min'] or
                                      values[0] > mapping.get('valid_max', math.inf)):
            values[0] = None
        start_stamp = layout['timestamp_byte'] - 1
        timestamp = int.from_bytes(block[start_stamp:start_stamp + 8], 'big', signed=True)
        results[key] = SensorMeasurement(key, values[0], values[2], values[1], offset + start, timestamp or None)
    return tuple(result for result in results.values() if result is not None)


def _optional_rev3_blocks(data: bytes, offset: int, layout: dict, revision: str, *, trace: bool = False) -> int | None:
    """Validate fixed-width block IDs, decoding only the optional trace timestamp."""
    timestamp = None
    for start in range(0, len(data), 32):
        block = data[start:start + 32]
        kind = block[layout['block_type_byte'] - 1]
        if trace and kind == layout['timestamp_block_type']:
            if timestamp is not None:
                raise SegdError('InvalidHeader', 'İzde birden fazla Timestamp Header var.', offset + start)
            timestamp = _value(block, 'trace_time_zero_us', revision)
        elif kind not in layout['opaque_block_types'] and kind < layout['user_defined_block_type_min']:
            code = 'UnsupportedExtension' if trace else 'UnsupportedHeaderExtension'
            raise SegdError(code, f'Desteklenmeyen Rev {revision} blok tipi 0x{kind:02X}.',
                            offset + start + layout['block_type_byte'] - 1)
    return timestamp


def _field_bytes(block: bytes, field: list[int] | tuple[int, int]) -> bytes:
    start, length = field
    return block[start - 1:start - 1 + length]


def _legacy_receiver(extension: bytes, field: list[int], extended: list[int] | None = None,
                     fraction_bits: int = 0) -> float | None:
    number = int.from_bytes(_field_bytes(extension, field), 'big', signed=True)
    if number == -1:
        if extended is None:
            return None
        number = int.from_bytes(_field_bytes(extension, extended), 'big', signed=True) / 2 ** fraction_bits
    return float(number) if number else None


def _sercel_modern_metadata(data: bytes) -> dict:
    layout = SCHEMA['sercel_modern']
    versions = set()
    systems = set()
    for start in range(0, len(data), 32):
        block = data[start:start + 32]
        if block[31] == layout['profile_block_type']:
            name = block[:20].decode('ascii', errors='replace').strip()
            if name.isascii() and name.isprintable():
                versions.add(f"{name.title()} {'.'.join(map(str, block[20:23]))}")
        elif (block[31] == layout['system_block_type'] and
              int.from_bytes(block[:2], 'big') == layout['writer_system_id']):
            systems.add(int.from_bytes(block[2:4], 'big'))
    result = {}
    if len(versions) == 1:
        result['sercel_profile'] = next(iter(versions))
    if len(systems) == 1:
        system = next(iter(systems))
        result['sercel_writer_system_type'] = system
        if str(system) in layout['system_names']:
            result['sercel_writer_model'] = layout['system_names'][str(system)]
    return result


def _storage_unit_label(f: BinaryIO, size: int) -> dict | None:
    layout = SCHEMA['storage_unit_label']
    probe = f.read(sum(layout['revision_bytes']) - 1)
    marker = _field_bytes(probe, layout['revision_bytes']).decode('ascii', errors='replace')
    if marker not in layout['supported_revisions']:
        return None
    label = _read(f, 0, layout['bytes'], size)
    mode = _field_bytes(label, layout['structure_bytes'])
    binding = _field_bytes(label, layout['binding_bytes']).rstrip()
    max_size = _field_bytes(label, layout['maximum_block_bytes']).strip()
    if (any(not 32 <= byte <= 126 for byte in label) or mode not in (b'RECORD', b'FIXREC')
            or re.fullmatch(rb'B[1-9][0-9]{0,2}', binding) is None or not max_size.isdigit()
            or int(max_size) > 0xFFFFFFFF or (mode == b'FIXREC' and not int(max_size))):
        raise SegdError('InvalidStorageLabel', 'SEG-D depolama birimi etiketi standarda uymuyor.')
    revision = layout['supported_revisions'][marker]
    maximum = int(max_size)
    return dict(revision=revision, structure=mode.decode('ascii'), maximum_block_bytes=maximum,
                byte_stream=mode == b'RECORD' and maximum == 1 and revision in layout['byte_stream_marker_revisions'],
                bytes=layout['bytes'])


def _record(f, path: Path, at: int, size: int, ordinal: int,
            stamp: tuple[int, int], limits: Limits, cancel: Event, reader_profile: str,
            allow_rev1_duration: bool, storage_label: dict | None = None) -> Record:
    g1 = _read(f, at, 32, size)
    codec = f'{bcd(g1[2:4]):04d}'
    g2 = _read(f, at + 32, 32, size)
    revision = f'{g2[10]}.{g2[11]}'
    if storage_label and revision != storage_label['revision']:
        raise SegdError('StorageRevisionConflict', 'Depolama etiketi ve kayıt revizyonu uyuşmuyor.', at + 42)
    if revision not in SCHEMA['profiles']:
        raise SegdError('UnsupportedRevision', f'SEG-D {revision} bu deneysel okuyucuda desteklenmiyor.', at + 42)
    profile = SCHEMA['profiles'][revision]
    if reader_profile!='auto' and reader_profile!=profile['profile_id']:
        raise SegdError('ProfileMismatch', f'Seçilen profil {reader_profile}, başlıktaki SEG-D {revision} ile uyuşmuyor.', at + 42)
    legacy = SCHEMA['sercel_legacy']
    legacy428 = (revision == '1.0' and reader_profile == 'auto' and codec == '8058'
                 and g1[16] == legacy['manufacturer_bcd'] and
                 g1[11] >> 4 == legacy['additional_general_headers'] and
                 g2[legacy['general_block_number_byte'] - 1] == 2)
    duration_profile = revision == '1.0' and not legacy428
    if duration_profile and reader_profile != 'rev1-duration-8058' and not allow_rev1_duration:
        raise SegdError('ProfileRequired', 'Rev 1.0 kayıt yapısı otomatik Sercel profiliyle eşleşmedi. Uzantısız tek kanal seti için Rev 1.0 süre profilini seçin.', at + 42)
    if codec not in profile['sample_codes']:
        raise SegdError('UnsupportedCodec', f'Rev {revision}, format {codec}: önizleme codec desteği yok.', at + 2)
    sample_format = SCHEMA['sample_formats'][codec]
    modern = profile['layout_family']=='modern96'
    sercel = modern and g1[16] == SCHEMA['trace_inspection']['sercel_measurement']['manufacturer_bcd']
    optional_layout = profile.get('optional_header_layout')
    extra = g1[11] >> 4
    if modern and extra == 15:
        extra = int.from_bytes(g2[22:24], 'big')
    minimum_general, maximum_general = (optional_layout or profile).get(
        'additional_general_headers_range', (1, 15))
    if not minimum_general <= extra <= maximum_general:
        raise SegdError('InvalidHeader', 'Gerekli general header blokları eksik.', at + 11)
    if (extra + 1) * 32 > limits.header_bytes:
        raise SegdError('ResourceLimit', 'General header bütçesi aşıldı.', at)
    if (not optional_layout and not legacy428 and 'additional_general_headers_range' not in profile
            and extra != profile['supported_additional_general_headers']):
        raise SegdError('UnsupportedHeaderExtension', 'Bu profil için fixture ile sınanmamış ek general header blokları var.', at+11)
    g3 = _read(f, at + 64, 32, size) if modern else b''
    if modern and (g2[31] != 2 or g3[31] != 3):
        raise SegdError('InvalidHeader', 'GH2/GH3 blok tipleri uyuşmuyor.', at + 63)
    if revision in ('2.0','2.1') and g2[18]!=2:
        raise SegdError('InvalidHeader', 'Rev 2.x GH2 blok numarası 02 olmalı.', at+50)
    legacy_number_byte = (legacy if legacy428 else profile).get('general_block_number_byte')
    if legacy_number_byte:
        for block_number in range(3, extra + 2):
            block_at = at + (block_number - 1) * 32
            block = _read(f, block_at, 32, size)
            if block[legacy_number_byte - 1] != block_number:
                raise SegdError('UnsupportedHeaderExtension', 'Legacy genel başlık blok numarası uyuşmuyor.',
                                block_at + legacy_number_byte - 1)
    if modern and g3[28] != 0:
        raise SegdError('UnsupportedMode', 'Extended Recording Mode henüz önizlenmiyor.', at + 92)
    if optional_layout:
        record_time_us = _value(g3, 'record_time_zero_us', revision)
        relative_time = _value(g3, 'relative_time_mode', revision)
        if relative_time not in (0, 1) or (relative_time and record_time_us):
            raise SegdError('InvalidHeader', 'GH3 Relative Time Mode ve Time Zero uyuşmuyor.', at + 93)
    rawffid = g1[:2]
    ffid = int.from_bytes(g2[:3], 'big') if rawffid == b'\xff\xff' else bcd(rawffid)
    scans = bcd(g1[27:28])
    sets = _expanded(g1[28], 255, g2, 4, 2)
    skew = _expanded(g1[29], 255, g2, 9, 2) if modern else bcd(g1[29:30])
    extended = _expanded(g1[30], 255, g2, 6, 3 if modern else 2)
    external = _expanded(g1[31], 255, g2, 28 if modern else 8, 3 if modern else 2)
    if duration_profile and (extra != 1 or scans != 1 or skew != 0 or g1[19:22] != b'\0\0\0' or g1[23] & 15 or g1[24]):
        raise SegdError('UnsupportedProfile', 'Rev 1.0 süre profili: GH1–2, tek scan, sürekli demux ve skew-block olmaması gerekli.', at)
    if legacy428 and (scans != 1 or skew or g1[19:22] != bytes(3)):
        raise SegdError('UnsupportedProfile', 'Sercel Rev 1 profili tek scan ve bloklanmamış demux gerektirir.', at + 19)
    if not (0 < scans <= 99 and 0 <= sets <= limits.traces):
        raise SegdError('InvalidCount', 'Scan/channel-set sayısı destek aralığı dışında.', at + 27)
    if revision in ('2.0','2.1') and sets==0:
        raise SegdError('InvalidCount', 'Rev 2.x en az bir channel set gerektirir.', at+28)
    if scans * sets > limits.descriptors:
        raise SegdError('ResourceLimit', 'Channel-set descriptor bütçesi aşıldı.', at + 28)
    descriptor_size = profile['descriptor_bytes']
    minimum_ext, maximum_ext = (optional_layout['trace_extensions_range'] if optional_layout else
                                profile.get('opaque_trace_extensions_range', (0 if duration_profile else 1, 15)))
    header_size = (1 + extra) * 32 + scans * (sets * descriptor_size + skew * 32) + (extended + external) * 32
    if header_size > limits.header_bytes:
        raise SegdError('ResourceLimit', 'Record header bütçesi aşıldı.', at)
    _read(f, at, min(header_size, 96), size)
    if at + header_size > size:
        raise SegdError('TruncatedHeader', 'Record header kesilmiş.', at)
    vendor_metadata = {}
    projected_crs = {}
    if optional_layout and extra > 2:
        optional_at = at + 96
        blocks = _read(f, optional_at, (extra - 2) * 32, size)
        _optional_rev3_blocks(blocks, optional_at, optional_layout, revision)
        projected_crs = projected_crs_blocks(blocks)
        if sercel:
            vendor_metadata = _sercel_modern_metadata(blocks)
    position = at + (1 + extra) * 32
    descriptors = []
    total = 0
    padding_descriptor = bytes(descriptor_size) if legacy428 and legacy['zero_filled_descriptor_tail'] else None
    unused_slots = 0
    base_dt = g1[22] / 16_000.0
    intervals = (legacy if legacy428 else profile).get('base_interval_raw_values')
    if intervals and g1[22] not in intervals:
        raise SegdError('InvalidSampleInterval', 'Base scan interval profilin izin verdiği değerlerden biri değil.', at+22)
    for scan_index in range(scans):
        for set_index in range(sets):
            if cancel.is_set():
                raise SegdError('Cancelled', 'Tarama iptal edildi.', position)
            cs = _read(f, position, descriptor_size, size)
            if total > 0 and cs == padding_descriptor:
                # Unused Sercel slots still occupy their declared space in the record header.
                unused_slots += 1
                position += descriptor_size
                continue
            if unused_slots:
                raise SegdError('InvalidHeader', 'Sercel sıfır dolgu yuvalarından sonra kanal seti bulundu.', position)
            count = _value(cs, 'channels', revision)
            total += count
            if total > limits.traces:
                raise SegdError('ResourceLimit', 'Record iz sayısı bütçeyi aşıyor.', position)
            cs_scan = bcd(cs[:1])
            if cs_scan != scan_index + 1:
                raise SegdError('InvalidHeader', 'Scan descriptor sırası uyuşmuyor.', position)
            cs_id = _value(cs, 'channel_set', revision) if modern else (int.from_bytes(cs[26:28], 'big') if cs[1] == 255 else bcd(cs[1:2]))
            if cs_id < 1 or cs_id != set_index + 1:
                raise SegdError('InvalidHeader', 'Channel-set descriptor sırası uyuşmuyor.', position + 1)
            if modern and (cs[31], cs[63], cs[95]) != (0x30, 0x31, 0x32):
                raise SegdError('InvalidHeader', 'Channel-set blok tipleri uyuşmuyor.', position)
            exponent = cs[11] >> 4
            if not modern and exponent > 9:
                raise SegdError('InvalidBCD', 'Subscan üssünde geçersiz BCD.', position + 11)
            dt_us = _value(cs, 'dt_us', revision) if modern else None
            dt = dt_us / 1e6 if modern else base_dt / 2 ** exponent
            n = _value(cs, 'samples', revision) if modern else None
            if modern and count and n % sample_format.get('samples_per_group', 1):
                raise SegdError('InvalidSampleCount', 'Bu codec tam örnek grupları gerektirir.', position + 12)
            # Rev1 CSD byte29 LOW nibble is undefined, NOT the Rev2.1 extension count.
            extensions = 0 if duration_profile else (cs[27] if modern else cs[28] & 15)
            if legacy428:
                extensions = legacy['trace_extensions']
            start_us = _value(cs, 'start_us', revision) if modern else None
            t0 = start_us / 1e6 if modern else None
            if duration_profile and count:
                start = _value(cs, 'duration_start_2ms', revision)
                stop = _value(cs, 'duration_end_2ms', revision)
                if exponent != 0 or count > 9999 or stop <= start:
                    raise SegdError('UnsupportedProfile', 'Rev 1.0 süre profili pozitif süre ve subscan=0 gerektirir.', position)
                # Explicit duration-based convention, NOT a universal legacy endpoint rule.
                numerator = (stop-start)*32
                n, remainder = divmod(numerator, g1[22] or 1)
                if remainder or not g1[22] or n <= 0:
                    raise SegdError('InvalidSampleCount', 'Kayıt süresi örnek aralığının tam katı değil.', position + 4)
                declared_ms = _value(g2, 'duration_extended_length_ms', revision)
                if g1[25] & 15 != 15 or g1[26] != 255 or declared_ms != stop*2:
                    raise SegdError('TimingConflict', 'Rev 1.0 channel-set end ve GH2 extended record length uyuşmuyor.', position + 4)
                t0 = start * .002
            timestamp_window = False
            if modern and count:
                end_us = _value(cs, 'end_us', revision)
                timestamp_window = bool(optional_layout and n and start_us == end_us == 0)
                if not timestamp_window and end_us != start_us + n * dt_us:
                    raise SegdError('TimingConflict', 'Channel-set TE=TF+NS×SR ilişkisi sağlanmıyor.', position + 8)
            if count and (not minimum_ext <= extensions <= maximum_ext or dt <= 0):
                raise SegdError('InvalidHeader', 'Pozitif örnek aralığı/trace extension gerekli.', position)
            if (count and not optional_layout and not legacy428 and 'opaque_trace_extensions_range' not in profile
                    and extensions not in profile['supported_trace_extensions']):
                raise SegdError('UnsupportedExtension', 'Bu profil için tanımlanmamış trace extension düzeni; örnekler okunmadı.', position)
            descriptors.append((cs_scan, cs_id, count, dt, n, extensions, t0,
                                cs[3] if modern else cs[10] >> 4, timestamp_window))
            position += descriptor_size
        position += skew * 32
    position = at + header_size
    if duration_profile and (sum(d[2] > 0 for d in descriptors) != 1 or any(d[2] and d[7] != 1 for d in descriptors)):
        raise SegdError('UnsupportedProfile', 'Rev 1.0 süre profili tek etkin seismic channel set gerektirir.', at)
    if optional_layout:
        # Cross-check the declared payload boundary before reading trace headers.
        data_size = header_size + sum(
            count * (20 + extensions * 32 + payload_bytes(samples, sample_format))
            for _, _, count, _, samples, extensions, _, _, _ in descriptors
        )
        if (int.from_bytes(g3[24:28], 'big') != header_size or
                int.from_bytes(g3[16:24], 'big') != data_size):
            raise SegdError('LengthConflict', 'GH3 başlık/veri boyutları channel-set sınırlarıyla uyuşmuyor.', at + 64)
        if at + data_size > size:
            raise SegdError('TruncatedSamples', 'Bildirilen iz verisi dosya sonunu aşıyor.', position)
    traces = []
    for scan, cs_id, count, dt, ns, ext_count, cs_t0, kind, timestamp_window in descriptors:
        legacy_samples=None
        for trace_index in range(count):
            if cancel.is_set():
                raise SegdError('Cancelled', 'Tarama iptal edildi.', position)
            if modern:
                # The declared block and record sizes have already been checked.
                header = _read(f, position, 20 + ext_count * 32, size)
                th, ext = header[:20], header[20:]
            else:
                th = _read(f, position, 20, size)
            actual_ext = th[9]
            if actual_ext != ext_count:
                raise SegdError('InvalidHeader', 'Trace/channel-set extension sayısı uyuşmuyor.', position + 9)
            if not modern:
                ext = _read(f, position + 20, actual_ext * 32, size)
            th_scan = bcd(th[2:3])
            th_cs = int.from_bytes(th[15:17], 'big') if th[3] == 255 else bcd(th[3:4])
            if (th_scan, th_cs) != (scan, cs_id):
                raise SegdError('InvalidHeader', 'Trace, beklenen scan/channel-set ile eşleşmedi.', position)
            th_ffid = int.from_bytes(th[17:20], 'big') if th[:2] == b'\xff\xff' else bcd(th[:2])
            if th_ffid != ffid:
                raise SegdError('InvalidHeader', 'Trace ve record FFID değerleri uyuşmuyor.', position)
            if legacy428:
                n = int.from_bytes(_field_bytes(ext, legacy['trace_samples_bytes']), 'big')
            else:
                n = ns if duration_profile else _value(ext, 'trace_samples', revision)
            if not modern and not duration_profile:
                if n<=0:
                    raise SegdError('InvalidSampleCount', 'Bu legacy profil pozitif açık örnek sayısı gerektirir.', position+27)
                if legacy_samples is not None and n!=legacy_samples:
                    raise SegdError('SampleCountConflict', 'Aynı legacy channel set içindeki iz uzunlukları farklı.', position+27)
                legacy_samples=n
            if modern and (ext[31] != 0x40 or n != ns):
                raise SegdError('InvalidHeader', 'Trace sample count/blok tipi channel set ile uyuşmuyor.', position + 20)
            if th[10] and not duration_profile:
                raise SegdError('UnsupportedTiming', 'Sıfır olmayan sample skew bu profilde desteklenmiyor.', position + 10)
            timestamp = None
            if optional_layout and actual_ext > 1:
                timestamp = _optional_rev3_blocks(ext[32:], position + 52, optional_layout, revision, trace=True)
            if n and optional_layout and timestamp_window != (timestamp is not None):
                raise SegdError('TimingConflict', 'İz zaman damgası için TF ve TE sıfır olmalı ve her izde Timestamp Header bulunmalı.', position)
            timing = int.from_bytes(th[6:9], 'big', signed=modern) / 256_000.0
            if duration_profile and abs(timing-cs_t0) > 0.5/256000:
                raise SegdError('TimingConflict', 'Rev 1.0 first timing word ve channel-set start farklı.', position + 6)
            if modern and not timestamp_window and timing and abs(timing - cs_t0) > max(1e-6, dt / 100):
                raise SegdError('TimingConflict', 'Trace timing ve channel-set start farklı; sessiz düzeltme yapılmadı.', position + 6)
            t0 = ((int.from_bytes(th[6:9], 'big')*16 + th[10]*g1[22])/4_096_000
                  if duration_profile else (cs_t0 if modern else timing))
            timing_known = True
            if timestamp_window:
                # An edited absolute-time trace with a zero stamp may be an
                # untimed placeholder. Preserve its samples and trace slot.
                timing_known = not (relative_time == 0 and record_time_us != 0 and
                                    timestamp == 0 and th[11] in (1, 2, 3))
                if timing_known:
                    t0 = (timestamp - record_time_us) / 1e6 + timing
            if th[4:6] == b'\xff\xff' and (modern or legacy428):
                field = legacy['extended_trace_number_bytes'] if legacy428 else (22, 3)
                number = int.from_bytes(_field_bytes(ext, field), 'big')
                if legacy428 and number <= 9999:
                    raise SegdError('InvalidHeader', 'Sercel genişletilmiş iz numarası geçersiz.', position + 4)
            else:
                number = bcd(th[4:6])
            if duration_profile and number != trace_index+1:
                raise SegdError('InvalidHeader', 'Rev 1.0 süre profili sıralı 1..N iz başlıkları gerektirir.', position + 4)
            data_at = position + 20 + len(ext)
            data_end = data_at + payload_bytes(n, sample_format)
            if data_end > size:
                raise SegdError('TruncatedSamples', 'İz örnekleri dosya sonunu aşıyor.', data_at)
            receiver_station = receiver_line = None
            sensor_test, test_blocks = None, 0
            measurements = ()
            if modern:
                receiver_station = _receiver_identifier(ext, 'receiver_station', revision)
                receiver_line = _receiver_identifier(ext, 'receiver_line', revision)
                if actual_ext > 1:
                    sensor_test, test_blocks = _sensor_test_header(ext, position + 20)
                    if sercel:
                        measurements = _sercel_sensor_measurements(ext, position + 20)
            elif legacy428:
                receiver_line = _legacy_receiver(ext, legacy['receiver_line_bytes'])
                receiver_station = _legacy_receiver(ext, legacy['receiver_station_bytes'])
            elif receiver := profile.get('receiver_identification'):
                receiver_line = _legacy_receiver(ext, receiver['line_bytes'], receiver['extended_line_bytes'],
                                                 receiver['extended_fraction_bits'])
                receiver_station = _legacy_receiver(ext, receiver['station_bytes'], receiver['extended_station_bytes'],
                                                    receiver['extended_fraction_bits'])
            traces.append(Trace(number, cs_id, kind, data_at, n, dt, t0, th[11], timing_known,
                                receiver_station, receiver_line, position, scan, sensor_test, test_blocks,
                                measurements, len(traces),
                                receiver_position(ext, position + 20, projected_crs) if projected_crs else None))
            position = data_end
    trailer_blocks = int.from_bytes(g2[12:16] if modern else g2[12:14], 'big')
    if modern and trailer_blocks == 0xffffffff:
        raise SegdError('UnsupportedTrailer', 'Uzunluğu bilinmeyen trailer henüz desteklenmiyor.', at + 44)
    end = position + trailer_blocks * 32
    if duration_profile and (at != 0 or trailer_blocks or end != size):
        raise SegdError('LengthConflict', 'Rev 1.0 süre profili tek record/dosya, trailer yok ve süre/dt ile tam dosya sınırı gerektirir; +1 örnek yorumu otomatik denenmedi.', position)
    if legacy428 and trailer_blocks:
        raise SegdError('UnsupportedTrailer', 'Sercel Rev 1 profilinde trailer düzeni doğrulanmadı.', position)
    if end > size:
        raise SegdError('TruncatedTrailer', 'Trailer dosya sınırını aşıyor.', position)
    if modern:
        declared = int.from_bytes(g3[8:16], 'big')
        header_declared = int.from_bytes(g3[24:28], 'big')
        data_declared = int.from_bytes(g3[16:24], 'big')
        if (declared and declared != end - at) or header_declared != header_size or data_declared != position - at:
            raise SegdError('LengthConflict', 'GH3 byte boyutları hesaplanan sınırlarla uyuşmuyor.', at + 64)
    warnings = ['Deneysel önizleme: fiziksel kalibrasyon ve recorder gain uygulanmadı.']
    if vendor_metadata.get('sercel_profile') == 'Land 2.1.0' and revision == '3.0':
        warnings.append('Sercel Land 2.1.0 profili ve GH2 Rev 3.0 bulundu. Başlıktaki standart revizyon korundu.')
    sequence_field=profile.get('sequence_field')
    if sequence_field:
        first,length=sequence_field['bytes']
        sequence_raw=int.from_bytes(g2[first-1:first-1+length],'big')
    else:
        sequence_raw=None
    sequence=sequence_raw if sequence_raw else (0 if duration_profile else None)
    sequence_state='not_defined' if sequence_field is None else 'valid' if sequence_raw else 'invalid_zero'
    if sequence_state in ('invalid_zero','zero_unspecified'):
        warnings.append('Sequence/record-set sıfır; gerçek hat veya event kimliği olarak kullanılmadı.')
    context = 'unknown'
    if duration_profile:
        warnings.append('Açık Rev 1.0 süre profili: NS=(TE−TF)/dt; skew base interval × byte/256 olarak bir kez eklendi. Genel Rev 1 desteği değildir.')
        external_at = at + header_size - external*32
        navigation = _read(f, external_at, min(external*32, 4096), size)
        if b'Ship,' in navigation and b'Gun,' in navigation:
            context = 'marine_navigation_tokens'
            warnings.append('Ship/Gun navigasyon ifadeleri deniz verisine işaret ediyor; yalnız görüntüleme denemesi, kara stack kabulü değildir.')
    if trailer_blocks:
        warnings.append('Trailer korunuyor; imported edit kararları henüz çözümlenmedi. Stack için hazır değil.')
    if any(t.edit_code for t in traces):
        warnings.append('Recorder trace-edit bayrakları mevcut; kalite kararı olarak otomatik uygulanmadı.')
    unknown_timing = sum(not t.timing_known for t in traces)
    if unknown_timing:
        warnings.append(f'{unknown_timing} düzenlenmiş izde zaman damgası sıfır; bu izlerin kayıt içi zamanı doğrulanamadı.')
    timing_rule = 'first_word_plus_base_interval_skew_once' if duration_profile else 'header_time_no_skew'
    if optional_layout and any(d[8] for d in descriptors):
        timing_rule = 'channel_set_or_trace_timestamp_relative_to_gh3_no_skew'
    timing_metadata = ({'record_time_zero_us': record_time_us,
                        'timestamp_reference': 'relative_to_record' if relative_time else 'gps_epoch'}
                       if optional_layout else {})
    uid = hashlib.sha256(f'{path}|{stamp}|{at}'.encode()).hexdigest()[:24]
    return Record(str(path), at, end, ordinal, ffid, revision, codec, sequence, uid,
                  stamp, traces, warnings, {'header_bytes': header_size, 'trailer_blocks': trailer_blocks,
                  'general_header_blocks': 1 + extra,
                  'scan_types': scans, 'channel_sets_per_scan': sets, 'scale_state': 'decoded_uncalibrated',
                  'correlation_state': 'unknown', 'geometry_state': 'unknown',
                  'physical_units': 'unknown', 'profile': (legacy if legacy428 else profile)['profile_id'],
                  'reader_algorithm_version':READER_ALGORITHM_VERSION,
                  'standard_source':profile['source_id'],
                  'fixture_ids':list((legacy if legacy428 else profile)['fixture_ids']),
                  'support_status':'experimental_synthetic_only' if legacy428 else profile['status'],
                  'sequence_state':sequence_state,'sequence_raw':sequence_raw,
                  'record_content':'waveform_samples' if any(t.nsamples for t in traces) else 'metadata_only',
                  'acquisition_context': context,
                  'reader_profile_selection': 'rev1-duration-8058' if duration_profile and allow_rev1_duration else reader_profile,
                  'sample_count_rule': 'rev1-exclusive-duration-v1' if duration_profile else 'explicit_header_count',
                  'timing_rule': timing_rule, 'unknown_timing_traces': unknown_timing,
                  **({'unused_channel_set_slots': unused_slots} if unused_slots else {}),
                  **({'sercel_profile': '428XL legacy', 'vendor_layout_source': legacy['source']} if legacy428 else {}),
                  **timing_metadata, **vendor_metadata})


def inspect_file(path: str | Path, cancel: Event | None = None, limits: Limits = Limits(),
                 reader_profile: str = 'auto', *, allow_rev1_duration: bool = False) -> Inspection:
    path = Path(path).resolve()
    result = Inspection(str(path))
    cancel = cancel or Event()
    size=None
    at=0
    try:
        if reader_profile not in {value for label,value in profile_selections()}:
            raise SegdError('UnknownProfile', 'Bilinmeyen okuyucu profili.')
        stamp = fingerprint(path)
        size = stamp[0]
        with path.open('rb') as f:
            label = _storage_unit_label(f, size)
            at = label['bytes'] if label else 0
            if label and at == size:
                raise SegdError('EmptyFile', 'Depolama etiketinin ardından atış kaydı bulunamadı.', at)
            indexed = 0
            while at < size:
                if cancel.is_set():
                    result.cancelled = True
                    break
                if len(result.records) >= limits.records:
                    raise SegdError('ResourceLimit', 'Dosya kayıt sayısı bütçeyi aşıyor.', at)
                record = _record(f, path, at, size, len(result.records)+1, stamp, limits, cancel,
                                 reader_profile, allow_rev1_duration, label)
                if label:
                    maximum = label['maximum_block_bytes']
                    length = record.end - at
                    if maximum and not label['byte_stream'] and (
                            length > maximum or label['structure'] == 'FIXREC' and length != maximum):
                        raise SegdError('StorageLengthConflict', 'Kayıt uzunluğu depolama etiketiyle uyuşmuyor.', at)
                    record.metadata['storage_unit_label'] = label.copy()
                if record.end <= at:
                    raise SegdError('InvalidLength', 'Record sınırı ilerlemiyor.', at)
                indexed += len(record.traces)
                if indexed > limits.indexed_traces:
                    raise SegdError('ResourceLimit', 'Dosya toplam indeks iz bütçesini aşıyor.', at)
                result.records.append(record)
                at = record.end
        if fingerprint(path) != stamp:
            result.records.clear()
            at=0
            raise SegdError('SourceChanged', 'Kaynak tarama sırasında değişti.')
        if not size:
            raise SegdError('EmptyFile', 'Dosya boş.')
    except (SegdError, OSError, ValueError) as e:
        if isinstance(e, SegdError) and e.code == 'Cancelled':
            result.cancelled = True
        else:
            result.errors.append({'code': getattr(e, 'code', 'ReadError'), 'offset': getattr(e, 'offset', 0), 'message': str(e)})
            if size is not None and at<size:
                result.quarantine.append({'start_offset':at,'end_offset':size,
                    'reason':getattr(e,'code','ReadError'),'record_boundary_known':False,
                    'policy':'unread_tail_no_resynchronization'})
    return result


def eligible_traces(record: Record) -> list[Trace]:
    seismic_type = 0x10 if record.revision.startswith('3.') else 1
    seismic = [trace for trace in record.traces if trace.nsamples and trace.channel_type == seismic_type]
    return seismic or [trace for trace in record.traces if trace.nsamples]


def read_preview(record: Record, limits: Limits = Limits(), cancel: Event | None = None,
                 trace_start: int = 0, *, receiver_lines: tuple[float, ...] | None = None) -> Preview:
    """Read a bounded contiguous page of eligible trace ordinals.

    ``trace_start`` is zero based within the seismic-preferred eligible list,
    filtered by receiver line when requested. The next page starts at
    ``preview.trace_start + len(preview.samples)``; traces are never thinned.
    Each selected trace still contains only its first ``preview_samples``
    samples. No sample-window paging or additional format support is implied.
    """
    if isinstance(trace_start, bool) or not isinstance(trace_start, (int, np.integer)) or trace_start < 0:
        raise ValueError('trace_start negatif olmayan bir tam sayı olmalı.')
    trace_start = int(trace_start)
    path = Path(record.path)
    if fingerprint(path) != record.fingerprint:
        raise SegdError('SourceChanged', 'Kaynak değişti; dosyayı yeniden tarayın.')
    cancel = cancel or Event()
    eligible = eligible_traces(record)
    if receiver_lines is not None:
        lines = frozenset(receiver_lines)
        eligible = [trace for trace in eligible if trace.receiver_line in lines]
    if (eligible and trace_start >= len(eligible)) or (not eligible and trace_start):
        raise ValueError('trace_start uygun izlerin sıra aralığı dışında.')
    if limits.preview_traces <= 0 or limits.preview_samples <= 0 or limits.preview_bytes < 8:
        raise SegdError('ResourceLimit', 'Önizleme için pozitif iz/örnek limiti ve en az bir float64 örnek bütçesi gerekli.')
    chosen = eligible[trace_start:trace_start + limits.preview_traces]
    arrays, selected = [], []
    budget = 0
    truncated = False
    profile=SCHEMA['profiles'].get(record.revision)
    if profile is None or record.format_code not in profile['sample_codes']:
        raise SegdError('UnsupportedCodec', 'Kayıt revizyonu ve örnek codec profili uyuşmuyor.',record.offset)
    sample_format=SCHEMA['sample_formats'][record.format_code]
    with path.open('rb', buffering=256 * 1024) as f:
        for trace in chosen:
            if cancel.is_set():
                raise SegdError('Cancelled', 'Önizleme iptal edildi.')
            n = min(trace.nsamples, limits.preview_samples)
            if budget + n * 8 > limits.preview_bytes:
                if not arrays:
                    raise SegdError('ResourceLimit', 'Tek önizleme izi örnek bütçesine sığmıyor; önizleme limitlerini değiştirin.', trace.data_offset)
                break
            raw = _read(f, trace.data_offset, payload_bytes(n, sample_format), record.fingerprint[0])
            values = decode_samples(raw, n, sample_format)
            values.setflags(write=False)
            selected.append(trace)
            arrays.append(values)
            budget += n * 8
            truncated |= n < trace.nsamples
    if fingerprint(path) != record.fingerprint:
        raise SegdError('SourceChanged', 'Kaynak önizleme sırasında değişti.')
    return Preview(record.uid, selected, arrays, len(eligible), truncated, trace_start, receiver_lines)


def header_hex(record: Record, count: int = 256) -> str:
    path = Path(record.path)
    if fingerprint(path) != record.fingerprint:
        raise SegdError('SourceChanged', 'Kaynak değişti.')
    with path.open('rb') as f:
        data = _read(f, record.offset, min(count, record.end-record.offset), record.fingerprint[0])
    return '\n'.join(f'{record.offset+i:010X}  {data[i:i+16].hex(" ").upper()}' for i in range(0, len(data), 16))


def read_trace_header(record: Record, trace_index: int) -> bytes:
    """Read the exact indexed demux header and extensions for a one-based record ordinal."""
    if not 1 <= trace_index <= len(record.traces):
        raise ValueError('İz sırası kayıt sınırları dışında.')
    trace = record.traces[trace_index - 1]
    start = trace.header_offset
    schema = SCHEMA['trace_inspection']
    base, width = schema['demux_bytes'], schema['extension_bytes']
    if start is None or not record.offset <= start < trace.data_offset <= record.end:
        raise SegdError('InvalidHeader', 'İzin başlık sınırları bilinmiyor.')
    size = trace.data_offset - start
    if not base <= size <= base + 255 * width or (size - base) % width:
        raise SegdError('InvalidHeader', 'İz başlığı uzunluğu geçersiz.', start)
    path = Path(record.path)
    if fingerprint(path) != record.fingerprint:
        raise SegdError('SourceChanged', 'Kaynak değişti; dosyayı yeniden tarayın.', start)
    with path.open('rb') as source:
        data = _read(source, start, size, record.fingerprint[0])
    if fingerprint(path) != record.fingerprint:
        raise SegdError('SourceChanged', 'Kaynak başlık okunurken değişti.', start)
    return data
