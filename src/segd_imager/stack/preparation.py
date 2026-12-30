"""Metadata-only selection snapshot and independent stack readiness checks.

This is a preparation report, not a processing node. It does not load samples,
change recorder flags, infer acquisition metadata, or generate a seismic section.
The canonical readiness states come from docs/segd/13, not a sequence of stages.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from segd_imager.io.segd.reader import fingerprint

ALGORITHM_VERSION = 'stack-preparation-1'
MAX_RECORDS = 1_000
MAX_TRACES = 100_000
MAX_DIAGNOSTICS = 20
READINESS_STATES = ('ready', 'blocked', 'unknown', 'not_applicable')


def _check(identifier, status, reasons, **details):
    assert status in READINESS_STATES
    return dict(id=identifier, status=status, reasons=reasons,
                blocking=status in ('blocked', 'unknown'), **details)


def _token(value):
    """Bound source-controlled strings; never serialize arbitrary metadata."""
    return str(value)[:512]


def _finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except (OverflowError, ValueError):
        return False


def _bounded_records(records):
    selected = []
    for entry in records:
        if len(selected) == MAX_RECORDS:
            return selected, True
        selected.append(entry)
    return selected, False


def _snapshot(record):
    # Include the complete indexed trace descriptors, never a preview page or
    # display envelope. Stream the hash so its temporary storage is bounded.
    digest = hashlib.sha256()
    for trace in record.traces:
        digest.update(repr((trace.number, trace.channel_set, trace.channel_type,
                            trace.data_offset, trace.nsamples, trace.dt, trace.t0,
                            trace.edit_code, trace.timing_known)).encode('utf-8'))
    return dict(source_event_uid=record.uid, path=str(record.path),
                record_offset=record.offset, record_end=record.end,
                ffid=record.ffid, ordinal=record.ordinal,
                fingerprint=list(record.fingerprint), trace_count=len(record.traces),
                trace_descriptor_sha256=digest.hexdigest())


def build_stack_preparation(records, geometry=None, current_records=None):
    """Return a JSON-safe, bounded snapshot of explicit Record selections.

    Duplicate UIDs are deduplicated; identical FFIDs remain independent events.
    Fingerprints are checked once per source via stat (size and mtime_ns), not a
    content hash or sample read. ``current_records`` optionally checks membership
    in the current index. Caller-declared geometry never becomes field verified.
    Unknown prerequisites remain unknown even when their consequence blocks a
    future job. ``can_generate_stack`` is False while the engine is unavailable.
    """
    entries, record_overflow = _bounded_records(records)
    reasons = []
    if record_overflow:
        reasons.append(f'Seçim {MAX_RECORDS} kayıt bütçesini aşıyor; rapor ilk kayıtlarla sınırlı.')
    by_uid = {}
    snapshots = {}
    trace_total = 0
    duplicate_count = 0
    trace_overflow = False
    for record in entries:
        if not isinstance(record.uid, str) or not record.uid or len(record.uid) > 256:
            reasons.append('Seçilen kaydın geçerli source_event_uid kimliği yok.')
            continue
        count = len(record.traces)
        if record.uid not in by_uid and trace_total + count > MAX_TRACES:
            trace_overflow = True
            reasons.append(f'Seçim {MAX_TRACES} indekslenmiş iz bütçesini aşıyor; kayıt rapora alınmadı.')
            break
        snapshot = _snapshot(record)
        if record.uid in by_uid:
            duplicate_count += 1
            if snapshot != snapshots[record.uid]:
                reasons.append(f'Aynı UID için farklı indeks snapshot bilgisi: {_token(record.uid)}')
            continue
        by_uid[record.uid] = record
        snapshots[record.uid] = snapshot
        trace_total += count
    selected = [by_uid[uid] for uid in sorted(by_uid)]
    snapshot_list = [snapshots[record.uid] for record in selected]
    if not selected:
        reasons.append('Stack hazırlığı için en az bir atış kaydı açıkça seçilmeli.')
    if current_records is not None:
        current_uids = {record.uid for record in current_records}
        stale = sorted(set(by_uid) - current_uids)
        if stale:
            reasons.append(f'Seçilen {len(stale)} UID güncel indekste yok; seçim yenilenmeli.')
    checks = [_check('selection', 'blocked' if reasons else 'ready',
                     reasons[:MAX_DIAGNOSTICS] or ['Seçim benzersiz record UID snapshot ile çözüldü; FFID anahtar değildir.'],
                     duplicate_uid_count=duplicate_count,
                     truncated=record_overflow or trace_overflow)]

    source_cache = {}
    source_problems = []
    for record in selected:
        path = str(Path(record.path).resolve())
        if path not in source_cache:
            try:
                source_cache[path] = fingerprint(Path(path))
            except OSError:
                source_cache[path] = None
        actual = source_cache[path]
        if actual is None:
            source_problems.append(f'Kaynak bulunamadı veya stat bilgisi okunamadı: {_token(path)}')
        elif tuple(record.fingerprint) != actual:
            source_problems.append(f'Kaynak boyutu veya mtime değişti; yeniden indeksleyin: {_token(record.uid)}')
        elif (not isinstance(record.offset, int) or not isinstance(record.end, int)
              or not 0 <= record.offset < record.end <= actual[0]):
            source_problems.append(f'Kayıt byte sınırları kaynakla uyuşmuyor: {_token(record.uid)}')
    checks.append(_check('source_integrity',
                         'blocked' if source_problems else 'ready' if selected else 'unknown',
                         source_problems[:MAX_DIAGNOSTICS] or [
                             'Seçili kaynakların boyut/mtime fingerprint bilgisi indeksle eşleşiyor; içerik hash doğrulaması yapılmadı.'
                             if selected else 'Kaynak doğrulamak için seçim yok.'],
                         checked_source_count=len(source_cache),
                         verification_method='stat_size_mtime_ns',
                         diagnostic_count=len(source_problems)))

    geometry_report = None
    if geometry is not None and selected and not (record_overflow or trace_overflow):
        from segd_imager.geometry.csv_geometry import GeometryError, join_geometry
        try:
            geometry_report = join_geometry(selected, geometry)
            complete = bool(geometry_report['complete'])
            geometry_status = 'ready' if complete else 'blocked'
            geometry_reasons = [
                'Seçilen bütün indeks izleri açık UID/iz anahtarıyla eşleşti; koordinat çerçevesi kullanıcı beyanıdır, saha doğrulaması değildir.'
                if complete else 'Geometri eşlemesi eksik veya çelişkili; tam kayıt izleri çözümlenmeli.']
        except GeometryError as error:
            geometry_status = 'blocked'
            geometry_reasons = [f'Geometri eşleme hatası: {_token(error)}']
    else:
        complete = False
        geometry_status = 'unknown'
        geometry_reasons = ['Geometri yüklenmedi veya bütçesi geçerli bir seçim yok; geometriye bağlı etki bilinmiyor.']
    checks.append(_check('geometry', geometry_status, geometry_reasons,
                         field_verified=False))

    bad_timing = 0
    timing_grids = set()
    channel_types = set()
    channel_sets = set()
    imported_edits = 0
    trailer_records = 0
    empty_records = 0
    for record in selected:
        if not record.traces:
            empty_records += 1
        if record.metadata.get('trailer_blocks', 0):
            trailer_records += 1
        for trace in record.traces:
            valid = (trace.timing_known and isinstance(trace.nsamples, int) and not isinstance(trace.nsamples, bool)
                     and trace.nsamples > 0
                     and _finite_number(trace.dt) and trace.dt > 0
                     and _finite_number(trace.t0))
            if valid:
                if len(timing_grids) < MAX_DIAGNOSTICS:
                    timing_grids.add((trace.dt, trace.t0, trace.nsamples))
            else:
                bad_timing += 1
            if len(channel_types) < MAX_DIAGNOSTICS:
                channel_types.add(trace.channel_type)
            if len(channel_sets) < MAX_DIAGNOSTICS:
                channel_sets.add(trace.channel_set)
            imported_edits += bool(trace.edit_code)
    timing_status = 'blocked' if bad_timing or empty_records else 'unknown'
    timing_reasons = ([f'{bad_timing} geçersiz veya bilinmeyen iz zamanlaması ve {empty_records} örneksiz kayıt var.']
                      if timing_status == 'blocked' else [
                          'İndeks dt/t0/örnek sayısı yapısal olarak geçerli; trigger, zaman anchor ve kayıtlar arası hizalama doğrulanmadı.'
                          if selected else 'Zamanlama için seçim yok.'])
    checks.append(_check('timing', timing_status, timing_reasons,
                         structural_grid_valid=bool(selected) and not (bad_timing or empty_records),
                         grid_examples=[dict(dt_seconds=g[0],t0_seconds=g[1],nsamples=g[2]) for g in sorted(timing_grids)],
                         trigger_verified=False, absolute_time_verified=False))

    scales = sorted({_token(record.metadata.get('scale_state', 'unknown')) for record in selected})
    units = sorted({_token(record.metadata.get('physical_units', 'unknown')) for record in selected})
    known_units = set(units) - {'unknown', '', 'None'}
    known_scales = set(scales) - {'unknown', '', 'None', 'decoded_uncalibrated'}
    amplitude_conflict = len(known_units) > 1 or len(known_scales) > 1
    checks.append(_check('amplitude', 'blocked' if amplitude_conflict else 'unknown', [
        'Bilinen birim veya ölçek durumları uyumsuz; aynı genlikmiş gibi birleştirilemez.' if amplitude_conflict else
        'Recorder ölçeği/gain uyumu doğrulanmadı. Fiziksel kalibrasyon her tanısal stack için zorunlu değildir; bilinmeyen ölçek eşdeğer sayılmaz.'],
        scale_states=scales, physical_units=units, calibration_applied_by_preparation=False))

    correlations = sorted({_token(record.metadata.get('correlation_state', 'unknown')) for record in selected})
    states = set(correlations)
    if 'uncorrelated' in states:
        correlation_status = 'blocked'
        correlation_reason = ('Correlated ve uncorrelated kayıtlar aynı flow içinde birleştirilemez.'
                              if 'correlated' in states else 'Uncorrelated vibroseis giriş için doğrulanmış correlation işlemi gerekiyor.')
    elif not states or states - {'correlated', 'not_applicable'}:
        correlation_status = 'unknown'
        correlation_reason = 'Correlation durumu bilinmiyor veya çözümlenmemiş; görünüşten tahmin edilmedi.'
    else:
        correlation_status = 'not_applicable' if states == {'not_applicable'} else 'ready'
        correlation_reason = 'Açık correlation durumları çözülmüş; bu kontrol trigger veya wavelet uyumunu doğrulamaz.'
    checks.append(_check('correlation', correlation_status, [correlation_reason], states=correlations))
    checks.append(_check('component', 'unknown', [
        'Header kanal türü sensör yönelimini veya tek PP bileşenini doğrulamaz; bileşen eşlemesi gerekli.'],
        channel_types=sorted(channel_types), channel_sets=sorted(channel_sets)))
    checks.append(_check('statics', 'unknown', [
        'Statik model, datum, replacement velocity, işaret ve uygulanma geçmişi bilinmiyor. Düzeltmesiz tanısal ürün seçimi henüz uygulanmadı.']))
    checks.append(_check('velocity', 'unknown', [
        'Hız modeli ve NMO/stretch mute parametreleri henüz tanımlanmadı.']))
    checks.append(_check('masks', 'unknown', [
        'Imported edit/trailer çözümlemesi ve sürümlü kullanıcı exclusion/mute maskeleri hazır değil. WARNING otomatik exclusion değildir.'],
        recorder_edit_trace_count=imported_edits, trailer_record_count=trailer_records,
        imported_edits_resolved=False, user_masks_resolved=False,
        automatic_exclusions_applied=False))

    contexts = sorted({_token(record.metadata.get('acquisition_context', 'unknown')) for record in selected})
    if 'marine_navigation_tokens' in contexts or any(c in ('marine', 'converted_wave') for c in contexts):
        domain_status = 'blocked'
        domain_reason = 'Deniz navigasyon göstergesi veya kara PP dışı bağlam var; bu kara PP zinciri kabulü değildir. Deniz işlem motoruna otomatik geçilmedi.'
    elif contexts and set(contexts) <= {'land_pp', 'land_pp_2d', 'land_pp_3d'}:
        domain_status = 'ready'
        domain_reason = 'Açık kara PP bağlam beyanı mevcut; geometri/bileşen ve diğer kontroller bağımsızdır.'
    else:
        domain_status = 'unknown'
        domain_reason = 'Kara PP acquisition bağlamı doğrulanmadı; uzantıdan veya görüntüden varsayılmadı.'
    checks.append(_check('acquisition_domain', domain_status, [domain_reason], contexts=contexts))
    checks.append(_check('engine', 'blocked', ['NMO/CMP binleme/stack/fold motoru bu ilk hazırlık sürümünde uygulanmadı.']))
    selection_hash = hashlib.sha256(json.dumps(snapshot_list, ensure_ascii=False, sort_keys=True,
                                               separators=(',', ':')).encode('utf-8')).hexdigest()
    return dict(algorithm_version=ALGORITHM_VERSION, selection_hash=selection_hash,
                source_event_uids=sorted(by_uid), selected_event_count=len(selected),
                selected_trace_count=trace_total, selection=snapshot_list,
                selection_truncated=record_overflow or trace_overflow,
                checks=checks, aggregate_status='blocked', can_generate_stack=False,
                geometry_ready=geometry_status == 'ready', field_verified=False,
                geometry=geometry_report, sample_reads=0, source_files_modified=False,
                scope='metadata_only_preparation; no sample processing or seismic section',
                provenance=dict(identity='resolved Record.uid; not FFID/station/filename',
                                source_verification='stat_size_mtime_ns; no content hash',
                                geometry='explicit user declaration; never field verified',
                                reader_algorithm_versions=sorted({_token(r.metadata.get('reader_algorithm_version', 'unknown')) for r in selected})),
                limits=dict(max_selected_records=MAX_RECORDS,max_selected_traces=MAX_TRACES,
                            max_diagnostic_examples=MAX_DIAGNOSTICS))
