"""Equal-weight daily averages for wired sensor QC."""
from collections import Counter
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from itertools import groupby
from math import isfinite
from pathlib import Path
import re

from segd_imager.io.segd.reader import SegdError, fingerprint
from segd_imager.qc.receiver_map import ReceiverMapBuilder, verified_receiver_position
from segd_imager.qc.sensor_qc import (classify, dead_channel_reason, measurement_values,
                                     seismic_channel_type, wired_header_metrics, zero_filled_seismic_traces)
from segd_imager.qc.sensor_qc_combinations import (COMBINATIONS, combo_summary, count_combination_outcomes,
                                                  new_combo_counts)


DAILY_ALGORITHM_VERSION = 'daily-sensor-qc-8'
DAILY_METRICS = ('leakage_mohm', 'resistance_ohm', 'tilt_pct')


def parse_percent(text):
    text = text.strip()
    if len(text) > 16 or not re.fullmatch(r'\+?(?:\d+(?:[.,]\d*)?|[.,]\d+)', text):
        raise ValueError('Oranı 0 ile 100 arasında bir sayı olarak girin.')
    try:
        value = Decimal(text.replace(',', '.'))
    except InvalidOperation as error:
        raise ValueError('Oranı 0 ile 100 arasında bir sayı olarak girin.') from error
    if not value.is_finite() or not 0 <= value <= 100:
        raise ValueError('Oranı 0 ile 100 arasında bir sayı olarak girin.')
    return value


def shot_success(counts, eligible):
    if not eligible or not (counts['pass'] or counts['fail']):
        return None
    return Fraction(100 * counts['pass'], eligible), Fraction(100 * (eligible - counts['fail']), eligible)


def _average_success(rates, total):
    if not rates:
        return None
    lower = sum(lo for lo, _ in rates) / total
    upper = (sum(hi for _, hi in rates) + 100 * (total - len(rates))) / total
    return lower, upper


def combination_success(summary):
    if not summary['configured'] or not summary['eligible']:
        return None
    eligible = summary['eligible']
    return Fraction(100 * summary['pass'], eligible), Fraction(100 * (eligible - summary['fail']), eligible)


def _summarize_combinations(shots, rules):
    checked = [shot for shot in shots if shot['eligible'] is not None]
    eligible = sum(shot['eligible'] for shot in checked)
    joint_counts = new_combo_counts(rules)
    for shot in checked:
        for key, counts in joint_counts.items():
            row = shot['combinations'][key]
            for status in ('pass', 'fail', 'unknown', 'common_fail'):
                counts[status] += row[status]
    summaries = combo_summary(joint_counts, eligible)
    for key, summary in summaries.items():
        rates = [rate for shot in checked
                 if (rate := combination_success(shot['combinations'][key])) is not None]
        summary['pooled'] = combination_success(summary)
        summary['average'] = _average_success(rates, len(shots))
    return summaries


def summarize_metric(shots, key, target):
    rates = [shot['success'][key] for shot in shots if shot['success'][key] is not None]
    average = _average_success(rates, len(shots))
    status = 'unconfigured' if target is None else 'unknown'
    if average is not None:
        lower, upper = average
        if target is not None:
            if lower >= target:
                status = 'pass'
            elif upper < target:
                status = 'fail'
    return dict(average=average, complete=sum(lo == hi for lo, hi in rates), status=status)


def worst_shots(shots):
    ranked = []
    for shot in shots:
        rates = tuple(shot['success'].values())
        if all(rate is not None and rate[0] == rate[1] for rate in rates):
            score = sum(rate[0] for rate in rates) / len(DAILY_METRICS)
            ranked.append((score, shot))
    if not ranked:
        return [], 0
    lowest = min(score for score, _ in ranked)
    return [shot for score, shot in ranked if score == lowest], len(ranked)


def record_identity(record):
    return dict(uid=record.uid, ffid=record.ffid, filename=Path(record.path).name,
                path=record.path, ordinal=record.ordinal, offset=record.offset)


def _confirm_receiver_passes(receiver_passes, point, outcomes, combinations):
    location = point.crs_signature, point.easting_m, point.northing_m, point.position_type
    passes = {key for key, outcome in outcomes.items() if outcome == 'pass'}
    passes.update(key for key in combinations if all(member in passes for member in COMBINATIONS[key]))
    if location in receiver_passes:
        receiver_passes[location].intersection_update(passes)
    else:
        receiver_passes[location] = passes


def _recovery_order(records):
    times = [record.metadata.get('record_time_zero_us') if record.metadata.get('timestamp_reference') == 'gps_epoch'
             else None for record in records]
    if all(type(time) is int and time > 0 for time in times):
        return sorted(zip(times, range(len(records)), strict=True))
    return list(enumerate(range(len(records))))


def evaluate_shot(record, rules, csv_source, cancel, signal=None, *, on_active_trace=None, fault_rows=None,
                  receiver_passes=None):
    metrics = {key: Counter() for key in DAILY_METRICS}
    success = dict.fromkeys(DAILY_METRICS)
    joint_counts = new_combo_counts(rules)
    fault_counts = Counter()
    result = dict(**record_identity(record), total=0, eligible=None, excluded=None, metrics=metrics,
                  measured=Counter(), success=success, combinations=combo_summary(joint_counts, 0),
                  fault_counts=fault_counts, note='')
    seismic = seismic_channel_type(record)
    traces = [(i, t) for i, t in enumerate(record.traces, 1) if t.channel_type == seismic]
    result['total'] = len(traces)
    if not traces:
        result['note'] = 'Sismik iz bulunamadı.'
        return result

    try:
        if signal is not None and fingerprint(Path(record.path)) != record.fingerprint:
            raise SegdError('SourceChanged', 'Kaynak değişti. Dosyayı yeniden tarayın.')
        zero_offsets, checked, expected = (signal if signal is not None else
                                           zero_filled_seismic_traces(record, cancel))
    except (OSError, SegdError) as error:
        if cancel.is_set():
            return None
        result['note'] = f'Ham iz denetimi başarısız. {error}'
        return result
    if cancel.is_set():
        return None
    if checked != expected:
        result['note'] = f'Ham iz denetimi kısmi ({checked}/{expected}).'
        return result

    wired = wired_header_metrics(record)
    per_metric = {key: {key: rules[key]} for key in (*DAILY_METRICS, 'noise_rms') if key in rules}
    excluded = 0
    for ordinal, trace in traces:
        if cancel.is_set():
            return None
        values = measurement_values(trace, csv_source, ordinal, wired=True) if wired else {}
        if dead_channel_reason(trace, values, rules, zero_offsets):
            excluded += 1
            continue
        if on_active_trace is not None:
            on_active_trace(record, trace, values)
        for key in DAILY_METRICS:
            value = values.get(key)
            if value is not None and isfinite(value):
                result['measured'][key] += 1
        outcomes = {key: classify(values, bounds) for key, bounds in per_metric.items()}
        for key in DAILY_METRICS:
            if key in outcomes:
                metrics[key][outcomes[key]] += 1
        common_failures = count_combination_outcomes(joint_counts, outcomes)
        failures = tuple(key for key, outcome in outcomes.items() if outcome == 'fail')
        point = verified_receiver_position(trace) if receiver_passes is not None or fault_rows is not None else None
        if receiver_passes is not None and point is not None:
            _confirm_receiver_passes(receiver_passes, point, outcomes, joint_counts)
        if not failures:
            continue
        criteria = failures + common_failures
        fault_counts.update(criteria)
        fault_counts['all_sensor_faults'] += 1
        if fault_rows is not None and point is not None:
            fault_rows.append(dict(record_uid=record.uid, ffid=record.ffid, record_ordinal=record.ordinal,
                                   trace_index=ordinal, trace_number=trace.number, scan_type=trace.scan_type,
                                   channel_set=trace.channel_set, receiver_line=trace.receiver_line,
                                   receiver_station=trace.receiver_station, easting_m=point.easting_m,
                                   northing_m=point.northing_m, position_type=point.position_type,
                                   crs_signature=point.crs_signature, criteria=criteria))

    eligible = len(traces) - excluded
    for key in DAILY_METRICS:
        if key in per_metric:
            success[key] = shot_success(metrics[key], eligible)
    note = ''
    if not eligible:
        note = 'Oran paydasına giren iz yok.'
    elif not wired:
        note = 'Kablolu jeofon ölçüm profili doğrulanamadı.'
    result.update(eligible=eligible, excluded=excluded,
                  combinations=combo_summary(joint_counts, eligible), note=note)
    return result


def evaluate_daily(records, rules, targets, sources, signal_checks, cancel, progress, *, incomplete_inventory=False):
    records = tuple(records)
    shots = [None] * len(records)
    done = 0
    fault_rows = []
    last_receiver_pass = {}
    map_metrics = (*DAILY_METRICS, 'noise_rms') if 'noise_rms' in rules or sources else DAILY_METRICS
    receiver_map = ReceiverMapBuilder(rules, metrics=map_metrics)
    for order, group in groupby(_recovery_order(records), key=lambda item: item[0]):
        receiver_passes = {}
        first_new_fault = len(fault_rows)
        for _, index in group:
            if cancel.is_set():
                return None
            record = records[index]
            shot = evaluate_shot(record, rules, sources.get(record.uid), cancel, signal_checks.get(record.uid),
                                 on_active_trace=receiver_map.add, fault_rows=fault_rows, receiver_passes=receiver_passes)
            if shot is None:
                return None
            shots[index] = shot
            done += 1
            progress(done, len(records))
        for location, passes in receiver_passes.items():
            for criterion in passes:
                key = (*location, criterion)
                if key in last_receiver_pass:
                    last_receiver_pass[key] = order
        for row in fault_rows[first_new_fault:]:
            row['shot_order'] = order
            location = row['crs_signature'], row['easting_m'], row['northing_m'], row['position_type']
            for criterion in row['criteria']:
                last_receiver_pass.setdefault((*location, criterion), None)
    if cancel.is_set():
        return None

    metrics = {key: summarize_metric(shots, key, targets.get(key)) for key in DAILY_METRICS}
    for key, metric in metrics.items():
        metric['measured_traces'] = sum(shot['measured'][key] for shot in shots)
        metric['measured_shots'] = sum(
            1 for shot in shots if shot['eligible'] and shot['measured'][key] == shot['eligible'])
    active = [metrics[key]['status'] for key in targets]
    limit_status = 'unconfigured'
    if active:
        limit_status = 'fail' if 'fail' in active else 'pass' if all(state == 'pass' for state in active) else 'unknown'
    incomplete_traces = any(shot['total'] and shot['eligible'] is None for shot in shots)
    coverage_incomplete = incomplete_inventory or incomplete_traces
    daily_status = 'unknown' if active and coverage_incomplete else limit_status
    worst, comparable = worst_shots(shots)
    checked = [shot for shot in shots if shot['eligible'] is not None]
    return dict(shots=shots, metrics=metrics, combinations=_summarize_combinations(shots, rules),
                daily_status=daily_status, limit_status=limit_status,
                coverage_incomplete=coverage_incomplete, worst=worst, comparable=comparable,
                fault_rows=fault_rows, last_receiver_pass=last_receiver_pass,
                receiver_map=receiver_map.finish(complete=not coverage_incomplete),
                excluded_shots=sum(bool(shot['excluded']) for shot in shots),
                checked_shots=len(checked), indexed_traces=sum(shot['total'] for shot in shots),
                verified_traces=sum(shot['total'] for shot in checked),
                eligible_traces=sum(shot['eligible'] for shot in checked))
