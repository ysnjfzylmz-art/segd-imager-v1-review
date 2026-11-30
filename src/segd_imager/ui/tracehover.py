"""Format the trace metadata under the pointer using its reported units."""
from bisect import bisect_left
from operator import attrgetter

from segd_imager.qc.sensor_qc import measurement_values, recorder_status

TEST_LABELS = {'pass': 'Geçti', 'fail': 'Kaldı', 'warning': 'Uyarı',
               'ambiguous': 'Belirsiz', 'unknown': 'Bilinmiyor'}


def trace_hover_text(record, trace, source=None, *, wired=False):
    ordinal = 0
    if source is not None and trace.header_offset is not None:
        index = bisect_left(record.traces, trace.header_offset, key=attrgetter('header_offset'))
        if index < len(record.traces) and record.traces[index].header_offset == trace.header_offset:
            ordinal = index + 1
    values = measurement_values(trace, source, ordinal, wired=wired)

    def metric(key, unit, *, signed=False):
        value = values.get(key)
        if value is None:
            return ''
        if signed and value:
            return f'{value:+.5g} {unit}'
        return f'{value:.5g} {unit}'

    leakage = ' · '.join(filter(None, (metric('leakage_mv', 'mV'), metric('leakage_mohm', 'MΩ'),
                                      metric('leakage_ua', 'µA'))))
    noise = metric('noise_db', 'dB')
    if noise and source is not None:
        noise += f' (ref. {source.noise_db_reference})'
    elif source is not None and source.noise_unit:
        noise = metric('noise_rms', source.noise_unit.replace('_', ' '))
    tilt = ' · '.join(filter(None, (metric('tilt_deg', '°', signed=True), metric('tilt_pct', '%', signed=True))))
    station = f'{trace.receiver_station:.12g}' if trace.receiver_station is not None else '—'
    line = f'{trace.receiver_line:.12g}' if trace.receiver_line is not None else '—'
    origin = ('Başlık + Noise CSV' if wired else 'CSV ölçümü') if source else 'Başlık'
    return '\n'.join((f'İstasyon {station} · İz {trace.number}',
                      f'Hat {line} · Set {trace.channel_set}',
                      f'Leakage  {leakage or "—"}', f'Noise  {noise or "—"}',
                      f'Tilt  {tilt or "—"}', f'Resistance  {metric("resistance_ohm", "Ω") or "—"}',
                      f'Cihaz testi {TEST_LABELS[recorder_status(trace)]} · {origin}'))
