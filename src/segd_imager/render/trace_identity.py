"""Source identities survive seismic/line selection, paging and derived windows."""
from dataclasses import replace


def acquisition_group(trace):
    return trace.scan_type, trace.channel_set, trace.channel_type


def native_blocks(traces, samples):
    """Contiguous, bounded rows on one native grid. Never reorder channels."""
    start = 0
    while start < len(samples):
        first = traces[start]
        size = len(samples[start])
        # Bound temporary float64 matrices even on long records.
        limit = min(32, max(1, 131072 // max(size, 1)))
        stop = start + 1
        if size and first.timing_known:
            group = acquisition_group(first)
            while stop < min(start + limit, len(samples)):
                other = traces[stop]
                if (not other.timing_known or len(samples[stop]) != size
                        or other.dt != first.dt or other.t0 != first.t0
                        or acquisition_group(other) != group):
                    break
                stop += 1
        yield start, stop
        start = stop


def receiver_group(trace):
    return (*acquisition_group(trace), trace.receiver_line)


def crop_traces(traces, start, stop):
    """Carry source coordinates through a common native sample slice."""
    return [replace(t, t0=t.t0 + start * t.dt, nsamples=stop - start,
                    source_sample_start=t.source_sample_start + start) for t in traces]


def crop_provenance(preview):
    """Keep filtered-list and source record indices distinct, including unknowns."""
    traces = preview.traces
    first = traces[0]
    common = all(t.source_sample_start == first.source_sample_start for t in traces)
    return dict(preview_trace_start=preview.trace_start,
                source_trace_start=first.record_trace_index,
                source_sample_start=first.source_sample_start if common else None,
                trace_identities=[dict(trace_identity(t), source_sample_stop=t.source_sample_start + t.nsamples)
                                  for t in traces])


def trace_identity(trace):
    return dict(record_trace_index=trace.record_trace_index, source_header_offset=trace.header_offset,
                source_data_offset=trace.data_offset, trace_number=int(trace.number),
                scan_type=trace.scan_type, channel_set=int(trace.channel_set),
                channel_type=int(trace.channel_type), receiver_line=trace.receiver_line,
                receiver_station=trace.receiver_station, source_sample_start=trace.source_sample_start,
                receiver_position_header_offset=(trace.receiver_position.header_offset
                                                 if trace.receiver_position is not None else None))
