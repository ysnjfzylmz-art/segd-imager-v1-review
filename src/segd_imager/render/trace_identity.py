"""Source identities survive seismic/line selection, paging and derived windows."""


def acquisition_group(trace):
    return trace.scan_type, trace.channel_set, trace.channel_type


def trace_identity(trace):
    return dict(record_trace_index=trace.record_trace_index, source_header_offset=trace.header_offset,
                source_data_offset=trace.data_offset, trace_number=int(trace.number),
                scan_type=trace.scan_type, channel_set=int(trace.channel_set),
                channel_type=int(trace.channel_type), receiver_line=trace.receiver_line,
                receiver_station=trace.receiver_station, source_sample_start=trace.source_sample_start,
                receiver_position_header_offset=(trace.receiver_position.header_offset
                                                 if trace.receiver_position is not None else None))
