"""Verified active receiver positions available from SEG-D trace headers."""
from dataclasses import dataclass, field
from math import isfinite

from segd_imager.qc.sensor_qc import METRICS, SCHEMA, classify
from segd_imager.qc.sensor_qc_combinations import COMBINATIONS, COMBINATION_LABELS, common_failure_status


MAP_VERSION = SCHEMA['receiver_location_map']['algorithm_version']
POSITION_TYPES = {1: 'Planlanan', 2: 'Ölçülen', 3: 'İşlenmiş', 4: 'Nihai'}
_STATUS_PRIORITY = {'pass': 0, 'unknown': 1, 'partial': 2, 'fail': 3}


def verified_receiver_position(trace):
    point = trace.receiver_position
    if (point is None or not point.crs_signature or point.position_type not in POSITION_TYPES
            or not isfinite(point.easting_m) or not isfinite(point.northing_m)):
        return None
    return point


@dataclass
class _CoordinateLayer:
    positions: dict = field(default_factory=dict)
    common_statuses: dict = field(default_factory=dict)
    receiver_lines: set = field(default_factory=set)
    record_uids: set = field(default_factory=set)
    observations: int = 0


class ReceiverMapBuilder:
    """Accumulate verified, non-dead seismic observations from the QC caller."""

    def __init__(self, rules=None, *, metrics=(), combinations=True):
        rules = rules or {}
        applicable = {key: (METRICS[key]['label'], (key,)) for key in metrics if key in METRICS}
        if combinations:
            applicable.update((key, (COMBINATION_LABELS[key], members))
                              for key, members in COMBINATIONS.items())
        self._criteria = {}
        self._rules_by_criterion = {}
        for key, (label, members) in applicable.items():
            bounds = {part: rules[part] for part in members
                      if part in rules and any(bound is not None for bound in rules[part])}
            configured = len(bounds) == len(members)
            self._criteria[key] = dict(label=label, configured=configured)
            if configured:
                self._rules_by_criterion[key] = bounds
        self._configured_combinations = {key: COMBINATIONS[key] for key in self._rules_by_criterion
                                         if key in COMBINATIONS}
        self._component_rules = {part: {part: rules[part]}
                                 for parts in self._configured_combinations.values() for part in parts}
        self._active = 0
        self._located = 0
        self._layers = {}

    def add(self, record, trace, values=None):
        self._active += 1
        point = verified_receiver_position(trace)
        if point is None:
            return
        self._located += 1
        key = point.position_type, point.crs_signature
        layer = self._layers.get(key)
        if layer is None:
            layer = self._layers[key] = _CoordinateLayer()
        location = (point.easting_m, point.northing_m)
        measured = values or {}
        outcomes = tuple(classify(measured, bounds) for bounds in self._rules_by_criterion.values())
        previous = layer.positions.get(location)
        if previous is not None:
            outcomes = tuple(max(earlier, current, key=_STATUS_PRIORITY.__getitem__)
                             for earlier, current in zip(previous, outcomes, strict=True))
        layer.positions[location] = outcomes
        if self._configured_combinations:
            components = {key: classify(measured, bounds) for key, bounds in self._component_rules.items()}
            status = tuple(common_failure_status(tuple(components[key] for key in members))
                           for members in self._configured_combinations.values())
            previous_status = layer.common_statuses.get(location)
            if previous_status is not None:
                status = tuple(max(earlier, current, key=_STATUS_PRIORITY.__getitem__)
                               for earlier, current in zip(previous_status, status, strict=True))
            layer.common_statuses[location] = status
        if trace.receiver_line is not None and isfinite(trace.receiver_line):
            layer.receiver_lines.add(trace.receiver_line)
        layer.record_uids.add(record.uid)
        layer.observations += 1

    def finish(self, *, complete=True):
        layers = []
        for (kind, frame), layer in sorted(self._layers.items()):
            ordered = sorted(layer.positions)
            outcomes = {key: [layer.positions[point][column] for point in ordered]
                        for column, key in enumerate(self._rules_by_criterion)}
            common_outcomes = {key: [layer.common_statuses[point][column] for point in ordered]
                               for column, key in enumerate(self._configured_combinations)}
            layers.append(dict(position_type=kind, crs_signature=frame, positions=ordered, outcomes=outcomes,
                               common_outcomes=common_outcomes,
                               receiver_lines=sorted(layer.receiver_lines), record_count=len(layer.record_uids),
                               observations=layer.observations))
        return {
            'algorithm_version': MAP_VERSION,
            'source': 'segd_trace_receiver_position',
            'coordinate_units': 'm',
            'axis_order': ('easting', 'northing'),
            'complete': bool(complete),
            'active_observations': self._active,
            'located_observations': self._located,
            'missing_observations': self._active - self._located,
            'criteria': self._criteria,
            'layers': layers,
        }


def receiver_map_data(rows, *, complete=True, rules=None, metrics=(), combinations=True):
    builder = ReceiverMapBuilder(rules, metrics=metrics, combinations=combinations)
    for row in rows:
        builder.add(*row)
    return builder.finish(complete=complete)
