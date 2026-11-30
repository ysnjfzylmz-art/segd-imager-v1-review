"""Scoped SEG-D 3.x projected receiver coordinates, §§8.12–8.13 and Appendix D.

Only explicit Easting/Northing metre CRS stanzas and good positions are enabled.
Planned/preplot, measured, processed and final position types remain distinct.
"""
from dataclasses import dataclass
from hashlib import sha256
import math
import re
import struct

from segd_imager.io.segd.registry import SCHEMA

LAYOUT = SCHEMA['trace_inspection']['receiver_geometry']
BLOCK_BYTES = LAYOUT['block_bytes']


def _slice(block, field):
    start, length = LAYOUT[field]
    return block[start - 1:start - 1 + length]


@dataclass(frozen=True, slots=True)
class ReceiverPosition:
    easting_m: float
    northing_m: float
    crs_id: int
    crs_signature: str
    header_offset: int
    position_type: int


def projected_crs_blocks(blocks: bytes) -> dict[int, str]:
    """Read explicit location-data stanzas from the standard 0x55 blocks."""
    chunks = [blocks[i:i + BLOCK_BYTES - 1] for i in range(0, len(blocks), BLOCK_BYTES)
              if blocks[i + BLOCK_BYTES - 1] == LAYOUT['crs_block_type']]
    text = b''.join(chunks).decode('ascii', errors='replace')
    candidates = {}
    for stanza in re.split(r'(?=\(\(SEG:)', text, flags=re.IGNORECASE):
        explicit = stanza.casefold().startswith('((seg: location data ver 3.0))')
        implicit = stanza.casefold().startswith('((seg: location data epsg reference ver 3.0))')
        if not explicit and not implicit:
            continue
        fields = {}
        for line in stanza.splitlines()[1:]:
            if '=' in line:
                key, value = map(str.strip, line.split('=', 1))
                fields.setdefault(key.casefold(), []).append(value)
        ids = fields.get('location data stanza id', [])
        if len(ids) != 1 or not ids[0].isdigit() or not 0 < int(ids[0]) <= 65535:
            continue
        identifier = int(ids[0])
        candidates.setdefault(identifier, set())
        if implicit or any(len(values) != 1 for values in fields.values()):
            candidates[identifier].add(None)
            continue
        fields = {key: values[0] for key, values in fields.items()}
        projected = (fields.get('crs type', '').casefold() == 'projected' or
                     fields.get('crs type', '').casefold() == 'compound' and bool(fields.get('projection name')))
        if not projected:
            candidates[identifier].add(None)
            continue
        valid_axes = all(fields.get(f'coordinate system axis {i} name', '').casefold() == axis and
                         fields.get(f'cs axis {i} unit name', '').casefold() in ('metre', 'meter') and
                         fields.get(f'cs axis {i} orientation', '').casefold() == orientation
                         for i, axis, orientation in ((1, 'easting', 'east'), (2, 'northing', 'north')))
        if not valid_axes:
            candidates[identifier].add(None)
            continue
        # Include the complete definition so equal numeric CRS IDs in different
        # projects cannot accidentally identify different frames as identical.
        signature = sha256(repr(sorted(fields.items())).encode()).hexdigest()
        candidates[identifier].add(signature)
    return {key: next(iter(values)) for key, values in candidates.items() if len(values) == 1 and None not in values}


def receiver_position(extensions: bytes, offset: int, crs: dict[int, str]) -> ReceiverPosition | None:
    """Use only position blocks attached directly to the trace, before measurements."""
    candidates = []
    for i in range(BLOCK_BYTES, len(extensions), BLOCK_BYTES):
        block = extensions[i:i + BLOCK_BYTES]
        kind = block[-1]
        if kind in LAYOUT['context_break_block_types']:
            break
        position_type = block[LAYOUT['position_type_byte'] - 1]
        if kind != LAYOUT['position_first_block'] or position_type not in LAYOUT['accepted_position_types']:
            continue
        for shift, expected_type in enumerate(LAYOUT['position_tuple_blocks'], 1):
            start = i + shift * BLOCK_BYTES
            part = extensions[start:start + BLOCK_BYTES]
            if len(part) != BLOCK_BYTES or part[-1] != expected_type:
                break
            x = struct.unpack('>d', _slice(part, 'coordinate_1_bytes'))[0]
            y = struct.unpack('>d', _slice(part, 'coordinate_2_bytes'))[0]
            identifier = int.from_bytes(_slice(part, 'crs_id_bytes'), 'big')
            if (identifier in crs and part[LAYOUT['validity_byte'] - 1] == LAYOUT['valid_flag'] and
                    part[LAYOUT['quality_byte'] - 1] == LAYOUT['good_quality_flag'] and
                    math.isfinite(x) and math.isfinite(y)):
                candidates.append(ReceiverPosition(x, y, identifier, crs[identifier], offset + i, position_type))
    return candidates[0] if len(candidates) == 1 else None
