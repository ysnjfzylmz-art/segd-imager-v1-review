"""Edition-specific raw preview capabilities, shared by parser and desktop UI.

This registry is an experimental support boundary, not a format-wide or vendor
certification. The separate standard-evidence draft catalog is never enabled
merely because a runtime profile uses a reviewed subset of its fields.
"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path


SCHEMA = json.loads(Path(__file__).with_name('profiles.json').read_text(encoding='utf-8'))
READER_ALGORITHM_VERSION = SCHEMA['algorithm_version']


def profile_selections() -> list[tuple[str, str]]:
    """A manual selection constrains the header; it never overrides it."""
    items=[('Otomatik · Sercel 1.0, SEG-D 2.x / 3.x','auto')]
    for revision,profile in SCHEMA['profiles'].items():
        label=('Süre profili · Rev 1.0 / 8058' if revision=='1.0' else
               f"Rev {revision} · {' / '.join(profile['sample_codes'])} · ham profil")
        items.append((label,profile['profile_id']))
    return items


def capabilities() -> list[dict]:
    """Serializable scope/evidence for local reports and future adapters."""
    result=[]
    for revision,profile in SCHEMA['profiles'].items():
        source=SCHEMA['sources'][profile['source_id']]
        optional_layout = profile.get('optional_header_layout')
        extensions = profile.get('supported_trace_extensions')
        opaque_range = (optional_layout['trace_extensions_range'] if optional_layout else
                        profile.get('opaque_trace_extensions_range'))
        if opaque_range:
            minimum, maximum = opaque_range
            extensions = range(minimum, maximum + 1)
        result.append(dict(revision=revision,profile_id=profile['profile_id'],
            sample_codes=list(profile['sample_codes']),
            sample_formats={code:deepcopy(SCHEMA['sample_formats'][code]) for code in profile['sample_codes']},
            status=profile['status'],fixture_ids=list(profile['fixture_ids']),
            evidence=SCHEMA['evidence'],
            vendor_verified=False,revision_wide_verified=False,
            explicit_selection_required=profile.get('explicit_selection_required',False),
            wrapper='raw_contiguous_demultiplexed',descriptor_bytes=profile['descriptor_bytes'],
            standard_source=deepcopy(source),field_evidence=deepcopy(profile['field_evidence']),
            decoded_fields=deepcopy(profile['decoded_fields']),
            supported_trace_extensions=list(extensions),
            algorithm_version=READER_ALGORITHM_VERSION,
            physical_calibration=False,processing_ready=False,
            unsupported=list(profile.get('unsupported', SCHEMA['unsupported']))))
        if revision == '1.0':
            variant = SCHEMA['sercel_legacy']
            result[-1]['automatic_variant'] = dict(
                profile_id=variant['profile_id'], status='experimental_synthetic_only',
                sample_codes=['8058'], trace_extensions=variant['trace_extensions'],
                fixture_ids=list(variant['fixture_ids']), source=variant['source'])
        if revision != '1.0':
            result[-1]['storage_unit_label'] = deepcopy(SCHEMA['storage_unit_label'])
        if revision.startswith('3.'):
            result[-1]['sercel_profile_identification'] = deepcopy(SCHEMA['sercel_modern'])
    return result
