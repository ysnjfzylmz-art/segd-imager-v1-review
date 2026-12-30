"""Rebuild explicitly synthetic fixtures and their auditable SHA-256 manifest."""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tests.fixture_factory import REV3_CODEC_WORDS, duration_record, record, rev3_codec_record, rev3_optional_record, sensor_qc_record
import numpy as np


def build():
    folder = ROOT/'fixtures'/'synthetic'
    folder.mkdir(exist_ok=True)
    fixtures = []
    plans = [('SYN-20-MULTI', '2.0', '8058', 'shot_2_0_multi.segd'),
             ('SYN-21-MULTI', '2.1', '8058', 'shot_2_1_multi.segd'),
             ('SYN-30-BE', '3.0', '8058', 'shot_3_0_be.segd'),
             ('SYN-31-BE', '3.1', '8058', 'shot_3_1_be.segd'),
             ('SYN-31-LE', '3.1', '9058', 'shot_3_1_le.segd')]
    for identity, revision, codec, filename in plans:
        records = []
        for ffid in range(1001, 1004):
            # A moving analytic wavelet is only a visual interaction fixture.
            t = np.arange(1200)*.002
            wave = np.zeros_like(t)
            for arrival, amplitude in ((.38, 1.), (.91, -.65), (1.45, .45)):
                a = np.pi*18*(t-arrival-(ffid-1001)*.035)
                wave += amplitude*(1-2*a*a)*np.exp(-a*a)
            records.append(record(revision, codec, ffid, channels=36, values=tuple(wave)))
        raw = b''.join(records)
        path = folder/filename
        path.write_bytes(raw)
        profile = f'experimental-{revision}-'+('ieee32-raw' if revision == '3.1' else '8058-raw')
        fixtures.append(dict(fixture_id=identity, kind='synthetic_bytes', local_source=path.relative_to(ROOT).as_posix(),
            sha256=hashlib.sha256(raw).hexdigest(), rights='Locally generated analytic synthetic; no field data.',
            profile_id=profile,
            source_sections=[{
                '2.0': 'R3 December 1996 7.1-7.6 / 8.1-8.7; GH2 bytes 20-32 undefined',
                '2.1': 'R2 7.1-7.6 / 8.1-8.7',
                '3.0': 'R6 7.1-7.3,7.15-7.17 / 8.1-8.3,8.16-8.18',
                '3.1': 'R1 7.1-7.3,7.15-7.17 / 8.1-8.3,8.16-8.18',
            }[revision]],
            expected={'records': 3, 'ffids': [1001, 1002, 1003], 'traces_per_record': 36, 'samples_per_trace': 1200, 'dt_seconds': .002},
            expected_origin='Literal independent builder tests/fixture_factory.py; analytic waveform, not recorder evidence.',
            test_ids=['test_manifest_fixtures', 'test_literal_samples_all_profiles']))
        if identity == 'SYN-31-BE':
            resources = ROOT/'src/segd_imager/resources'
            resources.mkdir(exist_ok=True)
            (resources/'demo.segd').write_bytes(raw)
            (resources/'manifest.json').write_text(json.dumps({'fixtures': [dict(fixtures[-1], local_source='demo.segd')]},
                ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    t = np.arange(1200)*.001
    a = np.pi*20*(t-.25)
    raw = duration_record(ffid=1001, channels=36, values=tuple((1-2*a*a)*np.exp(-a*a)))
    path = folder/'shot_1_0_duration.sgd'
    path.write_bytes(raw)
    fixtures.append(dict(fixture_id='SYN-10-DURATION',kind='synthetic_bytes',local_source=path.relative_to(ROOT).as_posix(),
        sha256=hashlib.sha256(raw).hexdigest(),rights='Locally generated synthetic, no field data.',profile_id='rev1-duration-8058',
        source_sections=['R5 1994 pp6-13,17-22; DURATION-01 explicit exclusive endpoint policy; OBS-01 exact 01 00'],
        expected={'records':1,'ffids':[1001],'traces_per_record':36,'samples_per_trace':1200,'dt_seconds':.001,'t0_seconds':139/256000},
        expected_origin='Independent literal builder tests/fixture_factory.py duration_record; reference vector tests/test_rev1.py.',
        test_ids=['test_manifest_fixtures','test_known_samples_zero_extensions_and_skew_once']))
    raw = rev3_optional_record(expanded=True)
    path = folder/'shot_3_0_optional.segd'
    path.write_bytes(raw)
    fixtures.append(dict(fixture_id='SYN-30-OPTIONAL', kind='synthetic_bytes', local_source=path.relative_to(ROOT).as_posix(),
        sha256=hashlib.sha256(raw).hexdigest(), rights='Locally generated literal bytes; no field data.',
        profile_id='experimental-3.0-8058-raw', source_sections=['R6 3.1, 5.1-5.4, 8.1-8.3, 8.15-8.20'],
        expected={'records': 1, 'ffids': [120345], 'traces_per_record': 2, 'samples_per_trace': 6, 'dt_seconds': .002,
                  'header_bytes': 960, 'trace_data_offsets': [1108, 1280], 'trace_t0_seconds': [-.000375, .001125]},
        expected_origin='Independent literal builder tests/fixture_factory.py rev3_optional_record; timing and sample assertions in tests/test_rev3_extensions.py.',
        test_ids=['test_manifest_fixtures', 'test_timestamped_extensions_with_direct_and_expanded_general_counts']))
    raw = rev3_optional_record(revision='3.1', expanded=True)
    path = folder/'shot_3_1_optional.segd'
    path.write_bytes(raw)
    fixtures.append(dict(fixtures[-1], fixture_id='SYN-31-OPTIONAL', local_source=path.relative_to(ROOT).as_posix(),
                         sha256=hashlib.sha256(raw).hexdigest(), profile_id='experimental-3.1-ieee32-raw',
                         source_sections=['R1 3.1, 5.1-5.4, 8.1-8.3, 8.16-8.20'],
                         test_ids=['test_manifest_fixtures', 'test_revision_31_timestamp_and_optional_headers_are_automatic']))
    for revision, tag, profile, reference in (('3.0', '30', '8058', 'R6'), ('3.1', '31', 'ieee32', 'R1')):
        codes = [code for code in REV3_CODEC_WORDS if code.startswith('8') or revision == '3.1']
        raw = b''.join(rev3_codec_record(revision, code) for code in codes)
        path = folder/f'shot_3_{revision[-1]}_codecs.segd'
        path.write_bytes(raw)
        fixtures.append(dict(fixture_id=f'SYN-{tag}-CODECS', kind='synthetic_bytes',
            local_source=path.relative_to(ROOT).as_posix(), sha256=hashlib.sha256(raw).hexdigest(),
            rights='Locally generated literal bytes; no field data.', profile_id=f'experimental-{revision}-{profile}-raw',
            source_sections=[f'{reference} 6.1 and 8.1'],
            expected={'records':len(codes), 'ffids':[1]*len(codes), 'traces_per_record':1,
                      'samples_per_trace':4, 'dt_seconds':.002},
            expected_origin='Literal sample words and independent numeric expectations in tests/fixture_factory.py.',
            test_ids=['test_manifest_fixtures', 'test_standard_rev3_codecs_keep_exact_word_values_and_record_boundaries']))
        raw = sensor_qc_record(revision)
        path = folder/f'shot_3_{revision[-1]}_sensor_qc.segd'
        path.write_bytes(raw)
        fixtures.append(dict(fixture_id=f'SYN-{tag}-SENSOR-QC', kind='synthetic_bytes',
            local_source=path.relative_to(ROOT).as_posix(), sha256=hashlib.sha256(raw).hexdigest(),
            rights='Locally generated literal bytes; no field data.', profile_id=f'experimental-{revision}-{profile}-raw',
            source_sections=[f'{reference} 8.17-8.19'],
            expected={'records':1, 'ffids':[1], 'traces_per_record':5,
                      'samples_per_trace':6, 'dt_seconds':.002},
            expected_origin='Literal sensor result blocks in tests/fixture_factory.py.',
            test_ids=['test_manifest_fixtures', 'test_standard_result_and_exact_header_bytes']))
    (ROOT/'fixtures'/'manifest.json').write_text(json.dumps({'schema_version': 1,
        'first_reader_profile': 'experimental-2.1-8058-raw', 'fixtures': fixtures}, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(f'{len(fixtures)} synthetic fixtures generated; no real data.')


if __name__ == '__main__':
    build()
