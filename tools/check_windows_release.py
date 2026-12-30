"""Extract the shipped ZIP into a Unicode temp path, clear dev paths, run frozen acceptance."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
sys.path.insert(0, str(ROOT))
from segd_imager import __version__
from tests.fixture_factory import record


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, help='Optional read-only field file; never added to the archive')
    parser.add_argument('--output-dir', type=Path, default=ROOT/'dist', help='Directory containing the release ZIP')
    parser.add_argument('--evidence-dir', type=Path, help='Write acceptance results to this directory')
    args = parser.parse_args()
    name = f'SEG-D-Imager-v{__version__}-win64'
    archive = args.output_dir.resolve()/(name+'.zip')
    expected = archive.with_suffix('.zip.sha256').read_text(encoding='ascii').split()[0]
    assert digest(archive) == expected
    evidence = args.evidence_dir or ROOT/'workspaces'/'windows-release'/f'v{__version__}'
    evidence.mkdir(parents=True, exist_ok=True)
    summary = dict(version=__version__, archive_sha256=expected, archive_verified=True,
                   second_physical_computer_tested=False, cases=[])
    # The installation is outside both project and virtual environment. The
    # machine is still the development host; this is not a clean-OS/VM claim.
    with tempfile.TemporaryDirectory(prefix=f'SEG-D v{__version__} Türkçe çalışma ') as folder:
        root = Path(folder)
        with zipfile.ZipFile(archive) as bundle:
            bundle.extractall(root)
        install = root/name
        manifest = json.loads((install/'release-manifest.json').read_text(encoding='utf-8'))
        assert manifest['version'] == __version__
        for relative, expected_file in manifest['files_sha256'].items():
            assert digest(install/relative) == expected_file, relative
        exe = install/'SEG-D-Imager.exe'
        env = dict(os.environ)
        for key in list(env):
            if key.upper().startswith(('PYTHON', 'VIRTUAL_ENV', 'QT_', 'PYSIDE', 'CONDA')):
                env.pop(key)
        env['PATH'] = str(Path(os.environ['WINDIR'])/'System32')
        env['QT_QPA_PLATFORM'] = 'windows'
        cases = [('synthetic', [])]
        wide_file = root/'2400 iz sentetik Rev 3.1.segd'
        wide_file.write_bytes(record('3.1', '9058', channels=2400, values=(0., 1., -2.)*1000))
        wide_digest = digest(wide_file)
        cases.append(('wide_rev31', [str(wide_file)]))
        if args.source:
            source = args.source.resolve()
            before = digest(source)
            data = root/'Kullanıcı verileri'
            data.mkdir()
            copied = data/source.name
            shutil.copy2(source, copied)
            cases.append(('real_307', [str(copied)]))
        for label, files in cases:
            results = root/('Sonuçlar '+label)
            results.mkdir()
            report_path = results/'acceptance.json'
            command = [str(exe), '--validate-installation', str(report_path), *files]
            completed = subprocess.run(command, cwd=root, env=env, timeout=240)
            assert report_path.is_file(), f'{label}: missing report, exit={completed.returncode}'
            report = json.loads(report_path.read_text(encoding='utf-8'))
            destination = evidence/label
            shutil.copytree(results, destination, dirs_exist_ok=True)
            assert completed.returncode == 0 and report['success'], report.get('error', report)
            assert report['frozen'] and report['qt_platform'] == 'windows'
            assert report['application_version'] == __version__
            if label == 'real_307':
                assert digest(Path(files[0])) == before
                assert digest(source) == before
                assert report['record']['loaded_traces'] == 680
                assert report['record']['samples_per_trace'] == [3000]
                assert report['sensor_qc']['recorder_counts'] == {'pass': 518, 'fail': 162}
                assert report['sensor_qc']['header_metrics'] == 680
            if label == 'wide_rev31':
                assert digest(wide_file) == wide_digest
                assert report['record']['revision'] == '3.1'
                assert report['record']['format_code'] == '9058'
                assert report['record']['loaded_traces'] == 2400
                assert report['record']['samples_per_trace'] == [3000]
            summary['cases'].append(dict(case=label, success=True, exit_code=completed.returncode,
                record=report['record'], checks=len(report['checks']), sensor_qc=report['sensor_qc'],
                frozen=True, source_unchanged=True))
        installed_files = {str(p.relative_to(install)).replace('\\', '/')
                           for p in install.rglob('*') if p.is_file()}
        assert installed_files == set(manifest['files_sha256']) | {'release-manifest.json'}
        for relative, expected_file in manifest['files_sha256'].items():
            assert digest(install/relative) == expected_file, f'Installation changed: {relative}'
        summary['installation_unchanged_after_tests'] = True
    summary['success'] = True
    (evidence/'PACKAGED_ACCEPTANCE.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
