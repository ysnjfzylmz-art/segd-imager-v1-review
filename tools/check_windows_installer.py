"""Install, reopen and remove an Inno Setup release on the local Windows QA host."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import winreg


APP_KEY = r'Software\Microsoft\Windows\CurrentVersion\Uninstall\{F90CACF6-A406-4FDC-91D6-319A38925C27}_is1'
APP_EXE = 'SEG-D-Imager.exe'
SILENT = ('/VERYSILENT', '/SUPPRESSMSGBOXES', '/NORESTART')


def sha256(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def checked(condition, message):
    if not condition:
        raise RuntimeError(message)


def installations() -> set[tuple[str, Path | None, str]]:
    registered = set()
    for name, hive in (('HKCU', winreg.HKEY_CURRENT_USER), ('HKLM', winreg.HKEY_LOCAL_MACHINE)):
        for view in (winreg.KEY_WOW64_64KEY, winreg.KEY_WOW64_32KEY):
            try:
                key = winreg.OpenKey(hive, APP_KEY, access=winreg.KEY_READ | view)
            except FileNotFoundError:
                continue
            with key:
                try:
                    folder = Path(winreg.QueryValueEx(key, 'InstallLocation')[0]).resolve()
                    version = winreg.QueryValueEx(key, 'DisplayVersion')[0]
                except FileNotFoundError:
                    folder, version = None, ''
                registered.add((name, folder, version))
    return registered


def execute(command, *, cwd, timeout, env=None, log=None):
    completed = subprocess.run(command, cwd=cwd, env=env, timeout=timeout)
    if completed.returncode:
        details = ''
        if log and log.is_file():
            tail = log.read_text(encoding='utf-8-sig', errors='replace').splitlines()[-12:]
            details = '\n' + '\n'.join(tail)
        raise RuntimeError(f'{Path(command[0]).name}: exit {completed.returncode}{details}')


def verify_payload(install: Path) -> dict:
    manifest_path = install / 'release-manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    checked(manifest['bundle_type'] == 'onedir_portable', 'Unexpected runtime payload layout.')
    checked(manifest['field_data_included'] is False, 'Field data is marked as included.')
    checked((install / APP_EXE).is_file(), 'The runtime executable is missing.')
    checked((install / '_internal').is_dir(), 'Runtime DLLs are missing.')
    checked((install / 'THIRD_PARTY_NOTICES.md').is_file(), 'Third-party notices are missing.')
    checked((install / 'LICENSES').is_dir(), 'Third-party licences are missing.')
    for relative, expected in manifest['files_sha256'].items():
        file = (install / relative).resolve()
        checked(file.is_relative_to(install) and file.is_file(), f'Invalid payload member: {relative}')
        checked(sha256(file) == expected, f'Installed payload hash mismatch: {relative}')
    return manifest


def run_gui_cases(install: Path, work: Path, runtime_version: str, sources: list[Path]) -> list[dict]:
    exe = install / APP_EXE
    blocked = ('PYTHON', 'VIRTUAL_ENV', 'QT_', 'PYSIDE', 'CONDA')
    env = {key: value for key, value in os.environ.items() if not key.upper().startswith(blocked)}
    env['PATH'] = str(Path(os.environ['WINDIR']) / 'System32')
    env['QT_QPA_PLATFORM'] = 'windows'
    env['LOCALAPPDATA'] = str(work / 'Uygulama verisi')
    env['PYTHONDONTWRITEBYTECODE'] = '1'

    cases = [('demo', None, None)]
    for number, source in enumerate(sources, 1):
        case_name = f'field_{number:02d}'
        folder = work / 'Girdi verileri' / case_name
        folder.mkdir(parents=True)
        copy = folder / source.name
        expected = sha256(source)
        shutil.copy2(source, copy)
        cases.append((case_name, copy, (source, expected)))

    results = []
    for name, sample, original in cases:
        report_path = work / 'Kabul sonuçları' / name / 'acceptance.json'
        command = [str(exe), '--validate-installation', str(report_path)]
        if sample is not None:
            command.append(str(sample))
        try:
            execute(command, cwd=work, env=env, timeout=240)
        except RuntimeError as error:
            if report_path.is_file():
                report = json.loads(report_path.read_text(encoding='utf-8'))
                raise RuntimeError(f'{name}: {report.get("error", error)}') from error
            raise
        report = json.loads(report_path.read_text(encoding='utf-8'))
        checked(report['success'] and report['frozen'] and report['qt_platform'] == 'windows',
                f'{name}: packaged native Qt validation failed.')
        checked(report['application_version'] == runtime_version, f'{name}: runtime version mismatch.')
        checked(Path(report['executable']).resolve() == exe, f'{name}: external executable was used.')
        checked('source_sha256_unchanged' in report['checks'], f'{name}: input integrity was not checked.')
        if original is not None:
            source, expected = original
            checked(sha256(source) == expected and sha256(sample) == expected,
                    f'{name}: original or copied input hash changed.')
        results.append(dict(case=name, successful_checks=len(report['checks']), record=report['record']))
    return results


def uninstall(install: Path, work: Path):
    entries = installations()
    checked(all(scope == 'HKCU' and folder == install for scope, folder, _ in entries),
            'An unrelated application registration was found. Manual review is needed.')
    candidates = tuple(install.glob('unins???.exe'))
    checked(len(candidates) == 1, 'Expected one uninstaller in the isolated installation.')
    executable = candidates[0].resolve()
    checked(executable.parent == install, 'Uninstaller path points outside the isolated installation.')
    log = work / 'kaldırma.log'
    execute([str(executable), *SILENT, f'/LOG={log}'], cwd=work, timeout=180, log=log)
    deadline = time.monotonic() + 15
    while installations() or executable.exists():
        if time.monotonic() >= deadline:
            raise RuntimeError('Uninstall did not finish clearing its registration and executable.')
        time.sleep(.1)
    checked(not (install / APP_EXE).exists() and not (install / '_internal').exists(),
            'Package-owned runtime files remain after uninstall.')


def accept(setup: Path, version: str, sources: list[Path]) -> dict:
    checked(not installations(), 'An existing SEG-D Imager installation is registered for this AppId. '
            'Use another Windows user or an isolated Windows VM for the acceptance.')
    temporary = TemporaryDirectory(prefix='SEG-D Imager kurulum sınaması ', delete=False)
    with temporary as directory:
        work = Path(directory).resolve()
        install = work / 'Kurulum'
        log = work / 'kurulum.log'
        command = [str(setup), *SILENT, '/SP-', '/NOCLOSEAPPLICATIONS', '/NORESTARTAPPLICATIONS',
                   '/NOICONS', '/TASKS=', f'/DIR={install}']
        registration = {('HKCU', install, version)}
        marker = install / 'kullanıcı-dosyası.txt'
        marker_content = 'Kurucunun sahip olmadığı geçici kullanıcı dosyası.'.encode('utf-8')
        try:
            try:
                execute([*command, f'/LOG={log}'], cwd=work, timeout=240, log=log)
                checked(installations() == registration, 'Unexpected installation scope, location or version.')
                manifest = verify_payload(install)
                marker.write_bytes(marker_content)
                cases = run_gui_cases(install, work, manifest['version'], sources)
                repair_log = work / 'yeniden-kurulum.log'
                execute([*command, f'/LOG={repair_log}'], cwd=work, timeout=240, log=repair_log)
                checked(installations() == registration, 'Reinstall did not reuse the same registration.')
                checked(verify_payload(install) == manifest, 'Reinstall changed the package manifest.')
                checked(marker.read_bytes() == marker_content, 'Reinstall changed the user marker.')
            finally:
                if installations() or any(install.glob('unins???.exe')):
                    uninstall(install, work)
            checked(marker.read_bytes() == marker_content, 'Uninstall changed the user marker.')
            return dict(success=True, installer_version=version, viewer_version=manifest['version'],
                        setup_sha256=sha256(setup), installed_manifest_entries=len(manifest['files_sha256']),
                        cases=cases, current_user_registry=True, same_version_reinstall_verified=True,
                        user_marker_preserved=True, setup_and_uninstall_verified=True,
                        second_physical_computer_tested=False)
        finally:
            if installations():
                print(f'Installation evidence retained for manual recovery: {work}', file=sys.stderr)
            else:
                temporary.cleanup()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('setup', type=Path, help='Trusted SEG-D Imager Setup.exe built from the project')
    parser.add_argument('--version', default='1.0.0', help='Expected Windows installer version')
    parser.add_argument('--source', action='append', type=Path, default=[], help='Optional field file (repeatable)')
    parser.add_argument('--output', type=Path, help='Write the JSON summary to a new file')
    args = parser.parse_args()
    if sys.platform != 'win32' or not re.fullmatch(r'\d+\.\d+\.\d+', args.version):
        parser.error('The Windows smoke test needs a three-part installer version and a Windows host.')
    setup = args.setup.resolve(strict=True)
    sources = [source.resolve(strict=True) for source in args.source]
    if not setup.is_file() or setup.suffix.casefold() != '.exe' or not all(source.is_file() for source in sources):
        parser.error('Use an existing Setup.exe and existing field files.')
    if args.output and (args.output.suffix.casefold() != '.json' or args.output.exists()):
        parser.error('The optional output must be a new .json file.')
    summary = json.dumps(accept(setup, args.version, sources), ensure_ascii=False, indent=2) + '\n'
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x', encoding='utf-8') as stream:
            stream.write(summary)
    print(summary, end='')


if __name__ == '__main__':
    main()
