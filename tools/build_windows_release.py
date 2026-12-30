"""Build a versioned portable ZIP; only package code and synthetic demo may ship."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tomllib
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from segd_imager import __version__


def sha256(path):
    result = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024*1024), b''):
            result.update(chunk)
    return result.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assemble-only', action='store_true', help='Refresh notices/manifest/ZIP after an existing build')
    parser.add_argument('--output-dir', type=Path, default=ROOT/'dist',
                        help='Write a new bundle and ZIP here without replacing historical releases')
    args = parser.parse_args()
    if sys.platform != 'win32' or platform.architecture()[0] != '64bit':
        raise SystemExit('Build requires Windows x64 Python.')
    project = tomllib.loads((ROOT/'pyproject.toml').read_text(encoding='utf-8'))
    assert project['project']['version'] == __version__
    runtime = {}
    for lock in ('requirements.lock.txt', 'requirements-build.lock.txt'):
        for line in (ROOT/lock).read_text(encoding='utf-8').splitlines():
            if '==' in line and not line.startswith('#'):
                name, expected = line.split('==')
                installed = metadata.version(name)
                if installed != expected:
                    raise RuntimeError(f'{name}: expected {expected}, installed {installed}')
                runtime[name] = installed
    name = f'SEG-D-Imager-v{__version__}-win64'
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    bundle = output/name
    build = ROOT/'build'
    build.mkdir(exist_ok=True)
    version = tuple(int(p) for p in __version__.split('.'))+(0,)
    (build/'windows-version.txt').write_text(
        "VSVersionInfo(ffi=FixedFileInfo(filevers="+repr(version)+", prodvers="+repr(version)+
        ", mask=0x3f, flags=0, OS=0x40004, fileType=0x1, subtype=0x0, date=(0, 0)), kids=["
        "StringFileInfo([StringTable('040904B0', [StringStruct('CompanyName', 'SEG-D Imager'), "
        "StringStruct('FileDescription', 'SEG-D Imager QC Viewer'), "
        f"StringStruct('FileVersion', '{__version__}'), StringStruct('ProductVersion', '{__version__}'), "
        "StringStruct('ProductName', 'SEG-D Imager'), StringStruct('OriginalFilename', 'SEG-D-Imager.exe')])]), "
        "VarFileInfo([VarStruct('Translation', [1033, 1200])])])", encoding='utf-8')
    if not args.assemble_only:
        # Never silently overwrite a release that might be running or already delivered.
        if bundle.exists():
            raise SystemExit(f'Release folder already exists: {bundle}; use a new version or explicitly relocate it first.')
        env = dict(os.environ)
        # A build host may expose Poppler/GIS/Conda DLLs on PATH. In particular
        # Qt's unversioned Windows ICU must never bind to Poppler's renamed ICU.
        for key in list(env):
            if key.upper().startswith(('PYTHON', 'QT_', 'PYSIDE', 'CONDA')):
                env.pop(key)
        windows = Path(os.environ['WINDIR'])
        env['PATH'] = os.pathsep.join([str(sys.base_prefix), str(Path(sys.executable).parent),
                                      str(windows/'System32'), str(windows)])
        subprocess.run([sys.executable, '-m', 'PyInstaller', '--noconfirm', '--clean',
                        '--distpath', str(output), '--workpath', str(build/'pyinstaller-v1'),
                        str(ROOT/'packaging/segd_imager.spec')], cwd=ROOT, env=env, check=True)
    if not (bundle/'SEG-D-Imager.exe').is_file():
        raise RuntimeError('Executable not found.')
    shutil.copy2(ROOT/'packaging/PORTABLE_KULLANIM.txt', bundle/'ONCE_BENI_OKU.txt')
    shutil.copy2(ROOT/'packaging/THIRD_PARTY_NOTICES.md', bundle/'THIRD_PARTY_NOTICES.md')
    shutil.copy2(ROOT/'docs/segd/COMPATIBILITY_MATRIX.json', bundle/'FORMAT_SUPPORT.json')
    license_root = bundle/'LICENSES'
    license_root.mkdir(exist_ok=True)
    shutil.copytree(ROOT/'packaging/licenses', license_root/'Qt', dirs_exist_ok=True)
    # Preserve wheel-supplied license texts, including nested bundled-library notices.
    for name in runtime:
        distribution = metadata.distribution(name)
        for item in distribution.files or []:
            if any(t in str(item).lower() for t in ('license', 'copying', 'notice')):
                source = Path(distribution.locate_file(item))
                if not source.is_file():
                    continue
                relative = Path(*[p for p in Path(str(item)).parts if p not in ('.', '..')])
                target = license_root/name/relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
    shutil.copy2(Path(sys.base_prefix)/'LICENSE.txt', license_root/'Python-LICENSE.txt')
    # Public release contains precisely one authored synthetic SEG-D, never local survey data.
    segd_files = list(bundle.rglob('*.segd'))
    assert len(segd_files) == 1 and segd_files[0].name == 'demo.segd', segd_files
    assert not any(p.name.casefold() in {'data', 'workspaces', 'tests', '.venv', 'fixtures'}
                   for p in bundle.rglob('*') if p.is_dir())
    manifest_path = bundle/'release-manifest.json'
    files = {str(p.relative_to(bundle)).replace('\\', '/'): sha256(p)
             for p in sorted(bundle.rglob('*')) if p.is_file() and p != manifest_path}
    manifest = dict(schema_version=1, product='SEG-D Imager QC Viewer', version=__version__,
        build_utc=datetime.now(timezone.utc).isoformat(), target='Windows x64',
        python=platform.python_version(), dependencies=runtime, bundle_type='onedir_portable',
        stack_available=False, field_data_included=False,
        format_support='narrow experimental reader profiles; see FORMAT_SUPPORT.json', files_sha256=files)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    archive = output/(bundle.name+'.zip')
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as zip_file:
        for path in sorted(bundle.rglob('*')):
            if path.is_file():
                zip_file.write(path, path.relative_to(bundle.parent))
    checksum = sha256(archive)
    archive.with_suffix('.zip.sha256').write_text(checksum+'  '+archive.name+'\n', encoding='ascii')
    print(json.dumps(dict(bundle=str(bundle), zip=str(archive), zip_bytes=archive.stat().st_size,
                          sha256=checksum, file_count=len(files)+1), indent=2))


if __name__ == '__main__':
    main()
