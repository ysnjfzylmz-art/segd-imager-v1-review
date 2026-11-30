# Build on Windows x64 with the locked runtime and build dependencies.
from pathlib import Path
import os
import sys
from PyInstaller.utils.hooks import collect_data_files

root = Path(SPECPATH).parent
sys.path.insert(0, str(root/'src'))
from segd_imager import __version__
datas = collect_data_files('segd_imager', excludes=['**/__pycache__/**'])
a = Analysis([str(root/'packaging/windows_entry.py')],
    pathex=[str(root/'src')], binaries=[], datas=datas, hiddenimports=[],
    hookspath=[], runtime_hooks=[],
    excludes=['segd_imager.ui.stacktools', 'segd_imager.stack', 'segd_imager.geometry',
              'tkinter', 'matplotlib', 'pytest', 'IPython', 'tests'],
    noarchive=False)
# Reject accidental dependency capture from the Codex/GIS/Conda/tooling host.
allowed = [Path(sys.base_prefix).resolve(), Path(sys.prefix).resolve(),
           Path(os.environ['WINDIR']).resolve(), root.resolve()]
for destination, source, kind in a.binaries:
    if not any(Path(source).resolve().is_relative_to(folder) for folder in allowed):
        raise RuntimeError(f'External build-host dependency: {destination}: {source}')
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name='SEG-D-Imager',
    debug=False, bootloader_ignore_signals=False, strip=False, upx=False,
    console=False, disable_windowed_traceback=False,
    version=str(root/'build/windows-version.txt'), uac_admin=False)
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False,
    name=f'SEG-D-Imager-v{__version__}-win64')
