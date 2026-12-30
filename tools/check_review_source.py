"""Check the exact Git index against a source-only review policy and synthetic generator."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
TEXT_PATHS = {
    '.gitattributes', '.gitignore', 'README.md', 'pyproject.toml',
    'requirements.lock.txt', 'requirements-build.lock.txt',
    'docs/implementation/gain/acceptance_vectors.json', 'docs/segd/COMPATIBILITY_MATRIX.json',
    'fixtures/manifest.json', 'fixtures/manifest.schema.json', 'fixtures/README.md',
    'src/segd_imager/resources/manifest.json', 'packaging/PORTABLE_KULLANIM.txt',
    'packaging/SETUP_KULLANIM.txt', 'packaging/THIRD_PARTY_NOTICES.md',
    'packaging/licenses/GPL-3.0-only.txt', 'packaging/licenses/LGPL-3.0-only.txt',
    'packaging/segd_imager.spec', 'packaging/segd_imager_installer.iss', 'packaging/windows_entry.py',
}
CODE_PATH = re.compile(r'(?:src/segd_imager/(?:[a-z0-9_]+/)*[a-z0-9_]+\.(?:py|json)|(?:tests|tools)/[a-z0-9_]+\.py)')
# Generic markers only. Do not embed any private identifiers in this check.
SENSITIVE = re.compile(
    r'(?i)(?:[A-Z]:[/\\]Users[/\\]|/(?:Users|home)/[^/\s]+/|data[/\\]local[/\\]|'
    r'-----BEGIN (?:[A-Z ]+ )?PRIVATE KEY-----|gh[pousr]_[A-Za-z0-9]{30,}|'
    r'"(?:trial_[a-z_]+|local_trial_evidence|wide_mixed_channel_trial|field_trial)"\s*:|'
    r'FFID\s+\d{3,}|\b\d{6,}[_-]\S+\.(?:segd|sgd)\b)'
)


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT)


def index_paths():
    entries = {}
    for entry in git('ls-files', '--stage', '-z').rstrip(b'\0').split(b'\0'):
        meta, name = entry.split(b'\t', 1)
        mode, oid, stage = meta.split()
        if stage != b'0' or mode not in (b'100644', b'100755'):
            raise ValueError('Only regular files in a resolved index are permitted')
        entries[name.decode()] = oid.decode()
    return entries


def synthetic_files():
    # Use a fresh output root. Never regenerate the files under review in place.
    sys.path.insert(0, str(ROOT))
    from tools import build_synthetic_fixtures as builder
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / 'fixtures').mkdir()
        (root / 'src/segd_imager').mkdir(parents=True)
        original = builder.ROOT
        try:
            builder.ROOT = root
            builder.build()
        finally:
            builder.ROOT = original
        return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob('*') if p.is_file()}


def main():
    entries = index_paths()
    for dep in ('tools/build_synthetic_fixtures.py', 'tests/fixture_factory.py', 'tests/__init__.py'):
        if git('diff', '--name-only', '--', dep) or dep not in entries:
            raise ValueError('Review the working copy of the synthetic builder before checking the index')
    generated = synthetic_files()
    binaries = {p for p in generated if p.endswith(('.segd', '.sgd'))}
    if len(binaries) != 13 or not (TEXT_PATHS | set(generated)) <= entries.keys():
        raise ValueError('Required files or synthetic inventory missing')
    verified = set()
    for manifest, prefix in (('fixtures/manifest.json', ''), ('src/segd_imager/resources/manifest.json',
                                                             'src/segd_imager/resources/')):
        for item in json.loads(generated[manifest])['fixtures']:
            name = prefix + item['local_source']
            if (name not in binaries or item['kind'] != 'synthetic_bytes'
                    or not item['fixture_id'].startswith('SYN-')
                    or hashlib.sha256(generated[name]).hexdigest() != item['sha256']):
                raise ValueError('Synthetic manifest or digest mismatch')
            verified.add(name)
    if binaries != verified:
        raise ValueError('Synthetic file missing from a manifest')
    for name, oid in entries.items():
        if name not in TEXT_PATHS and name not in binaries and not CODE_PATH.fullmatch(name):
            raise ValueError('Unexpected file in Git index. Review the staged file list.')
        if int(git('cat-file', '-s', oid)) > 2 * 1024 * 1024:
            raise ValueError('Oversized source or fixture')
        raw = git('cat-file', 'blob', oid)
        if name in binaries:
            if raw != generated[name]:
                raise ValueError('A binary is not identical to the generated synthetic fixture')
            continue
        text = raw.decode('utf-8')
        if name in generated and json.loads(text) != json.loads(generated[name]):
            raise ValueError('Synthetic manifest differs from the generator')
        if '\0' in text or SENSITIVE.search(text):
            raise ValueError(f'Review text for local or private metadata in {name}')
    print(f'Checked {len(entries)} staged paths and {len(verified)} synthetic binary files.')
    print('Review the staged diff manually before publishing.')


if __name__ == '__main__':
    main()
