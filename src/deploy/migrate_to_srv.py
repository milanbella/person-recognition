"""One-time, explicitly invoked shop migration. Run as root with services stopped."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import time

ROOT = Path('/srv/system-files/person-recognition')
MAPPING = {
    '/home/ovie1/person-recognition': ROOT / 'app',
    '/home/ovie1/person-recognition-training': ROOT / 'training',
    '/var/lib/person-recognition': ROOT / 'state',
    '/etc/person-recognition-live': ROOT / 'service-config',
}
SERVICES = ['person-recognition-live', 'person-recognition-model-training',
            'person-recognition-drop-frames-test']


def run(*args: str) -> str:
    return subprocess.check_output(args, text=True).strip()


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def db_snapshot(path: Path) -> dict:
    with sqlite3.connect(path) as db:
        result = db.execute('PRAGMA wal_checkpoint(TRUNCATE)').fetchone()
        if result[0] != 0:
            raise RuntimeError(f'Busy database: {path}')
        assert db.execute('PRAGMA integrity_check').fetchall() == [('ok',)], path
        tables = [r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        return {name: db.execute('SELECT count(*) FROM "' + name.replace('"', '""') + '"').fetchone()[0]
                for name in tables}


def main() -> None:
    assert os.geteuid() == 0, 'Root required'
    assert not ROOT.exists(), 'Destination already exists; inspect instead of rerunning'
    for service in SERVICES:
        assert run('systemctl', 'show', service + '.service', '--property=MainPID', '--value') == '0', service
    for old, new in MAPPING.items():
        p = Path(old)
        assert p.is_dir() and not p.is_symlink(), old
        assert p.stat().st_dev == ROOT.parent.stat().st_dev, 'Requires same filesystem'
        assert not new.exists(), new
    assert shutil.disk_usage('/srv').free > 40 * 1024**3, 'Insufficient backup headroom'
    stamp = time.strftime('%Y%m%d-%H%M%S')
    backup = Path('/srv/system-files/backups') / ('person-recognition-pre-srv-' + stamp)
    backup.mkdir(mode=0o700)
    databases = [Path('/var/lib/person-recognition/shop_state.sqlite'),
                 Path('/var/lib/person-recognition/model-training/model_training.sqlite'),
                 Path('/home/ovie1/person-recognition/src/state/shop_state.sqlite')]
    before = {str(p): db_snapshot(p) for p in databases if p.exists()}
    manifest = {'createdAt': stamp, 'mapping': {k: str(v) for k, v in MAPPING.items()},
                'databases': before, 'hashes': {}, 'hardlinks': {}}
    for folder in ['models', 'src/plane_calibrations', 'src/shelf_calibrations']:
        for path in (Path('/home/ovie1/person-recognition') / folder).rglob('*'):
            if path.is_file():
                manifest['hashes'][str(path)] = sha(path)
    # Record a sample of shared image inodes to verify a move did not duplicate them.
    for path in Path('/var/lib/person-recognition/model-training/captures').rglob('*.jpg'):
        stat = path.stat()
        if stat.st_nlink > 1:
            manifest['hardlinks'][str(path)] = [stat.st_ino, stat.st_nlink]
        if len(manifest['hardlinks']) >= 20:
            break
    (backup / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    print('Creating stopped-state archive:', backup, flush=True)
    archive = backup / 'before.tar'
    subprocess.run(['tar', '--acls', '--xattrs', '--numeric-owner', '-cpf', str(archive), '-C', '/',
                    *[p.lstrip('/') for p in MAPPING]], check=True)
    os.chmod(archive, 0o600)
    # Compare contents against the stopped source before changing any paths.
    subprocess.run(['tar', '--acls', '--xattrs', '-dpf', str(archive), '-C', '/'], check=True)
    (backup / 'before.tar.sha256').write_text(sha(archive) + '  before.tar\n')
    print('Archive verified; moving directories', flush=True)
    ROOT.mkdir(mode=0o755)
    recovery = ROOT / 'recovery'
    recovery.mkdir(mode=0o700)
    shutil.copy2(backup / 'manifest.json', recovery / 'migration-manifest.json')
    (recovery / 'backup-path.txt').write_text(str(backup) + '\n')
    for old, new in MAPPING.items():
        Path(old).rename(new)
        Path(old).symlink_to(new, target_is_directory=True)
        print('Moved:', old, '->', new, flush=True)
    for service in SERVICES:
        path = ROOT / 'service-config' / (service + '.service')
        original = path.read_text()
        content = original
        for old, new in sorted(MAPPING.items(), key=lambda item: len(item[0]), reverse=True):
            content = content.replace(old, str(new))
        content = '\n'.join(line for line in content.splitlines()
                            if line.strip() != 'StateDirectory=person-recognition') + '\n'
        path.write_text(content)
        link = Path('/etc/systemd/system') / path.name
        assert link.is_symlink(), f'Unexpected non-link unit: {link}'
        link.unlink()
        link.symlink_to(path)
    subprocess.run(['systemctl', 'daemon-reload'], check=True)
    for path, counts in before.items():
        assert db_snapshot(Path(path)) == counts, f'Database counts changed: {path}'
    for path, digest in manifest['hashes'].items():
        assert sha(Path(path)) == digest, f'File changed: {path}'
    for path, expected in manifest['hardlinks'].items():
        stat = Path(path).stat()
        assert [stat.st_ino, stat.st_nlink] == expected, f'Hard link changed: {path}'
    (recovery / 'migration-complete.txt').write_text('Storage and unit cutover complete; health verification required.\n')
    print('MOVE VERIFIED. Services remain stopped. Backup:', backup, flush=True)


if __name__ == '__main__':
    main()
