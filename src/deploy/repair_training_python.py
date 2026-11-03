"""Rebuild the shop training venv using its existing Python 3.12 packages."""
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess


def main():
    root = Path('/srv/system-files/person-recognition/training')
    interpreters = list((root / 'python').glob('cpython-3.12.*-linux-x86_64-gnu/bin/python3.12'))
    if len(interpreters) != 1:
        raise RuntimeError('Expected exactly one managed Python 3.12 interpreter')
    venv = root / '.venv'
    if not (venv / 'lib/python3.12/site-packages/torch').is_dir():
        raise RuntimeError('Original training packages are missing')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    backup = root / ('.venv.before-python-repair-' + stamp)
    venv.rename(backup)
    print('Preserved old environment:', backup, flush=True)
    subprocess.run([str(interpreters[0]), '-m', 'venv', '--without-pip', str(venv)], check=True)
    shutil.copytree(backup / 'lib/python3.12/site-packages',
                    venv / 'lib/python3.12/site-packages', symlinks=True, dirs_exist_ok=True)
    for source in (backup / 'bin').iterdir():
        if source.name.startswith(('python', 'activate')) or source.name == 'Activate.ps1':
            continue
        if source.is_file():
            shutil.copy2(source, venv / 'bin' / source.name)
    report = {'backup': str(backup), 'interpreter': str(interpreters[0]),
              'environment': str(venv), 'reusedOriginalPackages': True}
    (root / 'python-repair.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
