"""One-time account/runtime cutover; preserves old environments and unit backups."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import pwd
import shutil
import sqlite3
import subprocess

ROOT = Path('/srv/system-files/person-recognition')


def main():
    assert os.geteuid() == 0
    account = pwd.getpwnam('ovie')
    for unit in ['person-recognition-live', 'person-recognition-model-training']:
        assert subprocess.check_output(['systemctl', 'show', unit + '.service', '--property=MainPID', '--value'], text=True).strip() == '0'
    target = ROOT / 'training/.venv-py314'
    assert (target / 'bin/python').is_file()
    assert (ROOT / 'training/.venv').is_dir() and not (ROOT / 'training/.venv').is_symlink()
    backup = ROOT / 'recovery' / ('before-unify-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    backup.mkdir(mode=0o700)
    for unit in ['person-recognition-live', 'person-recognition-model-training', 'person-recognition-drop-frames-test']:
        path = ROOT / 'service-config' / (unit + '.service')
        shutil.copy2(path, backup / path.name)
    (backup / 'home-ovie1.acl').write_text(subprocess.check_output(['getfacl', '-p', '/home/ovie1'], text=True))
    for name, relative in [('shop_state.sqlite', 'state/shop_state.sqlite'),
                           ('model_training.sqlite', 'state/model-training/model_training.sqlite')]:
        with sqlite3.connect(ROOT / relative) as source, sqlite3.connect(backup / name) as destination:
            source.backup(destination)
            assert destination.execute('PRAGMA integrity_check').fetchall() == [('ok',)]
    previous = ROOT / 'training/.venv-py312-retired-20261030'
    assert not previous.exists()
    (ROOT / 'training/.venv').rename(previous)
    (ROOT / 'training/.venv').symlink_to('.venv-py314', target_is_directory=True)
    for folder in ['app', 'state', 'training']:
        base = ROOT / folder
        os.chown(base, account.pw_uid, account.pw_gid)
        for directory, dirs, files in os.walk(base, followlinks=False):
            for name in dirs + files:
                os.chown(Path(directory) / name, account.pw_uid, account.pw_gid, follow_symlinks=False)
    subprocess.run(['setfacl', '-m', 'u:ovie:--x', '/home/ovie1'], check=True)
    for unit in ['person-recognition-live', 'person-recognition-model-training']:
        path = ROOT / 'service-config' / (unit + '.service')
        content = path.read_text()
        assert content.count('User=ovie1') == 1
        path.write_text(content.replace('User=ovie1', 'User=ovie'))
    subprocess.run(['systemctl', 'stop', 'person-recognition-drop-frames-test.service'], check=True)
    subprocess.run(['systemctl', 'disable', 'person-recognition-drop-frames-test.service'], check=True)
    link = Path('/etc/systemd/system/person-recognition-drop-frames-test.service')
    if link.is_symlink():
        assert link.resolve() == ROOT / 'service-config/person-recognition-drop-frames-test.service'
        link.unlink()
    old = ROOT / 'service-config/person-recognition-drop-frames-test.service'
    old.rename(backup / 'retired-drop-frames-test.service.disabled')
    subprocess.run(['systemctl', 'daemon-reload'], check=True)
    report = {'user': 'ovie', 'uid': account.pw_uid, 'gid': account.pw_gid,
              'python': '3.14', 'backup': str(backup),
              'previousTrainingEnvironment': str(previous),
              'trainingEnvironment': str(target), 'dropFramesServiceRetired': True}
    (ROOT / 'recovery/runtime-unification.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
