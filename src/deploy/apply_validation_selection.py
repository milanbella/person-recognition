"""Apply explicitly checked session IDs after a verified SQLite backup."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess


def snapshot(connection):
    names = [r[0] for r in connection.execute(
        "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
    return {name: connection.execute('SELECT * FROM "' + name.replace('"', '""') + '"').fetchall()
            for name in names}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('selection', type=Path)
    args = parser.parse_args()
    ids = [line.split('|')[-2].strip() for line in args.selection.read_text().splitlines()
           if re.match(r'^\|\s*\[[xX]\]', line)]
    if not ids or len(set(ids)) != len(ids):
        raise SystemExit('Selection is empty or has duplicate IDs.')
    unit = 'person-recognition-model-training.service'
    was_active = subprocess.run(['systemctl', 'is-active', '--quiet', unit]).returncode == 0
    if was_active:
        subprocess.run(['systemctl', 'stop', unit], check=True)
    try:
        path = Path('/srv/system-files/person-recognition/state/model-training/model_training.sqlite')
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        backup_dir = Path('/srv/system-files/backups') / ('model-training-validation-' + stamp)
        backup_dir.mkdir(mode=0o700)
        shutil.copy2(args.selection, backup_dir / 'selection.md')
        with sqlite3.connect(path, timeout=30) as db:
            before = snapshot(db)
            columns = [r[1] for r in db.execute('PRAGMA table_info(mt_capture_sessions)')]
            id_index = columns.index('session_id')
            intent_index = columns.index('dataset_intent')
            old = {row[id_index]: row[intent_index] for row in before['mt_capture_sessions']}
            for sid in ids:
                if old.get(sid) not in ('training', 'development', 'validation'):
                    raise RuntimeError('Unknown session or unexpected intent: ' + sid)
                if db.execute('SELECT 1 FROM mt_dataset_frames WHERE session_id=? LIMIT 1', (sid,)).fetchone():
                    raise RuntimeError('Exported session needs separate review: ' + sid)
            backup = backup_dir / 'model_training.sqlite'
            with sqlite3.connect(backup) as copy:
                db.backup(copy)
                if copy.execute('PRAGMA integrity_check').fetchall() != [('ok',)]:
                    raise RuntimeError('Backup integrity check failed')
                if snapshot(copy) != before:
                    raise RuntimeError('Backup differs from original')
            os.chmod(backup, 0o600)
            digest = hashlib.sha256(backup.read_bytes()).hexdigest()
            (backup_dir / 'model_training.sqlite.sha256').write_text(digest + '  model_training.sqlite\n')
            print('Verified backup:', backup, flush=True)
            db.execute('BEGIN IMMEDIATE')
            if snapshot(db) != before:
                raise RuntimeError('Database changed since backup; aborting')
            changed = [sid for sid in ids if old[sid] != 'validation']
            db.executemany("UPDATE mt_capture_sessions SET dataset_intent='validation' WHERE session_id=?",
                           [(sid,) for sid in changed])
            expected = dict(before)
            selected = set(ids)
            expected['mt_capture_sessions'] = []
            for row in before['mt_capture_sessions']:
                updated = list(row)
                if updated[id_index] in selected:
                    updated[intent_index] = 'validation'
                expected['mt_capture_sessions'].append(tuple(updated))
            if snapshot(db) != expected:
                raise RuntimeError('Unexpected database change; rolling back')
            if db.execute('PRAGMA integrity_check').fetchall() != [('ok',)]:
                raise RuntimeError('Post-update integrity check failed')
            db.commit()
            report = {'selected': len(ids), 'changed': len(changed),
                      'alreadyValidation': len(ids) - len(changed),
                      'previousIntents': {sid: old[sid] for sid in ids},
                      'backup': str(backup), 'completedAt': stamp,
                      'allOtherTablesAndSessionFieldsUnchanged': True}
            (backup_dir / 'change-report.json').write_text(json.dumps(report, indent=2))
            print(json.dumps({k: v for k, v in report.items() if k != 'previousIntents'}), flush=True)
    finally:
        if was_active:
            subprocess.run(['systemctl', 'start', unit], check=True)


if __name__ == '__main__':
    main()
