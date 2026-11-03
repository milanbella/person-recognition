"""One-time shop maintenance. Requires both recognition services stopped."""
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
from contextlib import closing
from datetime import datetime, timezone

ROOT = Path('/srv/system-files/person-recognition')
DB = ROOT / 'state/shop_state.sqlite'
KEEP = 100_000
LOG_BYTES = 25 * 1024 * 1024


def counts(connection):
    tables = connection.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    return {name: connection.execute('SELECT count(*) FROM "' + name.replace('"', '""') + '"').fetchone()[0]
            for (name,) in tables}


def main():
    if os.geteuid() != 0:
        raise SystemExit('Requires root for stopped-service maintenance.')
    for name in ['person-recognition-live', 'person-recognition-model-training']:
        state = subprocess.check_output(['systemctl', 'show', name, '-p', 'ActiveState', '--value'], text=True).strip()
        if state not in ('inactive', 'failed'):
            raise SystemExit(f'Stop {name} first ({state}).')
    assert DB.is_file() and not DB.is_symlink()
    logs = [ROOT / 'app/src/live_runs/shop_live_001' / name
            for name in ['visit_decisions.jsonl', 'track_visit_evidence.jsonl']]
    for path in logs:
        assert path.is_file() and not path.is_symlink()
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    backup = Path('/var/backups/person-recognition') / ('before-diagnostic-retention-' + stamp)
    backup.mkdir(mode=0o700, parents=True, exist_ok=False)
    print('ROLLBACK', backup, flush=True)
    report = {'backup': str(backup), 'beforeBytes': DB.stat().st_size}
    with closing(sqlite3.connect(DB, timeout=30)) as db:
        result = db.execute('PRAGMA wal_checkpoint(TRUNCATE)').fetchone()
        assert result[0] == 0, result
        with closing(sqlite3.connect(backup / DB.name)) as target:
            db.backup(target)
        report['beforeCounts'] = counts(db)
        for path in logs:
            shutil.copy2(path, backup / path.name)
        (backup / 'report.json').write_text(json.dumps(report, indent=2))
        boundary = db.execute('SELECT change_id FROM world_state_changes ORDER BY change_id DESC LIMIT 1 OFFSET ?', (KEEP - 1,)).fetchone()
        if boundary:
            while True:
                cursor = db.execute('DELETE FROM world_state_changes WHERE change_id IN '
                                    '(SELECT change_id FROM world_state_changes WHERE change_id < ? ORDER BY change_id LIMIT 10000)', (boundary[0],))
                db.commit()
                if not cursor.rowcount:
                    break
        print('History pruned; compacting database.', flush=True)
        db.execute('VACUUM')
        assert db.execute('PRAGMA integrity_check').fetchall() == [('ok',)]
        after = counts(db)
        for table, number in report['beforeCounts'].items():
            if table != 'world_state_changes':
                assert after[table] == number, (table, number, after[table])
        assert after['world_state_changes'] == min(KEEP, report['beforeCounts']['world_state_changes'])
        report['afterCounts'] = after
        db.execute('PRAGMA wal_checkpoint(TRUNCATE)')
    report['afterBytes'] = DB.stat().st_size
    report['logs'] = []
    for path in logs:
        stat = path.stat()
        if stat.st_size > LOG_BYTES:
            with path.open('rb') as source:
                source.seek(-LOG_BYTES, os.SEEK_END)
                source.readline()  # Drop the partial first JSONL record.
                tail = source.read()
            temporary = path.with_name(path.name + '.retention-tmp')
            with temporary.open('xb') as target:
                target.write(tail)
                target.flush()
                os.fsync(target.fileno())
            os.chown(temporary, stat.st_uid, stat.st_gid)
            os.chmod(temporary, stat.st_mode & 0o777)
            temporary.replace(path)
        report['logs'].append({'path': str(path), 'beforeBytes': stat.st_size, 'afterBytes': path.stat().st_size})
    (backup / 'report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
