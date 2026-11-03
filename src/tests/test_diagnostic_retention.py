import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from pipeline.rotating_artifact import RotatingArtifact
from pipeline.world_state_store import WorldStateStore


class RetentionTests(unittest.TestCase):
    def test_rotation_and_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.jsonl"
            writer = RotatingArtifact(path, max_bytes=6, backups=2)
            for line in ["11111\n", "22222\n", "33333\n", "44444\n"]:
                writer.write(line)
            writer.close()
            self.assertEqual(path.read_text(), "44444\n")
            self.assertEqual(Path(f"{path}.1").read_text(), "33333\n")
            self.assertEqual(Path(f"{path}.2").read_text(), "22222\n")
            writer = RotatingArtifact(path, max_bytes=6, backups=2)
            writer.write("55555\n")
            writer.close()
            self.assertEqual(Path(f"{path}.1").read_text(), "44444\n")

    def test_history_only_batch_limit_and_revisions(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.sqlite"
            store = WorldStateStore(path)
            store.close()
            with closing(sqlite3.connect(path)) as db, db:
                db.execute("CREATE TABLE visits (id INTEGER)")
                db.execute("INSERT INTO visits VALUES (7)")
                for revision in [1, 100, 1000, 1001, 9000]:
                    db.execute("INSERT INTO world_state_changes "
                               "(revision,entity_type,entity_id,change_type,occurred_at_unix_ms,source_json) "
                               "VALUES (?, 'visit','7','updated',1,'{}')", (revision,))
            self.assertEqual(store.prune_change_history(keep=2, batch=2), 2)
            self.assertEqual(store.prune_change_history(keep=2, batch=2), 1)
            self.assertEqual(store.prune_change_history(keep=2), 0)
            with closing(sqlite3.connect(path)) as db:
                self.assertEqual(db.execute("SELECT revision FROM world_state_changes ORDER BY change_id").fetchall(), [(1001,), (9000,)])
                self.assertEqual(db.execute("SELECT id FROM visits").fetchall(), [(7,)])


if __name__ == "__main__":
    unittest.main()
