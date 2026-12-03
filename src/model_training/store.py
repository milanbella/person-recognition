from __future__ import annotations

import json
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence


SESSION_SCENARIOS = {
    "assisted_crop",
    "clear",
    "hand",
    "shelf",
    "walking",
    "moderate_occlusion",
    "heavy_occlusion",
    "pocket",
    "other",
}
FRAME_OUTCOMES = {"accepted", "corrected", "not_visible", "rejected", "uncertain"}


def normalize_dataset_intent(value: str) -> str:
    # Existing collections were made for training, never implicitly held out.
    if value == "development":
        return "training"
    if value not in {"training", "validation", "gold_test"}:
        raise ValueError("datasetIntent must be training, validation, or gold_test.")
    return value


class ModelTrainingStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(str(self.db_path), timeout=5.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout=5000")
        connection.execute("PRAGMA foreign_keys=ON")
        return connection

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection = self._connect()
        try:
            yield connection
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self._connection() as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS mt_products (
                    product_code TEXT PRIMARY KEY,
                    source_product_id INTEGER,
                    shop_id INTEGER NOT NULL,
                    name TEXT NOT NULL,
                    barcode TEXT,
                    active INTEGER NOT NULL,
                    refreshed_at_unix_ms INTEGER NOT NULL,
                    source_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS mt_capture_sessions (
                    session_id TEXT PRIMARY KEY,
                    shop_id INTEGER NOT NULL,
                    product_code TEXT,
                    product_name_snapshot TEXT,
                    source_product_id_snapshot INTEGER,
                    scenario TEXT NOT NULL,
                    camera_index INTEGER NOT NULL,
                    device_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    dataset_intent TEXT NOT NULL,
                    started_at_unix_ms INTEGER NOT NULL,
                    stopped_at_unix_ms INTEGER,
                    operator_active_ms INTEGER NOT NULL DEFAULT 0,
                    notes TEXT,
                    FOREIGN KEY(product_code) REFERENCES mt_products(product_code)
                );

                CREATE UNIQUE INDEX IF NOT EXISTS idx_mt_one_active_session
                ON mt_capture_sessions(status) WHERE status = 'active';

                CREATE TABLE IF NOT EXISTS mt_captured_frames (
                    frame_id TEXT PRIMARY KEY,
                    capture_request_id TEXT NOT NULL UNIQUE,
                    session_id TEXT NOT NULL,
                    camera_index INTEGER NOT NULL,
                    device_id TEXT NOT NULL,
                    rgb_sequence_number INTEGER,
                    captured_at_unix_ms INTEGER NOT NULL,
                    image_path TEXT NOT NULL UNIQUE,
                    metadata_path TEXT NOT NULL,
                    source_capture_path TEXT,
                    review_proxy_path TEXT NOT NULL,
                    thumbnail_path TEXT NOT NULL,
                    width INTEGER NOT NULL,
                    height INTEGER NOT NULL,
                    sha256 TEXT NOT NULL,
                    perceptual_hash TEXT NOT NULL,
                    annotation_status TEXT NOT NULL,
                    review_outcome TEXT,
                    created_at_unix_ms INTEGER NOT NULL,
                    FOREIGN KEY(session_id) REFERENCES mt_capture_sessions(session_id)
                );

                CREATE INDEX IF NOT EXISTS idx_mt_frames_review
                ON mt_captured_frames(annotation_status, captured_at_unix_ms);

                CREATE TABLE IF NOT EXISTS mt_annotations (
                    annotation_id TEXT PRIMARY KEY,
                    frame_id TEXT NOT NULL,
                    product_code TEXT NOT NULL,
                    x1 REAL NOT NULL,
                    y1 REAL NOT NULL,
                    x2 REAL NOT NULL,
                    y2 REAL NOT NULL,
                    coordinate_space TEXT NOT NULL,
                    source TEXT NOT NULL,
                    provider_name TEXT,
                    provider_version TEXT,
                    provider_run_id TEXT,
                    provider_config_json TEXT,
                    confidence REAL,
                    status TEXT NOT NULL,
                    revision INTEGER NOT NULL,
                    created_at_unix_ms INTEGER NOT NULL,
                    updated_at_unix_ms INTEGER NOT NULL,
                    FOREIGN KEY(frame_id) REFERENCES mt_captured_frames(frame_id),
                    FOREIGN KEY(product_code) REFERENCES mt_products(product_code)
                );

                CREATE TABLE IF NOT EXISTS mt_annotation_revisions (
                    revision_id TEXT PRIMARY KEY,
                    frame_id TEXT NOT NULL,
                    revision INTEGER NOT NULL,
                    action TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    annotations_json TEXT NOT NULL,
                    created_at_unix_ms INTEGER NOT NULL,
                    FOREIGN KEY(frame_id) REFERENCES mt_captured_frames(frame_id),
                    UNIQUE(frame_id, revision)
                );

                CREATE TABLE IF NOT EXISTS mt_dataset_versions (
                    dataset_version TEXT PRIMARY KEY,
                    path TEXT NOT NULL UNIQUE,
                    status TEXT NOT NULL,
                    manifest_json TEXT NOT NULL,
                    created_at_unix_ms INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS mt_dataset_frames (
                    dataset_version TEXT NOT NULL,
                    frame_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    split TEXT NOT NULL,
                    PRIMARY KEY(dataset_version, frame_id),
                    FOREIGN KEY(dataset_version) REFERENCES mt_dataset_versions(dataset_version)
                );

                CREATE INDEX IF NOT EXISTS idx_mt_dataset_frames_session
                ON mt_dataset_frames(session_id, frame_id);

                CREATE INDEX IF NOT EXISTS idx_mt_dataset_frames_frame
                ON mt_dataset_frames(frame_id);
                """
            )
            self._migrate_collection_walks(connection)
            self._backfill_dataset_memberships(connection)

    @staticmethod
    def _migrate_collection_walks(connection: sqlite3.Connection) -> None:
        columns = {row["name"]: row for row in connection.execute("PRAGMA table_info(mt_capture_sessions)")}
        if columns["product_code"]["notnull"]:
            # Rebuild only the session table, keeping child foreign-key names and IDs intact.
            connection.execute("PRAGMA foreign_keys=OFF")
            connection.execute("BEGIN IMMEDIATE")
            try:
                sql = connection.execute(
                    "SELECT sql FROM sqlite_master WHERE name = 'mt_capture_sessions'"
                ).fetchone()[0]
                sql = sql.replace("mt_capture_sessions", "mt_capture_sessions_new", 1)
                sql = sql.replace("product_code TEXT NOT NULL", "product_code TEXT")
                sql = sql.replace("product_name_snapshot TEXT NOT NULL", "product_name_snapshot TEXT")
                connection.execute(sql)
                connection.execute("INSERT INTO mt_capture_sessions_new SELECT * FROM mt_capture_sessions")
                connection.execute("DROP TABLE mt_capture_sessions")
                connection.execute("ALTER TABLE mt_capture_sessions_new RENAME TO mt_capture_sessions")
                connection.execute("CREATE UNIQUE INDEX idx_mt_one_active_session ON mt_capture_sessions(status) WHERE status = 'active'")
                if connection.execute("PRAGMA foreign_key_check").fetchone():
                    raise RuntimeError("Collection-session migration failed foreign-key validation.")
                connection.commit()
            except BaseException:
                connection.rollback()
                raise
            finally:
                connection.execute("PRAGMA foreign_keys=ON")
        frame_columns = {row["name"] for row in connection.execute("PRAGMA table_info(mt_captured_frames)")}
        for name in ("review_product_code", "review_scenario"):
            if name not in frame_columns:
                connection.execute(f"ALTER TABLE mt_captured_frames ADD COLUMN {name} TEXT")

    @staticmethod
    def _backfill_dataset_memberships(connection: sqlite3.Connection) -> None:
        rows = connection.execute(
            "SELECT dataset_version, manifest_json FROM mt_dataset_versions"
        ).fetchall()
        for row in rows:
            try:
                items = json.loads(str(row["manifest_json"])).get("items", [])
            except (AttributeError, TypeError, ValueError, json.JSONDecodeError):
                continue
            connection.executemany(
                """
                INSERT OR IGNORE INTO mt_dataset_frames (
                    dataset_version, frame_id, session_id, split
                ) VALUES (?, ?, ?, ?)
                """,
                [
                    (
                        str(row["dataset_version"]),
                        str(item["frameId"]),
                        str(item["sessionId"]),
                        str(item["split"]),
                    )
                    for item in items
                    if all(key in item for key in ("frameId", "sessionId", "split"))
                ],
            )

    def replace_products(self, shop_id: int, products: Sequence[Mapping[str, Any]]) -> int:
        now_ms = _now_ms()
        normalized: list[tuple[Any, ...]] = []
        seen: set[str] = set()
        for product in products:
            code = str(product.get("code") or "").strip()
            name = str(product.get("name") or product.get("label") or "").strip()
            if not code or not name:
                raise ValueError("Every product requires non-empty code and name.")
            if code in seen:
                raise ValueError(f"Duplicate product code: {code}")
            seen.add(code)
            source_id = product.get("id")
            normalized.append(
                (
                    code,
                    None if source_id is None else int(source_id),
                    shop_id,
                    name,
                    None if product.get("barCode") is None else str(product["barCode"]),
                    1 if bool(product.get("active", True)) else 0,
                    now_ms,
                    json.dumps(dict(product), sort_keys=True),
                )
            )
        with self._connection() as connection:
            connection.execute("UPDATE mt_products SET active = 0 WHERE shop_id = ?", (shop_id,))
            connection.executemany(
                """
                INSERT INTO mt_products (
                    product_code, source_product_id, shop_id, name, barcode,
                    active, refreshed_at_unix_ms, source_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(product_code) DO UPDATE SET
                    source_product_id = excluded.source_product_id,
                    shop_id = excluded.shop_id,
                    name = excluded.name,
                    barcode = excluded.barcode,
                    active = excluded.active,
                    refreshed_at_unix_ms = excluded.refreshed_at_unix_ms,
                    source_json = excluded.source_json
                """,
                normalized,
            )
        return len(normalized)

    def list_products(self, *, active_only: bool = True) -> list[dict[str, Any]]:
        sql = "SELECT * FROM mt_products"
        if active_only:
            sql += " WHERE active = 1"
        sql += " ORDER BY name COLLATE NOCASE, product_code"
        with self._connection() as connection:
            rows = connection.execute(sql).fetchall()
        return [_product_payload(row) for row in rows]

    def create_session(
        self,
        *,
        shop_id: int,
        product_code: str | None = None,
        scenario: str = "other",
        camera_index: int | None = 0,
        device_id: str = "",
        dataset_intent: str = "training",
        notes: str | None = None,
    ) -> dict[str, Any]:
        if scenario not in SESSION_SCENARIOS:
            raise ValueError(f"Unsupported scenario: {scenario}")
        dataset_intent = normalize_dataset_intent(dataset_intent)
        if camera_index is None and scenario == "assisted_crop":
            # Existing SQLite session columns are NOT NULL. Frames retain their real camera.
            camera_index = -1
        elif camera_index is None or camera_index < 0:
            raise ValueError("cameraIndex must not be negative.")
        session_id = str(uuid.uuid4())
        with self._connection() as connection:
            product = connection.execute(
                "SELECT * FROM mt_products WHERE product_code = ? AND active = 1",
                (product_code,),
            ).fetchone()
            if product_code is not None and product is None:
                raise ValueError(f"Unknown active product code: {product_code}")
            connection.execute("UPDATE mt_capture_sessions SET status = 'stopped', stopped_at_unix_ms = ? WHERE status = 'active'", (_now_ms(),))
            connection.execute(
                """
                INSERT INTO mt_capture_sessions (
                    session_id, shop_id, product_code, product_name_snapshot,
                    source_product_id_snapshot, scenario, camera_index,
                    device_id, status, dataset_intent, started_at_unix_ms, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'active', ?, ?, ?)
                """,
                (
                    session_id,
                    shop_id,
                    product_code,
                    None if product is None else product["name"],
                    None if product is None else product["source_product_id"],
                    scenario,
                    camera_index,
                    device_id,
                    dataset_intent,
                    _now_ms(),
                    notes,
                ),
            )
        return self.get_session(session_id)

    def get_session(self, session_id: str) -> dict[str, Any]:
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT s.*,
                       (SELECT COUNT(*) FROM mt_captured_frames f
                        WHERE f.session_id = s.session_id) AS frame_count,
                       (SELECT COUNT(*) FROM mt_captured_frames f
                        WHERE f.session_id = s.session_id
                          AND f.annotation_status = 'needs_review') AS pending_count,
                       (SELECT COUNT(*) FROM mt_captured_frames f
                        WHERE f.session_id = s.session_id
                          AND f.annotation_status != 'needs_review') AS reviewed_count,
                       (SELECT COUNT(*) FROM mt_captured_frames f
                        WHERE f.session_id = s.session_id
                          AND f.annotation_status IN ('accepted', 'corrected', 'not_visible')) AS exportable_count,
                       (SELECT COUNT(*) FROM mt_captured_frames f
                        WHERE f.session_id = s.session_id
                          AND f.annotation_status IN ('accepted', 'corrected', 'not_visible')
                          AND NOT EXISTS (
                              SELECT 1 FROM mt_dataset_frames df
                              WHERE df.frame_id = f.frame_id
                          )) AS unexported_count,
                       (SELECT COUNT(DISTINCT df.frame_id) FROM mt_dataset_frames df
                        WHERE df.session_id = s.session_id) AS exported_count,
                       (SELECT GROUP_CONCAT(DISTINCT df.dataset_version)
                        FROM mt_dataset_frames df
                        WHERE df.session_id = s.session_id) AS dataset_versions
                FROM mt_capture_sessions s
                WHERE s.session_id = ?
                """,
                (session_id,),
            ).fetchone()
        if row is None:
            raise KeyError(session_id)
        return _session_payload(row)

    def list_sessions(self, *, group: str = "all") -> list[dict[str, Any]]:
        if group not in {"all", "working", "exported"}:
            raise ValueError("group must be all, working, or exported.")
        with self._connection() as connection:
            session_ids = [
                str(row["session_id"])
                for row in connection.execute(
                    "SELECT session_id FROM mt_capture_sessions ORDER BY started_at_unix_ms DESC"
                ).fetchall()
            ]
        sessions = [self.get_session(session_id) for session_id in session_ids]
        if group == "working":
            return [
                session for session in sessions
                if session["pendingCount"] > 0
                or session["unexportedCount"] > 0
                or session["exportedCount"] == 0
            ]
        if group == "exported":
            return [session for session in sessions if session["exportedCount"] > 0]
        return sessions

    def active_session(self) -> dict[str, Any] | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT session_id FROM mt_capture_sessions WHERE status = 'active'"
            ).fetchone()
        return None if row is None else self.get_session(str(row["session_id"]))

    def stop_session(self, session_id: str) -> dict[str, Any]:
        with self._connection() as connection:
            cursor = connection.execute(
                "UPDATE mt_capture_sessions SET status = 'stopped', stopped_at_unix_ms = ? WHERE session_id = ? AND status = 'active'",
                (_now_ms(), session_id),
            )
            if cursor.rowcount == 0 and connection.execute(
                "SELECT 1 FROM mt_capture_sessions WHERE session_id = ?", (session_id,)
            ).fetchone() is None:
                raise KeyError(session_id)
        return self.get_session(session_id)

    def delete_session(self, session_id: str) -> dict[str, Any]:
        with self._connection() as connection:
            session = connection.execute(
                "SELECT * FROM mt_capture_sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if session is None:
                raise KeyError(session_id)
            frame_rows = connection.execute(
                """
                SELECT frame_id, image_path, metadata_path, review_proxy_path,
                       thumbnail_path
                FROM mt_captured_frames WHERE session_id = ?
                """,
                (session_id,),
            ).fetchall()
            frame_ids = [str(row["frame_id"]) for row in frame_rows]
            if frame_ids:
                placeholders = ",".join("?" for _frame_id in frame_ids)
                connection.execute(
                    f"DELETE FROM mt_annotation_revisions WHERE frame_id IN ({placeholders})",
                    frame_ids,
                )
                connection.execute(
                    f"DELETE FROM mt_annotations WHERE frame_id IN ({placeholders})",
                    frame_ids,
                )
            connection.execute(
                "DELETE FROM mt_captured_frames WHERE session_id = ?", (session_id,)
            )
            connection.execute(
                "DELETE FROM mt_capture_sessions WHERE session_id = ?", (session_id,)
            )
        paths = [
            str(row[column])
            for row in frame_rows
            for column in (
                "image_path",
                "metadata_path",
                "review_proxy_path",
                "thumbnail_path",
            )
        ]
        return {
            "sessionId": session_id,
            "frameCount": len(frame_rows),
            "ownedPaths": paths,
        }

    def clear_training_data(self) -> dict[str, Any]:
        with self._connection() as connection:
            counts = {
                "sessions": int(connection.execute(
                    "SELECT COUNT(*) FROM mt_capture_sessions"
                ).fetchone()[0]),
                "frames": int(connection.execute(
                    "SELECT COUNT(*) FROM mt_captured_frames"
                ).fetchone()[0]),
                "datasets": int(connection.execute(
                    "SELECT COUNT(*) FROM mt_dataset_versions"
                ).fetchone()[0]),
            }
            connection.execute("DELETE FROM mt_annotation_revisions")
            connection.execute("DELETE FROM mt_annotations")
            connection.execute("DELETE FROM mt_dataset_frames")
            connection.execute("DELETE FROM mt_captured_frames")
            connection.execute("DELETE FROM mt_capture_sessions")
            connection.execute("DELETE FROM mt_dataset_versions")
        return counts

    def frame_for_request(self, request_id: str):
        with self._connection() as connection:
            row = connection.execute("SELECT frame_id FROM mt_captured_frames WHERE capture_request_id = ?", (request_id,)).fetchone()
        return self.get_frame(row[0]) if row else None

    def assisted_history(self, session_id):
        with self._connection() as connection:
            return connection.execute(
                "SELECT camera_index, captured_at_unix_ms, perceptual_hash, metadata_path "
                "FROM mt_captured_frames WHERE session_id=? AND capture_request_id LIKE 'frozen:%' "
                "ORDER BY captured_at_unix_ms", (session_id,)
            ).fetchall()

    def add_frame(self, record: Mapping[str, Any]) -> dict[str, Any]:
        with self._connection() as connection:
            existing = connection.execute(
                "SELECT frame_id FROM mt_captured_frames WHERE capture_request_id = ?",
                (record["capture_request_id"],),
            ).fetchone()
            if existing is not None:
                return self.get_frame(str(existing["frame_id"]))
            connection.execute(
                """
                INSERT INTO mt_captured_frames (
                    frame_id, capture_request_id, session_id, camera_index,
                    device_id, rgb_sequence_number, captured_at_unix_ms,
                    image_path, metadata_path, source_capture_path,
                    review_proxy_path, thumbnail_path, width, height, sha256,
                    perceptual_hash, annotation_status, created_at_unix_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'needs_review', ?)
                """,
                (
                    record["frame_id"], record["capture_request_id"],
                    record["session_id"], record["camera_index"], record["device_id"],
                    record.get("rgb_sequence_number"), record["captured_at_unix_ms"],
                    record["image_path"], record["metadata_path"],
                    record.get("source_capture_path"), record["review_proxy_path"],
                    record["thumbnail_path"], record["width"], record["height"],
                    record["sha256"], record["perceptual_hash"], _now_ms(),
                ),
            )
        return self.get_frame(str(record["frame_id"]))

    def get_frame(self, frame_id: str) -> dict[str, Any]:
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT f.*, COALESCE(f.review_product_code, s.product_code) AS product_code,
                       s.product_name_snapshot, COALESCE(f.review_scenario, s.scenario) AS scenario,
                       s.dataset_intent
                FROM mt_captured_frames f
                JOIN mt_capture_sessions s ON s.session_id = f.session_id
                WHERE f.frame_id = ?
                """,
                (frame_id,),
            ).fetchone()
            if row is None:
                raise KeyError(frame_id)
            annotations = connection.execute(
                "SELECT * FROM mt_annotations WHERE frame_id = ? AND status = 'accepted' ORDER BY annotation_id",
                (frame_id,),
            ).fetchall()
        payload = _frame_payload(row)
        if row["review_product_code"]:
            with self._connection() as connection:
                product = connection.execute("SELECT name FROM mt_products WHERE product_code = ?", (row["review_product_code"],)).fetchone()
            payload["productName"] = None if product is None else product["name"]
        payload["annotations"] = [_annotation_payload(item) for item in annotations]
        if row["capture_request_id"].startswith("frozen:") and row["annotation_status"] == "needs_review":
            evidence = json.loads(Path(row["metadata_path"]).read_text(encoding="utf-8"))
            payload["proposals"] = evidence["proposals"]
        return payload

    def list_frames(
        self,
        *,
        status: str | None = None,
        session_id: str | None = None,
        exported_only: bool = False,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        params: list[Any] = []
        conditions: list[str] = []
        if status:
            conditions.append("f.annotation_status = ?")
            params.append(status)
        if session_id:
            conditions.append("f.session_id = ?")
            params.append(session_id)
        if exported_only:
            conditions.append(
                "EXISTS (SELECT 1 FROM mt_dataset_frames df WHERE df.frame_id = f.frame_id)"
            )
        where = "" if not conditions else "WHERE " + " AND ".join(conditions)
        params.append(max(1, min(limit, 500)))
        with self._connection() as connection:
            rows = connection.execute(
                f"""
                SELECT f.frame_id FROM mt_captured_frames f {where}
                ORDER BY f.captured_at_unix_ms ASC LIMIT ?
                """,
                params,
            ).fetchall()
        return [self.get_frame(str(row["frame_id"])) for row in rows]

    def frame_queue_state(
        self,
        *,
        status: str,
        session_id: str | None = None,
        limit: int = 200,
    ) -> dict[str, Any]:
        bounded_limit = max(1, min(limit, 500))
        session_condition = "" if session_id is None else " AND session_id = ?"
        params: list[Any] = [status]
        if session_id is not None:
            params.append(session_id)
        with self._connection() as connection:
            count = int(connection.execute(
                f"SELECT COUNT(*) FROM mt_captured_frames WHERE annotation_status = ?{session_condition}",
                params,
            ).fetchone()[0])
            rows = connection.execute(
                f"""
                SELECT frame_id FROM mt_captured_frames
                WHERE annotation_status = ?{session_condition}
                ORDER BY captured_at_unix_ms ASC LIMIT ?
                """,
                [*params, bounded_limit],
            ).fetchall()
        return {
            "count": count,
            "frameIds": [str(row["frame_id"]) for row in rows],
        }

    def frame_image_path(self, frame_id: str, variant: str) -> Path:
        columns = {
            "original": "image_path",
            "review": "review_proxy_path",
            "thumbnail": "thumbnail_path",
        }
        column = columns.get(variant)
        if column is None:
            raise ValueError("variant must be original, review, or thumbnail.")
        with self._connection() as connection:
            row = connection.execute(
                f"SELECT {column} AS path FROM mt_captured_frames WHERE frame_id = ?",
                (frame_id,),
            ).fetchone()
        if row is None:
            raise KeyError(frame_id)
        return Path(str(row["path"]))

    def save_annotations(
        self,
        frame_id: str,
        boxes: Sequence[Mapping[str, Any]],
        *,
        actor: str = "operator",
        scenario: str | None = None,
        product_code: str | None = None,
    ) -> dict[str, Any]:
        frame = self.get_frame(frame_id)
        if scenario is not None and scenario not in SESSION_SCENARIOS:
            raise ValueError(f"Unsupported scenario: {scenario}")
        default_code = product_code or frame["productCode"] or ""
        normalized = [_validate_box(box, default_code) for box in boxes]
        session = self.get_session(frame["sessionId"])
        fixed_product = session["productCode"]
        if fixed_product and (
            (product_code and product_code != fixed_product)
            or any(box["productCode"] != fixed_product for box in normalized)
        ):
            raise ValueError("Product is fixed for this session. Start a new session to change it.")
        now_ms = _now_ms()
        with self._connection() as connection:
            for code in {box["productCode"] for box in normalized} | ({default_code} if default_code else set()):
                if not connection.execute("SELECT 1 FROM mt_products WHERE product_code = ?", (code,)).fetchone():
                    raise ValueError(f"Unknown product code: {code}")
            connection.execute(
                "UPDATE mt_captured_frames SET review_product_code = COALESCE(?, review_product_code), review_scenario = COALESCE(?, review_scenario) WHERE frame_id = ?",
                (product_code, scenario, frame_id),
            )
            revision = int(connection.execute(
                "SELECT COALESCE(MAX(revision), 0) + 1 FROM mt_annotation_revisions WHERE frame_id = ?",
                (frame_id,),
            ).fetchone()[0])
            connection.execute("DELETE FROM mt_annotations WHERE frame_id = ?", (frame_id,))
            for box in normalized:
                connection.execute(
                    """
                    INSERT INTO mt_annotations (
                        annotation_id, frame_id, product_code, x1, y1, x2, y2,
                        coordinate_space, source, status, revision,
                        created_at_unix_ms, updated_at_unix_ms
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 'normalized_xyxy', 'manual',
                              'accepted', ?, ?, ?)
                    """,
                    (
                        str(uuid.uuid4()), frame_id, box["productCode"], box["x1"],
                        box["y1"], box["x2"], box["y2"], revision, now_ms, now_ms,
                    ),
                )
            connection.execute(
                "UPDATE mt_captured_frames SET annotation_status = 'needs_review', review_outcome = NULL WHERE frame_id = ?",
                (frame_id,),
            )
            self._insert_revision(connection, frame_id, revision, "save_draft", actor, normalized)
        return self.get_frame(frame_id)

    def finalize_frame(self, frame_id: str, outcome: str, *, actor: str = "operator") -> dict[str, Any]:
        if outcome not in FRAME_OUTCOMES:
            raise ValueError(f"Unsupported frame outcome: {outcome}")
        frame = self.get_frame(frame_id)
        annotations = list(frame["annotations"])
        if outcome in {"accepted", "corrected"} and not annotations:
            raise ValueError("Accepted product frames require at least one box.")
        if outcome in {"not_visible", "rejected", "uncertain"}:
            annotations = []
        with self._connection() as connection:
            if not annotations:
                connection.execute("DELETE FROM mt_annotations WHERE frame_id = ?", (frame_id,))
            revision = int(connection.execute(
                "SELECT COALESCE(MAX(revision), 0) + 1 FROM mt_annotation_revisions WHERE frame_id = ?",
                (frame_id,),
            ).fetchone()[0])
            connection.execute(
                "UPDATE mt_captured_frames SET annotation_status = ?, review_outcome = ? WHERE frame_id = ?",
                (outcome, outcome, frame_id),
            )
            self._insert_revision(connection, frame_id, revision, outcome, actor, annotations)
        return self.get_frame(frame_id)

    def export_rows(self) -> list[dict[str, Any]]:
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT f.*, s.product_code, s.product_name_snapshot, s.scenario,
                       s.dataset_intent
                FROM mt_captured_frames f
                JOIN mt_capture_sessions s ON s.session_id = f.session_id
                WHERE f.annotation_status IN ('accepted', 'corrected', 'not_visible')
                ORDER BY f.session_id, f.captured_at_unix_ms
                """
            ).fetchall()
        return [self.get_frame(str(row["frame_id"])) for row in rows]

    def next_dataset_version(self) -> str:
        with self._connection() as connection:
            count = int(connection.execute("SELECT COUNT(*) FROM mt_dataset_versions").fetchone()[0])
        return f"dataset-v{count + 1:04d}"

    def save_dataset(self, version: str, path: Path, manifest: Mapping[str, Any]) -> None:
        with self._connection() as connection:
            connection.execute(
                "INSERT INTO mt_dataset_versions VALUES (?, ?, 'complete', ?, ?)",
                (version, str(path), json.dumps(dict(manifest), sort_keys=True), _now_ms()),
            )
            connection.executemany(
                """
                INSERT INTO mt_dataset_frames (
                    dataset_version, frame_id, session_id, split
                ) VALUES (?, ?, ?, ?)
                """,
                [
                    (
                        version,
                        str(item["frameId"]),
                        str(item["sessionId"]),
                        str(item["split"]),
                    )
                    for item in manifest.get("items", [])
                ],
            )

    @staticmethod
    def _insert_revision(
        connection: sqlite3.Connection,
        frame_id: str,
        revision: int,
        action: str,
        actor: str,
        annotations: Sequence[Mapping[str, Any]],
    ) -> None:
        connection.execute(
            "INSERT INTO mt_annotation_revisions VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                str(uuid.uuid4()), frame_id, revision, action, actor,
                json.dumps(list(annotations), sort_keys=True), _now_ms(),
            ),
        )


def _validate_box(box: Mapping[str, Any], default_product_code: str) -> dict[str, Any]:
    try:
        x1, y1, x2, y2 = (float(box[key]) for key in ("x1", "y1", "x2", "y2"))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Each box requires numeric x1, y1, x2, and y2.") from exc
    if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
        raise ValueError("Box coordinates must be normalized with x1 < x2 and y1 < y2.")
    return {
        "productCode": str(box.get("productCode") or default_product_code),
        "x1": x1,
        "y1": y1,
        "x2": x2,
        "y2": y2,
    }


def _now_ms() -> int:
    return int(time.time() * 1000)


def _product_payload(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "code": row["product_code"], "id": row["source_product_id"],
        "shopId": row["shop_id"], "name": row["name"], "barCode": row["barcode"],
        "active": bool(row["active"]), "refreshedAtUnixMilliseconds": row["refreshed_at_unix_ms"],
    }


def _session_payload(row: sqlite3.Row) -> dict[str, Any]:
    dataset_versions = []
    if "dataset_versions" in row.keys() and row["dataset_versions"]:
        dataset_versions = sorted(str(row["dataset_versions"]).split(","))
    return {
        "sessionId": row["session_id"], "shopId": row["shop_id"],
        "productCode": row["product_code"], "productName": row["product_name_snapshot"],
        "scenario": row["scenario"], "cameraIndex": row["camera_index"] if row["camera_index"] >= 0 else None,
        "cameraNumber": row["camera_index"] + 1 if row["camera_index"] >= 0 else None,
        "deviceId": row["device_id"] if row["camera_index"] >= 0 else None,
        "status": row["status"], "datasetIntent": normalize_dataset_intent(row["dataset_intent"]),
        "startedAtUnixMilliseconds": row["started_at_unix_ms"],
        "stoppedAtUnixMilliseconds": row["stopped_at_unix_ms"],
        "frameCount": int(row["frame_count"]) if "frame_count" in row.keys() else 0,
        "pendingCount": int(row["pending_count"]) if "pending_count" in row.keys() else 0,
        "reviewedCount": int(row["reviewed_count"]) if "reviewed_count" in row.keys() else 0,
        "exportableCount": int(row["exportable_count"]) if "exportable_count" in row.keys() else 0,
        "unexportedCount": int(row["unexported_count"]) if "unexported_count" in row.keys() else 0,
        "exportedCount": int(row["exported_count"]) if "exported_count" in row.keys() else 0,
        "datasetVersions": dataset_versions,
    }


def _frame_payload(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "frameId": row["frame_id"], "sessionId": row["session_id"],
        "cameraIndex": row["camera_index"], "cameraNumber": row["camera_index"] + 1,
        "deviceId": row["device_id"], "rgbSequenceNumber": row["rgb_sequence_number"],
        "capturedAtUnixMilliseconds": row["captured_at_unix_ms"],
        "width": row["width"], "height": row["height"], "sha256": row["sha256"],
        "perceptualHash": row["perceptual_hash"],
        "annotationStatus": row["annotation_status"], "reviewOutcome": row["review_outcome"],
        "productCode": row["product_code"], "productName": row["product_name_snapshot"],
        "scenario": row["scenario"], "datasetIntent": normalize_dataset_intent(row["dataset_intent"]),
        "imageUrls": {
            "thumbnail": f"/model-training/api/frames/{row['frame_id']}/image?variant=thumbnail",
            "review": f"/model-training/api/frames/{row['frame_id']}/image?variant=review",
            "original": f"/model-training/api/frames/{row['frame_id']}/image?variant=original",
        },
    }


def _annotation_payload(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "annotationId": row["annotation_id"], "productCode": row["product_code"],
        "x1": row["x1"], "y1": row["y1"], "x2": row["x2"], "y2": row["y2"],
        "source": row["source"], "confidence": row["confidence"], "revision": row["revision"],
    }
