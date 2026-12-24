"""记忆存储：SQLite 单文件实现（WAL + 外键 + FTS5）。

表结构（详见 docs/MEMORY_DESIGN.md）：
- memory_items       当前记忆（主表；evidence / expires_at / access_count 是一等字段）
- memory_history     不可变变更历史（审计 / 追溯 / 冲突与遗忘依据）
- memory_embeddings  可选向量索引（默认不启用，启用后按 model 隔离）
- memory_fts         供 FTS5 检索的倒排索引（由 memory_items.keywords 维护）

设计要点：
- 所有读/写都带 scope 过滤，避免跨用户泄漏
- update 时 keywords 变化由触发器自动同步 FTS
- 连接用 `check_same_thread=False` + 进程内 RLock，每个 SQLiteStore 持有独立连接
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from array import array
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from muse.config import DATA_DIR
from muse.memory.contracts.models import MemoryItem, MemoryStore
from muse.memory.contracts.schema import INDEX_SQL, ITEM_COLUMNS, TABLES_SQL

MEMORY_FILE = Path(os.getenv("MUSE_MEMORY_FILE") or DATA_DIR / "memory" / "memory.db")


class SqliteMemoryStore(MemoryStore):
    """SQLite 实现的记忆存储；单例 get_store() 默认指向 data/memory/memory.db"""

    def __init__(self, path: Path | str | None = None) -> None:
        self.path = Path(path or MEMORY_FILE)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._tx_depth = 0
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False, timeout=10.0)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.execute("PRAGMA busy_timeout=10000")
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._ensure_legacy_item_columns()
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS memory_items (
                    id            TEXT PRIMARY KEY,
                    scope         TEXT NOT NULL,
                    category      TEXT NOT NULL,
                    content       TEXT NOT NULL,
                    subject       TEXT,
                    importance    INTEGER NOT NULL,
                    confidence    REAL NOT NULL,
                    evidence      TEXT NOT NULL DEFAULT '',
                    expires_at    TEXT,
                    access_count  INTEGER NOT NULL DEFAULT 0,
                    status        TEXT NOT NULL,
                    superseded_by TEXT,
                    source        TEXT NOT NULL,
                    created_at    TEXT NOT NULL,
                    updated_at    TEXT NOT NULL,
                    last_used_at  TEXT,
                    keywords      TEXT NOT NULL DEFAULT '',
                    meta          TEXT NOT NULL DEFAULT '{}'
                );
                CREATE INDEX IF NOT EXISTS idx_memory_scope ON memory_items(scope, status);
                CREATE INDEX IF NOT EXISTS idx_memory_subject
                    ON memory_items(scope, subject, status);
                CREATE INDEX IF NOT EXISTS idx_memory_expiry
                    ON memory_items(scope, status, expires_at);

                CREATE TABLE IF NOT EXISTS memory_history (
                    id        INTEGER PRIMARY KEY AUTOINCREMENT,
                    memory_id TEXT NOT NULL,
                    action    TEXT NOT NULL,
                    field     TEXT,
                    before    TEXT,
                    after     TEXT,
                    reason    TEXT,
                    changed_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS memory_embeddings (
                    memory_id  TEXT NOT NULL,
                    model      TEXT NOT NULL,
                    dim        INTEGER NOT NULL,
                    vector     BLOB NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (memory_id, model)
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5(
                    keywords,
                    content='memory_items',
                    content_rowid='rowid',
                    tokenize='unicode61'
                );

                CREATE TRIGGER IF NOT EXISTS memory_items_ai AFTER INSERT ON memory_items BEGIN
                    INSERT INTO memory_fts(rowid, keywords) VALUES (new.rowid, new.keywords);
                END;
                CREATE TRIGGER IF NOT EXISTS memory_items_ad AFTER DELETE ON memory_items BEGIN
                    INSERT INTO memory_fts(memory_fts, rowid, keywords) VALUES('delete', old.rowid, old.keywords);
                END;
                CREATE TRIGGER IF NOT EXISTS memory_items_au AFTER UPDATE OF keywords ON memory_items BEGIN
                    INSERT INTO memory_fts(memory_fts, rowid, keywords) VALUES('delete', old.rowid, old.keywords);
                    INSERT INTO memory_fts(rowid, keywords) VALUES (new.rowid, new.keywords);
                END;
                """
            )
            self._ensure_v4_columns()
            self._conn.executescript(INDEX_SQL + TABLES_SQL)
            self._ensure_v4_job_queue()
            self._conn.execute("PRAGMA user_version=4")
            self._commit()

    def _ensure_legacy_item_columns(self) -> None:
        """补齐旧 memory_items 缺少的列，避免旧库在 CREATE INDEX 阶段崩溃。

        v3/v4 的新库直接带齐这些列；只有历史库会走 ALTER TABLE。这里只加列、
        不改写旧行，旧值由 ``kind_of`` / 空证据等兼容语义读取。
        """
        exists = self._conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='memory_items'"
        ).fetchone()
        if exists is None:
            return
        existing = {
            row["name"]
            for row in self._conn.execute("PRAGMA table_info(memory_items)").fetchall()
        }
        required: dict[str, str] = {
            "evidence": "TEXT NOT NULL DEFAULT ''",
            "expires_at": "TEXT",
            "access_count": "INTEGER NOT NULL DEFAULT 0",
            **ITEM_COLUMNS,
        }
        for name, ddl in required.items():
            if name not in existing:
                self._conn.execute(f"ALTER TABLE memory_items ADD COLUMN {name} {ddl}")
        self._commit()

    def _ensure_v4_columns(self) -> None:
        """给已有数据库补列；可反复调用。"""
        existing = {
            row["name"]
            for row in self._conn.execute("PRAGMA table_info(memory_items)").fetchall()
        }
        for name, ddl in ITEM_COLUMNS.items():
            if name not in existing:
                self._conn.execute(f"ALTER TABLE memory_items ADD COLUMN {name} {ddl}")

    def _ensure_v4_job_queue(self) -> None:
        """给旧任务表补租约字段与按 scope 的去重索引。"""
        existing = {
            row["name"]
            for row in self._conn.execute("PRAGMA table_info(memory_jobs)").fetchall()
        }
        for name in ("lease_until", "claim_token"):
            if name not in existing:
                self._conn.execute(f"ALTER TABLE memory_jobs ADD COLUMN {name} TEXT")
        index = self._conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='index' AND name='idx_jobs_dedupe'"
        ).fetchone()
        if index is not None and "scope" not in (index["sql"] or "").lower():
            self._conn.execute("DROP INDEX idx_jobs_dedupe")
            self._conn.execute(
                """CREATE UNIQUE INDEX idx_jobs_dedupe
                   ON memory_jobs(scope, dedupe_key) WHERE dedupe_key IS NOT NULL"""
            )

    # ------------------------------------------------------------------ lifecycle

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @contextmanager
    def transaction(self, *, immediate: bool = False) -> Iterator[sqlite3.Connection]:
        """事务块；嵌套调用使用 SAVEPOINT 语义，最外层统一提交/回滚。

        ``immediate=True`` is for read-modify-write queues (e.g. job claiming):
        SQLite acquires the write lock before any SELECT, so two connections
        cannot both observe the same pending row as claimable.  Nested calls
        stay savepoints and inherit their outer transaction's mode.
        """
        with self._lock:
            savepoint = f"memory_tx_{self._tx_depth}"
            if self._tx_depth > 0:
                self._conn.execute(f"SAVEPOINT {savepoint}")
            else:
                # 外层显式 BEGIN：否则内层 SAVEPOINT 的 RELEASE 会直接提交
                self._conn.execute("BEGIN IMMEDIATE" if immediate else "BEGIN")
            self._tx_depth += 1
            try:
                yield self._conn
            except BaseException:
                self._tx_depth -= 1
                if self._tx_depth > 0:
                    self._conn.execute(f"ROLLBACK TO {savepoint}")
                    self._conn.execute(f"RELEASE {savepoint}")
                else:
                    self._conn.rollback()
                raise
            else:
                self._tx_depth -= 1
                if self._tx_depth > 0:
                    self._conn.execute(f"RELEASE {savepoint}")
                else:
                    self._conn.commit()

    def _commit(self) -> None:
        """仅在不在事务块内时提交（块内的提交由 transaction() 统一处理）"""
        if self._tx_depth == 0:
            self._conn.commit()

    # ------------------------------------------------------------------ row mapping

    @staticmethod
    def _row_to_item(row: sqlite3.Row) -> MemoryItem:
        data = {k: row[k] for k in row.keys() if k in MemoryItem.__dataclass_fields__}
        try:
            data["meta"] = json.loads(data.get("meta") or "{}")
        except (TypeError, ValueError):
            data["meta"] = {}
        return MemoryItem(**data)

    # ------------------------------------------------------------------ reads

    def get(self, memory_id: str) -> MemoryItem | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM memory_items WHERE id = ?", (memory_id,)
            ).fetchone()
        return self._row_to_item(row) if row else None

    def get_scoped(self, memory_id: str, scope: str) -> MemoryItem | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM memory_items WHERE id = ? AND scope = ?", (memory_id, scope)
            ).fetchone()
        return self._row_to_item(row) if row else None

    def list(
        self,
        *,
        include_inactive: bool = False,
        scope: str | None = None,
        category: str | None = None,
        kind: str | None = None,
    ) -> list[MemoryItem]:
        sql = "SELECT * FROM memory_items WHERE 1=1"
        params: list[Any] = []
        if not include_inactive:
            sql += " AND status = 'active'"
        if scope is not None:
            sql += " AND scope = ?"
            params.append(scope)
        if category is not None:
            sql += " AND category = ?"
            params.append(category)
        if kind is not None:
            sql += " AND kind = ?"
            params.append(kind)
        sql += " ORDER BY importance DESC, updated_at DESC"
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [self._row_to_item(r) for r in rows]

    def find_duplicate(self, content: str, scope: str) -> MemoryItem | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM memory_items WHERE scope = ? AND content = ? AND status = 'active' LIMIT 1",
                (scope, content),
            ).fetchone()
        return self._row_to_item(row) if row else None

    def find_active_by_subject(self, subject: str, scope: str) -> list[MemoryItem]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM memory_items WHERE scope = ? AND subject = ? AND status = 'active'",
                (scope, subject),
            ).fetchall()
        return [self._row_to_item(r) for r in rows]

    # ------------------------------------------------------------------ writes

    def add(self, item: MemoryItem) -> None:
        with self._lock:
            self._conn.execute(
                """INSERT INTO memory_items
                   (id, scope, category, content, subject, importance, confidence,
                    evidence, expires_at, access_count, status, superseded_by, source,
                    created_at, updated_at, last_used_at, keywords, meta,
                    kind, subject_key, valid_from, valid_to, sensitivity)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    item.id, item.scope, item.category, item.content, item.subject,
                    item.importance, item.confidence, item.evidence, item.expires_at,
                    item.access_count, item.status, item.superseded_by, item.source,
                    item.created_at, item.updated_at, item.last_used_at,
                    item.keywords, json.dumps(item.meta, ensure_ascii=False),
                    item.kind, item.subject_key, item.valid_from, item.valid_to,
                    item.sensitivity,
                ),
            )
            self._commit()

    def replace(self, item: MemoryItem) -> None:
        with self._lock:
            cur = self._conn.execute(
               """UPDATE memory_items SET
                   scope = ?, category = ?, content = ?, subject = ?, importance = ?,
                   confidence = ?, evidence = ?, expires_at = ?, access_count = ?,
                   status = ?, superseded_by = ?, source = ?,
                   updated_at = ?, last_used_at = ?, keywords = ?, meta = ?,
                   kind = ?, subject_key = ?, valid_from = ?, valid_to = ?, sensitivity = ?
                   WHERE id = ?""",
                (
                    item.scope, item.category, item.content, item.subject, item.importance,
                    item.confidence, item.evidence, item.expires_at, item.access_count,
                    item.status, item.superseded_by, item.source, item.updated_at,
                    item.last_used_at, item.keywords,
                    json.dumps(item.meta, ensure_ascii=False),
                    item.kind, item.subject_key, item.valid_from, item.valid_to,
                    item.sensitivity, item.id,
                ),
            )
            if cur.rowcount == 0:
                raise KeyError(f"记忆不存在：{item.id}")
            self._commit()

    def add_history(
        self,
        memory_id: str,
        action: str,
        *,
        field: str | None = None,
        before: str | None = None,
        after: str | None = None,
        reason: str | None = None,
    ) -> None:
        from muse.memory.contracts.models import now_iso

        with self._lock:
            self._conn.execute(
                """INSERT INTO memory_history
                   (memory_id, action, field, before, after, reason, changed_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (memory_id, action, field, before, after, reason, now_iso()),
            )
            self._commit()

    def history(self, memory_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            if memory_id is None:
                rows = self._conn.execute(
                    "SELECT * FROM memory_history ORDER BY id ASC"
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM memory_history WHERE memory_id = ? ORDER BY id ASC",
                    (memory_id,),
                ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------ vectors

    def put_embedding(self, memory_id: str, model: str, vector: list[float]) -> None:
        from muse.memory.contracts.models import now_iso

        blob = array("f", vector).tobytes()
        with self._lock:
            self._conn.execute(
                """INSERT INTO memory_embeddings (memory_id, model, dim, vector, created_at)
                   VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT(memory_id, model) DO UPDATE SET
                       dim = excluded.dim, vector = excluded.vector, created_at = excluded.created_at""",
                (memory_id, model, len(vector), blob, now_iso()),
            )
            self._commit()

    def get_embedding(self, memory_id: str, model: str) -> list[float] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT vector FROM memory_embeddings WHERE memory_id = ? AND model = ?",
                (memory_id, model),
            ).fetchone()
        if not row:
            return None
        arr = array("f")
        arr.frombytes(row["vector"])
        return arr.tolist()

    def delete_embeddings(self, memory_id: str) -> None:
        """删除某条记忆的全部向量（内容更新后旧向量作废）"""
        with self._lock:
            self._conn.execute(
                "DELETE FROM memory_embeddings WHERE memory_id = ?", (memory_id,)
            )
            self._commit()

    def active_embeddings(self, *, model: str, scope: str) -> list[tuple[str, list[float]]]:
        with self._lock:
            rows = self._conn.execute(
                """SELECT e.memory_id, e.vector FROM memory_embeddings e
                   JOIN memory_items i ON i.id = e.memory_id
                   WHERE i.scope = ? AND i.status = 'active' AND e.model = ?""",
                (scope, model),
            ).fetchall()
        out: list[tuple[str, list[float]]] = []
        for row in rows:
            arr = array("f")
            arr.frombytes(row["vector"])
            out.append((row["memory_id"], arr.tolist()))
        return out

    # ------------------------------------------------------------------ search

    def fts_search(self, match_query: str, *, scope: str, limit: int) -> list[MemoryItem]:
        """FTS5 全文召回（BM25 升序：越相关越靠前负值越小）"""
        if not (match_query or "").strip():
            return []
        with self._lock:
            rows = self._conn.execute(
                """SELECT i.*, bm25(memory_fts) AS rank
                   FROM memory_fts
                   JOIN memory_items i ON i.rowid = memory_fts.rowid
                   WHERE memory_fts MATCH ? AND i.status = 'active' AND i.scope = ?
                   ORDER BY rank ASC
                   LIMIT ?""",
                (match_query, scope, limit),
            ).fetchall()
        return [self._row_to_item(r) for r in rows]

    def touch(self, ids: list[str], when: str) -> None:
        if not ids:
            return
        marks = ",".join("?" for _ in ids)
        with self._lock:
            self._conn.execute(
                f"UPDATE memory_items SET last_used_at = ?, access_count = access_count + 1 "
                f"WHERE id IN ({marks})",
                [when, *ids],
            )
            self._commit()

    def reindex(self) -> None:
        """重建 FTS 索引（迁移或批量导入后调用）"""
        with self._lock:
            self._conn.execute("INSERT INTO memory_fts(memory_fts) VALUES('rebuild')")
            self._commit()


_DEFAULT_STORE: SqliteMemoryStore | None = None
_DEFAULT_LOCK = threading.Lock()


def get_store() -> SqliteMemoryStore:
    """默认存储实例（进程内单例）"""
    global _DEFAULT_STORE
    if _DEFAULT_STORE is None:
        with _DEFAULT_LOCK:
            if _DEFAULT_STORE is None:
                _DEFAULT_STORE = SqliteMemoryStore()
    return _DEFAULT_STORE


def reset_default_store() -> None:
    """测试用：丢弃进程内默认实例（下次 get_store 重新按当前配置创建）"""
    global _DEFAULT_STORE
    if _DEFAULT_STORE is not None:
        try:
            _DEFAULT_STORE.close()
        except Exception:
            pass
    _DEFAULT_STORE = None
