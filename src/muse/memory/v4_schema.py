"""v4 memory schema fragments.

Kept separate from the store implementation so a different storage backend can
reuse the same table contract, and later migrations can append to the ordered
column map instead of burying DDL inside service code.
"""

from __future__ import annotations


# Appended to memory_items in this order. Existing rows receive safe defaults;
# v4 code always writes kind explicitly.
V4_ITEM_COLUMNS: dict[str, str] = {
    "kind": "TEXT NOT NULL DEFAULT ''",
    "subject_key": "TEXT",
    "valid_from": "TEXT",
    "valid_to": "TEXT",
    "sensitivity": "TEXT NOT NULL DEFAULT 'normal'",
}


V4_INDEX_SQL = """
CREATE INDEX IF NOT EXISTS idx_memory_scope_kind
    ON memory_items(scope, kind, status);
CREATE INDEX IF NOT EXISTS idx_memory_subject_key
    ON memory_items(scope, subject_key, status);
"""


V4_TABLES_SQL = """
CREATE TABLE IF NOT EXISTS episodes (
    id           TEXT PRIMARY KEY,
    scope        TEXT NOT NULL,
    session_id   TEXT NOT NULL,
    started_at   TEXT NOT NULL,
    ended_at     TEXT,
    summary      TEXT NOT NULL DEFAULT '',
    status       TEXT NOT NULL DEFAULT 'open',
    content_hash TEXT,
    meta         TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_episodes_scope_status
    ON episodes(scope, status, started_at);

CREATE TABLE IF NOT EXISTS episode_messages (
    message_id  TEXT PRIMARY KEY,
    episode_id  TEXT NOT NULL REFERENCES episodes(id) ON DELETE CASCADE,
    seq         INTEGER NOT NULL,
    role        TEXT NOT NULL,
    actor_id    TEXT,
    content     TEXT NOT NULL DEFAULT '',
    occurred_at TEXT,
    recorded_at TEXT NOT NULL,
    tool_name   TEXT,
    sensitivity TEXT NOT NULL DEFAULT 'normal',
    meta        TEXT NOT NULL DEFAULT '{}',
    UNIQUE(episode_id, seq)
);
CREATE INDEX IF NOT EXISTS idx_episode_messages_episode
    ON episode_messages(episode_id, seq);
CREATE INDEX IF NOT EXISTS idx_episode_messages_occurred
    ON episode_messages(episode_id, occurred_at);

CREATE TABLE IF NOT EXISTS memory_evidence (
    id          TEXT PRIMARY KEY,
    target_kind TEXT NOT NULL,
    target_id   TEXT NOT NULL,
    episode_id  TEXT NOT NULL REFERENCES episodes(id) ON DELETE CASCADE,
    message_id  TEXT NOT NULL REFERENCES episode_messages(message_id) ON DELETE CASCADE,
    quote       TEXT NOT NULL,
    source_kind TEXT NOT NULL,
    relation    TEXT NOT NULL DEFAULT 'supports',
    observed_at TEXT,
    created_at  TEXT NOT NULL,
    meta        TEXT NOT NULL DEFAULT '{}',
    UNIQUE(target_kind, target_id, message_id, quote, relation)
);
CREATE INDEX IF NOT EXISTS idx_evidence_target
    ON memory_evidence(target_kind, target_id, relation);
CREATE INDEX IF NOT EXISTS idx_evidence_episode
    ON memory_evidence(episode_id, message_id);

CREATE TABLE IF NOT EXISTS memory_links (
    id                  TEXT PRIMARY KEY,
    scope               TEXT NOT NULL,
    from_kind           TEXT NOT NULL,
    from_id             TEXT NOT NULL,
    to_kind             TEXT NOT NULL,
    to_id               TEXT NOT NULL,
    relation            TEXT NOT NULL,
    relation_confidence REAL NOT NULL DEFAULT 1.0,
    activation_weight   REAL NOT NULL DEFAULT 1.0,
    created_at          TEXT NOT NULL,
    updated_at          TEXT NOT NULL,
    meta                TEXT NOT NULL DEFAULT '{}',
    UNIQUE(scope, from_kind, from_id, to_kind, to_id, relation)
);
CREATE INDEX IF NOT EXISTS idx_links_from
    ON memory_links(scope, from_kind, from_id, relation);
CREATE INDEX IF NOT EXISTS idx_links_to
    ON memory_links(scope, to_kind, to_id, relation);

CREATE TABLE IF NOT EXISTS memory_jobs (
    id           TEXT PRIMARY KEY,
    type         TEXT NOT NULL,
    scope        TEXT NOT NULL,
    target_id    TEXT,
    dedupe_key   TEXT,
    status       TEXT NOT NULL DEFAULT 'pending',
    attempts     INTEGER NOT NULL DEFAULT 0,
    max_attempts INTEGER NOT NULL DEFAULT 3,
    run_after    TEXT NOT NULL,
    locked_at    TEXT,
    worker_id    TEXT,
    lease_until  TEXT,
    claim_token  TEXT,
    last_error   TEXT,
    created_at   TEXT NOT NULL,
    updated_at   TEXT NOT NULL,
    meta         TEXT NOT NULL DEFAULT '{}'
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_jobs_dedupe
    ON memory_jobs(scope, dedupe_key) WHERE dedupe_key IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_jobs_due
    ON memory_jobs(status, run_after, created_at);
"""
