"""记忆系统的扩展表结构契约。

单独放在这里，便于其他存储后端复用同一份表契约；以后增加迁移时，只需在
有序字段表中追加，而不是把 DDL 埋进业务服务代码。
"""

from __future__ import annotations


# 按这个顺序追加到 memory_items；已有行会安全地拿到默认值，
# 新代码总是显式写入 kind。
ITEM_COLUMNS: dict[str, str] = {
    "kind": "TEXT NOT NULL DEFAULT ''",
    "subject_key": "TEXT",
    "valid_from": "TEXT",
    "valid_to": "TEXT",
    "sensitivity": "TEXT NOT NULL DEFAULT 'normal'",
}


INDEX_SQL = """
CREATE INDEX IF NOT EXISTS idx_memory_scope_kind
    ON memory_items(scope, kind, status);
CREATE INDEX IF NOT EXISTS idx_memory_subject_key
    ON memory_items(scope, subject_key, status);
"""


TABLES_SQL = """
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

-- 程序记忆：版本化的“怎么做”知识。草稿与已退役项不注入上下文，也不能被
-- 当作可执行权限；活跃性由流程所有者（技能/审批入口）显式确认。
CREATE TABLE IF NOT EXISTS procedures (
    id             TEXT PRIMARY KEY,
    scope          TEXT NOT NULL,
    name           TEXT NOT NULL,
    when_to_use    TEXT NOT NULL,
    body_md        TEXT NOT NULL,
    version        INTEGER NOT NULL DEFAULT 1,
    status         TEXT NOT NULL DEFAULT 'draft',
    supersedes_id  TEXT,
    success_count  INTEGER NOT NULL DEFAULT 0,
    failure_count  INTEGER NOT NULL DEFAULT 0,
    last_used_at   TEXT,
    created_at     TEXT NOT NULL,
    updated_at     TEXT NOT NULL,
    keywords       TEXT NOT NULL DEFAULT '',
    sensitivity    TEXT NOT NULL DEFAULT 'normal',
    meta           TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_procedures_scope_status
    ON procedures(scope, status, updated_at);

CREATE TABLE IF NOT EXISTS procedure_history (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    procedure_id TEXT NOT NULL,
    action       TEXT NOT NULL,
    before       TEXT,
    after        TEXT,
    reason       TEXT,
    changed_at   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_procedure_history
    ON procedure_history(procedure_id, id);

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

-- 抽取器或反思器提出的每个候选都必须可审计，即使 MemoryService 拒绝了它。
-- 记录以 (job_id, candidate_index) 为键，重试同一个任务时更新原行，不会重复插入。
CREATE TABLE IF NOT EXISTS memory_candidates (
    id                TEXT PRIMARY KEY,
    job_id            TEXT NOT NULL,
    scope             TEXT NOT NULL,
    episode_id        TEXT,
    candidate_index   INTEGER NOT NULL,
    kind              TEXT NOT NULL,
    content           TEXT NOT NULL,
    subject_key       TEXT,
    importance        INTEGER,
    confidence        REAL,
    evidence_json     TEXT NOT NULL DEFAULT '[]',
    status            TEXT NOT NULL,
    memory_id         TEXT,
    reason            TEXT,
    model             TEXT NOT NULL DEFAULT '',
    prompt_version    TEXT NOT NULL DEFAULT '',
    schema_version    TEXT NOT NULL DEFAULT '',
    extractor_version TEXT NOT NULL DEFAULT '',
    created_at        TEXT NOT NULL,
    updated_at        TEXT NOT NULL,
    UNIQUE(job_id, candidate_index)
);
CREATE INDEX IF NOT EXISTS idx_candidates_job
    ON memory_candidates(job_id, candidate_index);
CREATE INDEX IF NOT EXISTS idx_candidates_scope_status
    ON memory_candidates(scope, status, updated_at);
"""
