"""程序记忆（SOP）的写入、审阅与检索。

程序记忆是“怎么做”的建议，不是可自动执行的技能：``draft`` 需要由人/审批
入口确认后才变成 ``active``；``active`` 只表示可被召回参考，不授予工具权限。
每个版本都保留原文证据与审计历史，不把一次成功经历直接变成永久规则。

SQL 只在本模块和 ``repository.py``/``episodes.py`` 的数据访问函数中出现，
工具层只调用这里的方法。阈值与召回预算全部来自 ``config.memory.procedures``。
"""

from __future__ import annotations

import json
import secrets
from collections.abc import Iterable, Mapping
from typing import Any

from muse import config as muse_config
from muse.memory.ingest.episodes import MemoryEvidence, list_evidence, list_links
from muse.memory.contracts.kinds import SENSITIVITIES, validate_sensitivity
from muse.memory.contracts.models import (
    PROCEDURE_ACTIVE,
    PROCEDURE_DRAFT,
    PROCEDURE_RETIRED,
    Procedure,
    now_iso,
)
from muse.memory.ingest.service import EvidenceRef, MemoryService
from muse.memory.storage.store import get_store
from muse.memory.storage.tokenize import index_keywords, query_tokens


def _new_procedure_id() -> str:
    return "proc_" + secrets.token_hex(6)


def _json(value: Any, default: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value) if value else default
        except (TypeError, ValueError):
            return default
    if value is None:
        return default
    return value


def _row_to_procedure(row: Any) -> Procedure:
    known = set(Procedure.__dataclass_fields__)
    data = {key: row[key] for key in row.keys() if key in known}
    data["meta"] = _json(data.get("meta"), {})
    return Procedure(**data)


def _procedure_scores(procedure: Procedure, query: str) -> float:
    """确定性的词法相关度；仅在服务层排序，不写入事实或可信度。"""
    q = " ".join((query or "").lower().split())
    if not q:
        return 0.0
    query_set = set(query_tokens(q))
    name = " ".join(procedure.name.lower().split())
    when = " ".join(procedure.when_to_use.lower().split())
    body = " ".join(procedure.body_md.lower().split())
    all_tokens = set(query_tokens(" ".join((procedure.name, procedure.when_to_use, procedure.body_md))))
    overlap = len(query_set & all_tokens) / max(1, len(query_set))
    name_hit = 1.0 if q and q in name else 0.0
    when_hit = 1.0 if q and q in when else 0.0
    body_hit = 1.0 if q and q in body else 0.0
    return round(min(1.0, 0.55 * overlap + 0.25 * name_hit + 0.15 * when_hit + 0.05 * body_hit), 6)


def procedure_card(
    procedure: Procedure,
    *,
    evidence_count: int = 0,
    max_chars: int | None = None,
) -> str:
    """一条程序记忆的紧凑卡（搜索/上下文用）；完整步骤用 ``procedure_get``。"""
    limit = int(
        max_chars
        if max_chars is not None
        else muse_config.CONFIG.memory.procedures.max_card_chars
    )
    body = " ".join((procedure.body_md or "").split())
    if limit > 0 and len(body) > limit:
        body = body[: max(0, limit - 1)] + "…"
    when = " ".join((procedure.when_to_use or "").split())
    return (
        f"- [{procedure.id}] {procedure.name}｜v{procedure.version}｜{procedure.status}｜"
        f"成功 {procedure.success_count} / 失败 {procedure.failure_count}｜"
        f"适用：{when}｜步骤摘要：{body}｜证据 {evidence_count}"
    )


class ProcedureService:
    """程序记忆门面；证据校验复用 ``MemoryService`` 的同一套规则。"""

    def __init__(
        self,
        store: Any | None = None,
        *,
        scope: str = "default",
        now: Any = now_iso,
    ) -> None:
        self.store = store or get_store()
        self.scope = scope
        self._now = now if callable(now) else (lambda: now)
        self.memory = MemoryService(self.store, scope=scope, now=self._now)

    def _clock(self) -> str:
        value = self._now()
        return str(value or now_iso())

    @staticmethod
    def _scope(scope: str | None, default: str) -> str:
        return (scope or default or "default").strip() or "default"

    @staticmethod
    def _cfg():
        return muse_config.CONFIG.memory.procedures

    def _validate_text(
        self,
        name: str,
        when_to_use: str,
        body_md: str,
    ) -> tuple[str, str, str]:
        cfg = self._cfg()
        n = str(name or "").strip()
        w = str(when_to_use or "").strip()
        b = str(body_md or "").strip()
        if not n:
            raise ValueError("程序记忆 name 不能为空")
        if not w:
            raise ValueError("程序记忆 when_to_use 不能为空")
        if not b:
            raise ValueError("程序记忆 body_md 不能为空")
        if len(n) > cfg.max_name_chars:
            raise ValueError(f"程序记忆 name 超过 {cfg.max_name_chars} 字符")
        if len(w) > cfg.max_when_to_use_chars:
            raise ValueError(
                f"程序记忆 when_to_use 超过 {cfg.max_when_to_use_chars} 字符"
            )
        if len(b) > cfg.max_body_chars:
            raise ValueError(f"程序记忆 body_md 超过 {cfg.max_body_chars} 字符")
        return n, w, b

    def _keywords(self, name: str, when_to_use: str, body_md: str) -> str:
        return index_keywords("\n".join((name, when_to_use, body_md)))

    def _history(self, procedure_id: str) -> list[dict[str, Any]]:
        with self.store.transaction() as conn:
            rows = conn.execute(
                """SELECT * FROM procedure_history
                   WHERE procedure_id = ? ORDER BY id ASC""",
                (procedure_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    @staticmethod
    def _write_history(
        conn: Any,
        procedure_id: str,
        action: str,
        *,
        before: str | None = None,
        after: str | None = None,
        reason: str | None = None,
        now: str,
    ) -> None:
        conn.execute(
            """INSERT INTO procedure_history
               (procedure_id, action, before, after, reason, changed_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (procedure_id, action, before, after, reason, now),
        )

    def _row(self, procedure_id: str, scope: str) -> Any:
        with self.store.transaction() as conn:
            return conn.execute(
                "SELECT * FROM procedures WHERE id = ? AND scope = ?",
                (procedure_id, scope),
            ).fetchone()

    def _require(self, procedure_id: str, scope: str) -> Procedure:
        row = self._row(procedure_id, scope)
        if row is None:
            raise ValueError(f"程序记忆不存在或不在当前 scope：{procedure_id}")
        return _row_to_procedure(row)

    # ------------------------------------------------------------------ writes

    def propose_procedure(
        self,
        name: str,
        when_to_use: str,
        body_md: str,
        *,
        evidence: EvidenceRef | Mapping[str, Any] | Iterable[Any] | str | None = None,
        evidence_message_id: str | None = None,
        evidence_quote: str | None = None,
        sensitivity: str = "normal",
        scope: str | None = None,
        meta: Mapping[str, Any] | None = None,
        source: str = "procedure_service",
    ) -> Procedure:
        """创建 draft。至少要有一条能逐字核对的 supports 原文证据。"""
        cfg = self._cfg()
        scope = self._scope(scope, self.scope)
        now = self._clock()
        n, w, b = self._validate_text(name, when_to_use, body_md)
        validate_sensitivity(sensitivity)
        refs = MemoryService._coerce_evidence(evidence, evidence_message_id, evidence_quote)
        if len(refs) > cfg.max_evidence:
            raise ValueError(f"程序记忆一次最多接受 {cfg.max_evidence} 条证据")
        with self.store.transaction() as conn:
            resolved = self.memory._resolve_evidence(conn, scope, refs)
            if any(ref.relation != "supports" for ref in resolved):
                raise ValueError("程序记忆证据目前只接受 supports 关系")
            if len(resolved) < cfg.min_evidence:
                raise ValueError(
                    f"程序记忆至少需要 {cfg.min_evidence} 条可核对的 supports 证据"
                )
            pid = _new_procedure_id()
            meta_dict = dict(meta or {})
            meta_dict.setdefault("source", source)
            conn.execute(
                """INSERT INTO procedures
                   (id, scope, name, when_to_use, body_md, version, status,
                    success_count, failure_count, created_at, updated_at,
                    keywords, sensitivity, meta)
                   VALUES (?, ?, ?, ?, ?, 1, ?, 0, 0, ?, ?, ?, ?, ?)""",
                (
                    pid,
                    scope,
                    n,
                    w,
                    b,
                    PROCEDURE_DRAFT,
                    now,
                    now,
                    self._keywords(n, w, b),
                    sensitivity,
                    json.dumps(meta_dict, ensure_ascii=False),
                ),
            )
            for ref in resolved:
                self.memory._insert_evidence(
                    conn, "procedure", pid, ref, now=now
                )
            self._write_history(conn, pid, "proposed", after=PROCEDURE_DRAFT, now=now)
        return self._require(pid, scope)

    # 简短别名，便于调用方使用“动作 + 对象”的写法。
    propose = propose_procedure

    def approve_procedure(
        self, procedure_id: str, *, scope: str | None = None
    ) -> Procedure:
        """人工/审批入口调用：draft → active。重复确认幂等。"""
        cfg = self._cfg()
        scope = self._scope(scope, self.scope)
        now = self._clock()
        with self.store.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM procedures WHERE id = ? AND scope = ?",
                (procedure_id, scope),
            ).fetchone()
            if row is None:
                raise ValueError(f"程序记忆不存在或不在当前 scope：{procedure_id}")
            current = _row_to_procedure(row)
            if current.status == PROCEDURE_ACTIVE:
                return current
            if current.status == PROCEDURE_RETIRED:
                raise ValueError("已退役的程序记忆不能重新启用；请修订/新建版本")
            evidence_count = conn.execute(
                """SELECT COUNT(*) AS n FROM memory_evidence
                   WHERE target_kind = 'procedure' AND target_id = ?
                     AND relation = 'supports'""",
                (procedure_id,),
            ).fetchone()["n"]
            if int(evidence_count) < cfg.min_evidence:
                raise ValueError("程序记忆缺少足够证据，不能 approve")
            conn.execute(
                "UPDATE procedures SET status = ?, updated_at = ? WHERE id = ?",
                (PROCEDURE_ACTIVE, now, procedure_id),
            )
            self._write_history(
                conn,
                procedure_id,
                "approved",
                before=current.status,
                after=PROCEDURE_ACTIVE,
                now=now,
            )
            changed = _row_to_procedure(
                conn.execute(
                    "SELECT * FROM procedures WHERE id = ?", (procedure_id,)
                ).fetchone()
            )
        return changed

    approve = approve_procedure

    def retire_procedure(
        self,
        procedure_id: str,
        *,
        reason: str = "manual_retire",
        scope: str | None = None,
    ) -> Procedure:
        """active/draft → retired；不再注入/搜索，保留审计。"""
        scope = self._scope(scope, self.scope)
        now = self._clock()
        with self.store.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM procedures WHERE id = ? AND scope = ?",
                (procedure_id, scope),
            ).fetchone()
            if row is None:
                raise ValueError(f"程序记忆不存在或不在当前 scope：{procedure_id}")
            current = _row_to_procedure(row)
            if current.status == PROCEDURE_RETIRED:
                return current
            conn.execute(
                "UPDATE procedures SET status = ?, updated_at = ? WHERE id = ?",
                (PROCEDURE_RETIRED, now, procedure_id),
            )
            self._write_history(
                conn,
                procedure_id,
                "retired",
                before=current.status,
                after=PROCEDURE_RETIRED,
                reason=reason,
                now=now,
            )
            changed = _row_to_procedure(
                conn.execute(
                    "SELECT * FROM procedures WHERE id = ?", (procedure_id,)
                ).fetchone()
            )
        return changed

    retire = retire_procedure

    def revise_procedure(
        self,
        procedure_id: str,
        *,
        name: str | None = None,
        when_to_use: str | None = None,
        body_md: str | None = None,
        evidence: EvidenceRef | Mapping[str, Any] | Iterable[Any] | str | None = None,
        evidence_message_id: str | None = None,
        evidence_quote: str | None = None,
        scope: str | None = None,
    ) -> Procedure:
        """生成新版本的 draft，旧版本退休；不改旧记录，不自动批准。"""
        cfg = self._cfg()
        scope = self._scope(scope, self.scope)
        old = self._require(procedure_id, scope)
        if old.status == PROCEDURE_RETIRED:
            raise ValueError("已退役的程序记忆不能修订；请新建")
        n, w, b = self._validate_text(
            old.name if name is None else name,
            old.when_to_use if when_to_use is None else when_to_use,
            old.body_md if body_md is None else body_md,
        )
        refs = MemoryService._coerce_evidence(evidence, evidence_message_id, evidence_quote)
        if not refs:
            refs = [
                EvidenceRef(
                    message_id=ev.message_id,
                    quote=ev.quote,
                    relation=ev.relation,
                    source_kind=ev.source_kind,
                    observed_at=ev.observed_at,
                    meta=dict(ev.meta or {}),
                )
                for ev in list_evidence(self.store, old.id, target_kind="procedure")
            ]
        if len(refs) > cfg.max_evidence:
            raise ValueError(f"程序记忆一次最多接受 {cfg.max_evidence} 条证据")
        now = self._clock()
        with self.store.transaction() as conn:
            resolved = self.memory._resolve_evidence(conn, scope, refs)
            if any(ref.relation != "supports" for ref in resolved):
                raise ValueError("程序记忆证据目前只接受 supports 关系")
            if len(resolved) < cfg.min_evidence:
                raise ValueError("修订后的程序记忆缺少足够证据")
            pid = _new_procedure_id()
            meta = dict(old.meta or {})
            meta["supersedes_id"] = old.id
            conn.execute(
                """INSERT INTO procedures
                   (id, scope, name, when_to_use, body_md, version, status,
                    supersedes_id, success_count, failure_count, created_at,
                    updated_at, keywords, sensitivity, meta)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, 0, ?, ?, ?, ?, ?)""",
                (
                    pid,
                    scope,
                    n,
                    w,
                    b,
                    int(old.version) + 1,
                    PROCEDURE_DRAFT,
                    old.id,
                    now,
                    now,
                    self._keywords(n, w, b),
                    old.sensitivity,
                    json.dumps(meta, ensure_ascii=False),
                ),
            )
            for ref in resolved:
                self.memory._insert_evidence(conn, "procedure", pid, ref, now=now)
            self.memory._add_link(
                conn,
                scope,
                from_kind="procedure",
                from_id=pid,
                to_kind="procedure",
                to_id=old.id,
                relation="supersedes",
                now=now,
            )
            conn.execute(
                "UPDATE procedures SET status = ?, updated_at = ? WHERE id = ?",
                (PROCEDURE_RETIRED, now, old.id),
            )
            self._write_history(
                conn,
                old.id,
                "superseded",
                before=old.status,
                after=PROCEDURE_RETIRED,
                reason=f"revised_by:{pid}",
                now=now,
            )
            self._write_history(conn, pid, "revised", after=PROCEDURE_DRAFT, now=now)
        return self._require(pid, scope)

    revise = revise_procedure

    def record_outcome(
        self,
        procedure_id: str,
        *,
        success: bool,
        scope: str | None = None,
    ) -> Procedure:
        """记录实际使用结果；只统计结果，不据此自动修改或执行流程。"""
        scope = self._scope(scope, self.scope)
        now = self._clock()
        with self.store.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM procedures WHERE id = ? AND scope = ?",
                (procedure_id, scope),
            ).fetchone()
            if row is None:
                raise ValueError(f"程序记忆不存在或不在当前 scope：{procedure_id}")
            current = _row_to_procedure(row)
            if current.status != PROCEDURE_ACTIVE:
                raise ValueError("只有 active 的程序记忆可以记录使用结果")
            field = "success_count" if success else "failure_count"
            conn.execute(
                f"UPDATE procedures SET {field} = {field} + 1, "
                "last_used_at = ?, updated_at = ? WHERE id = ?",
                (now, now, procedure_id),
            )
            self._write_history(
                conn,
                procedure_id,
                "use_success" if success else "use_failure",
                after="success" if success else "failure",
                now=now,
            )
            changed = _row_to_procedure(
                conn.execute(
                    "SELECT * FROM procedures WHERE id = ?", (procedure_id,)
                ).fetchone()
            )
        return changed

    # ------------------------------------------------------------------ reads

    def get_procedure(
        self, procedure_id: str, *, scope: str | None = None
    ) -> dict[str, Any] | None:
        scope = self._scope(scope, self.scope)
        row = self._row(procedure_id, scope)
        if row is None:
            return None
        procedure = _row_to_procedure(row)
        return {
            "procedure": procedure,
            "evidence": list_evidence(self.store, procedure.id, target_kind="procedure"),
            "links": list_links(
                self.store, procedure.id, scope=scope, target_kind="procedure"
            ),
            "history": self._history(procedure.id),
        }

    # 工具/调用方更直接的别名。
    get = get_procedure

    def list_procedures(
        self,
        *,
        scope: str | None = None,
        status: str | None = None,
        limit: int = 50,
    ) -> list[Procedure]:
        scope = self._scope(scope, self.scope)
        allowed = frozenset(self._cfg().allowed_sensitivities)
        marks = ",".join("?" for _ in allowed)
        sql = (
            "SELECT * FROM procedures WHERE scope = ? "
            f"AND sensitivity IN ({marks})"
        )
        params: list[Any] = [scope, *sorted(allowed)]
        if status is not None:
            sql += " AND status = ?"
            params.append(status)
        sql += " ORDER BY updated_at DESC, id ASC LIMIT ?"
        params.append(max(0, int(limit)))
        with self.store.transaction() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [_row_to_procedure(row) for row in rows]

    def search_procedures(
        self,
        query: str = "",
        *,
        scope: str | None = None,
        limit: int = 8,
        allowed_sensitivities: Iterable[str] | None = None,
    ) -> list[Procedure]:
        """只返回 active 且允许进入上下文的程序，不把 draft 当建议注入。"""
        cfg = self._cfg()
        if not cfg.enabled:
            return []
        scope = self._scope(scope, self.scope)
        allowed = (
            frozenset(cfg.allowed_sensitivities)
            if allowed_sensitivities is None
            else frozenset(allowed_sensitivities)
        )
        unknown = allowed - SENSITIVITIES
        if unknown:
            raise ValueError(f"不支持的 sensitivity：{sorted(unknown)}")
        if not allowed or limit <= 0:
            return []
        marks = ",".join("?" for _ in allowed)
        with self.store.transaction() as conn:
            rows = conn.execute(
                f"""SELECT * FROM procedures
                    WHERE scope = ? AND status = ? AND sensitivity IN ({marks})""",
                [scope, PROCEDURE_ACTIVE, *sorted(allowed)],
            ).fetchall()
        procedures = [_row_to_procedure(row) for row in rows]
        q = " ".join((query or "").split())
        if not q:
            procedures.sort(
                key=lambda p: (
                    p.success_count - p.failure_count,
                    p.updated_at,
                    p.id,
                ),
                reverse=True,
            )
            return procedures[: int(limit)]
        scored = [
            (procedure, _procedure_scores(procedure, q)) for procedure in procedures
        ]
        scored = [
            pair for pair in scored if pair[1] >= float(cfg.min_search_score)
        ]
        scored.sort(
            key=lambda pair: (
                pair[1],
                pair[0].success_count - pair[0].failure_count,
                pair[0].updated_at,
                pair[0].id,
            ),
            reverse=True,
        )
        return [pair[0] for pair in scored[: int(limit)]]

    search = search_procedures


__all__ = ["ProcedureService", "procedure_card"]
