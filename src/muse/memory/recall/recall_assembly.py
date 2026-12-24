"""类型感知的记忆装配：常驻画像 + 选择性相关召回。

与 ``recall.py`` 中的旧排序函数不同，这里不把“可信度”“冲突状态”与
“当前是否容易被想起”混成一个分数：

- 只有 active 的记忆能作为普通事实进入上下文；
- disputed 的记忆必须显式展示冲突，等用户澄清，不能挑一个看着顺眼的；
- 只有 ``sensitivity == "normal"`` 的记忆会默认进入模型上下文；
- pinned（身份/稳定偏好）先占稳定前缀，相关项随后，最后按字符预算截断。

本模块只读取存储和可选向量，不调用 LLM。无查询时退化为按激活强度选记忆，
保留旧 ``build_memory_prompt("")`` 的画像式行为。
"""

from __future__ import annotations

import logging
import math
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterable

from muse import config as muse_config
from muse.memory.ingest.episodes import list_evidence
from muse.memory.contracts.kinds import SENSITIVITIES, kind_of
from muse.memory.contracts.models import (
    STATUS_ACTIVE,
    STATUS_DISPUTED,
    MemoryItem,
    MemoryStore,
    Procedure,
    now_iso,
)
from muse.memory.ingest.pipeline import DEFAULT_SCOPE, _parse_iso, expire_due
from muse.memory.storage.tokenize import build_match_query, query_tokens

logger = logging.getLogger(__name__)

_KIND_PRIORITY = {"identity": 5, "preference": 4, "fact": 3, "insight": 2, "appraisal": 1}
_KIND_LABEL = {
    "identity": "身份",
    "preference": "偏好",
    "fact": "事实",
    "insight": "洞见",
    "appraisal": "看法",
}


@dataclass(frozen=True)
class RecallCandidate:
    """一个候选记忆及其可解释的召回信号。"""

    item: MemoryItem
    kind: str
    score: float
    relevance: float
    activation: float
    evidence_count: int = 0
    latest_evidence_at: str | None = None
    disputed: bool = False
    pinned: bool = False
    reasons: tuple[str, ...] = field(default_factory=tuple)

    @property
    def id(self) -> str:
        return self.item.id


@dataclass(frozen=True)
class MemoryContext:
    """一次装配结果；字段可直接用于日志、评测和 UI 检查。"""

    query: str
    pinned: tuple[RecallCandidate, ...]
    relevant: tuple[RecallCandidate, ...]
    disputed: tuple[RecallCandidate, ...]
    dropped: int
    text: str
    dropped_ids: tuple[str, ...] = ()
    procedures: tuple[Procedure, ...] = ()
    quota_dropped: int = 0
    quota_dropped_ids: tuple[str, ...] = ()

    @property
    def procedure_ids(self) -> tuple[str, ...]:
        return tuple(procedure.id for procedure in self.procedures)

    @property
    def items(self) -> tuple[MemoryItem, ...]:
        seen: set[str] = set()
        result: list[MemoryItem] = []
        for candidate in (*self.pinned, *self.relevant, *self.disputed):
            if candidate.id not in seen:
                seen.add(candidate.id)
                result.append(candidate.item)
        return tuple(result)


# 一个轻量类型别名，方便调用方阅读；不在运行时强制。
RecalledMemoryContext = MemoryContext


def _dt(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return _parse_iso(value)
    except (TypeError, ValueError):
        return None


def _normalized(value: str) -> str:
    return " ".join((value or "").lower().split())


def _overlap(
    query_set: set[str],
    text: str,
    query_len: int,
    *,
    long_token_weight: float,
) -> float:
    if not query_set or not query_len:
        return 0.0
    item_tokens = set(query_tokens(text))
    hits = len(query_set & item_tokens)
    if hits == 0:
        return 0.0
    # 查询中较长的词比单字更有判别力。分母仍用完整查询 token 数，
    # 这样“只是碰巧共享一个字”不会拿到很高的相关度。
    weighted_hits = sum(
        1.0 if len(tok) <= 1 else long_token_weight
        for tok in query_set & item_tokens
    )
    return min(1.0, weighted_hits / max(1.0, float(query_len)))


def _cosine(a: list[float], b: list[float]) -> float:
    n = min(len(a), len(b))
    if n == 0:
        return 0.0
    dot = sum(float(a[i]) * float(b[i]) for i in range(n))
    na = math.sqrt(sum(float(a[i]) ** 2 for i in range(n)))
    nb = math.sqrt(sum(float(b[i]) ** 2 for i in range(n)))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def _activation(
    item: MemoryItem,
    now_dt: datetime,
    cfg: Any,
) -> tuple[float, tuple[str, ...]]:
    """“现在容易被想起”的工程近似，不改变事实可信度。"""
    importance = max(0.0, min(1.0, float(item.importance) / 5.0))
    confidence = max(0.0, min(1.0, float(item.confidence)))
    ref = _dt(item.last_used_at) or _dt(item.valid_from) or _dt(item.updated_at) or now_dt
    days = max(0.0, (now_dt - ref).total_seconds() / 86400.0)
    recency = math.exp(-days / cfg.recency_tau_days)
    frequency = min(
        1.0,
        math.log1p(max(0, int(item.access_count))) / math.log1p(cfg.frequency_cap),
    )
    score = max(
        0.0,
        min(
            1.0,
            cfg.importance_weight * importance
            + cfg.confidence_weight * confidence
            + cfg.recency_weight * recency
            + cfg.frequency_weight * frequency,
        ),
    )
    reasons = tuple(
        part
        for part, flag in (
            ("importance", importance >= cfg.importance_threshold),
            ("confidence", confidence >= cfg.confidence_threshold),
            ("recent", days <= cfg.recent_days),
            ("used", item.access_count >= cfg.used_min_access_count),
        )
        if flag
    )
    return score, reasons


def _evidence_stats(store: MemoryStore, memory_id: str) -> tuple[int, str | None]:
    try:
        rows = list_evidence(store, memory_id)
    except Exception:  # 旧/最小 MemoryStore 实现可能没有证据表；召回不应崩溃
        return 0, None
    when = [row.observed_at or row.created_at for row in rows if row.observed_at or row.created_at]
    return len(rows), (max(when) if when else None)


def _is_visible(item: MemoryItem, *, now_dt: datetime, allowed: frozenset[str]) -> bool:
    if (item.sensitivity or "normal") not in allowed:
        return False
    if item.expires_at:
        dt = _dt(item.expires_at)
        if dt is not None and dt <= now_dt:
            return False
    if item.valid_from:
        dt = _dt(item.valid_from)
        if dt is not None and dt > now_dt:
            return False
    if item.valid_to:
        dt = _dt(item.valid_to)
        if dt is not None and dt <= now_dt:
            return False
    return True


def _rank_key(candidate: RecallCandidate) -> tuple[float, int, str]:
    return (candidate.score, candidate.item.importance, candidate.id)


def _pinned_sort_key(candidate: RecallCandidate) -> tuple[int, int, str]:
    # 前缀只跟稳定属性有关，不跟 last_used_at/updated_at 走，利于提示缓存命中。
    return (
        _KIND_PRIORITY.get(candidate.kind, 0),
        int(candidate.item.importance),
        candidate.id,
    )


def _render(
    candidate: RecallCandidate,
    *,
    compact: bool | None = None,
) -> str:
    """渲染记忆卡；默认只给摘要，完整正文/证据由 ``memory_get`` 提供。"""
    item = candidate.item
    disclosure = muse_config.CONFIG.memory.recall.disclosure
    if compact is None:
        compact = bool(disclosure.enabled)
    parts = [
        f"[{item.id}]",
        _KIND_LABEL.get(candidate.kind, candidate.kind),
        f"重要度={item.importance}",
        f"可信度={float(item.confidence):.2f}",
        f"证据={candidate.evidence_count}条",
    ]
    if candidate.latest_evidence_at:
        parts.append(f"证据日期={candidate.latest_evidence_at[:10]}")
    if candidate.disputed or item.status == STATUS_DISPUTED:
        parts.append("状态=disputed（存在冲突，引用前须向用户澄清）")
    if item.subject:
        parts.append(f"主题={item.subject}")
    if item.expires_at:
        parts.append(f"到期={item.expires_at[:10]}")
    content = " ".join((item.content or "").split())
    if compact and len(content) > disclosure.content_max_chars:
        limit = max(1, int(disclosure.content_max_chars))
        content = content[: max(1, limit - 1)].rstrip() + "…"
    return "- " + "｜".join(parts) + "：" + content


def _subject_quota_key(item: MemoryItem) -> str | None:
    """同主题限流的归一键；没有主题的普通条目不受主题配额约束。"""
    raw = item.subject_key or item.subject or ""
    key = " ".join(raw.strip().lower().split())
    return key or None


def _select_with_quotas(
    candidates: list[RecallCandidate],
    top_k: int,
    *,
    quota_cfg: Any,
) -> tuple[list[RecallCandidate], tuple[str, ...]]:
    """按全局分数选，但限制每个类型与每个主题的席位数。

    未配置的类型不设上限；空出的席位不强行回填，避免单类/单话题再次
    挤满上下文。被配额挡下的 id 单列，便于观测，不改变任何记忆状态。
    """
    if top_k <= 0:
        return [], ()
    by_kind: Counter[str] = Counter()
    by_subject: Counter[str] = Counter()
    selected: list[RecallCandidate] = []
    blocked: list[str] = []
    for candidate in candidates:
        cap = int(quota_cfg.kind_caps.get(candidate.kind, top_k))
        if by_kind[candidate.kind] >= cap:
            blocked.append(candidate.id)
            continue
        subject = _subject_quota_key(candidate.item)
        if (
            subject
            and quota_cfg.per_subject_cap > 0
            and by_subject[subject] >= quota_cfg.per_subject_cap
        ):
            blocked.append(candidate.id)
            continue
        selected.append(candidate)
        by_kind[candidate.kind] += 1
        if subject:
            by_subject[subject] += 1
        if len(selected) >= top_k:
            break
    return selected, tuple(blocked)


def _budgeted_text(
    pinned: list[RecallCandidate],
    relevant: list[RecallCandidate],
    disputed: list[RecallCandidate],
    *,
    max_chars: int,
    header: str,
) -> tuple[str, list[RecallCandidate], list[RecallCandidate], list[RecallCandidate]]:
    """先 pinned 后相关；每个被选中的组仍保留内部排序。"""
    if max_chars <= 0:
        return "", [], [], []
    lines: list[str] = []
    kept_pinned: list[RecallCandidate] = []
    kept_relevant: list[RecallCandidate] = []
    kept_disputed: list[RecallCandidate] = []

    def room(for_line: str) -> bool:
        body = "\n".join(lines + [for_line])
        total = len(header) + (1 if body else 0) + len(body)
        return total <= max_chars

    for c in [*pinned, *relevant]:
        line = _render(c)
        if not room(line):
            continue
        lines.append(line)
        if c.pinned:
            kept_pinned.append(c)
        else:
            kept_relevant.append(c)

    # 冲突永远放在活跃事实之后，但用同一份预算，且显式标状态。
    for c in disputed:
        line = _render(c)
        if not room(line):
            continue
        lines.append(line)
        kept_disputed.append(c)

    if not lines:
        return "", [], [], []
    if len(header) > max_chars:
        return header[:max_chars], [], [], []
    text = header + ("\n" + "\n".join(lines) if lines else "")
    return text, kept_pinned, kept_relevant, kept_disputed


def assemble_memory_context(
    query: str,
    *,
    top_k: int | None = None,
    scope: str = DEFAULT_SCOPE,
    store: MemoryStore | None = None,
    embedder: Any = None,
    now: str | None = None,
    touch: bool = False,
    max_chars: int | None = None,
    pinned_limit: int | None = None,
    allowed_sensitivities: Iterable[str] | None = None,
    use_quotas: bool | None = None,
) -> MemoryContext:
    """读取当前 scope 的记忆并组装成可直接注入 system prompt 的文本。

    ``embedder`` 只做可选的查询相似度；没有向量时只走 FTS/词重叠。向量
    查询失败同样不会阻塞主流程。默认只读取 ``normal`` 敏感级的记忆。
    """
    from muse.memory.storage.store import get_store

    store = store or get_store()
    now_s = now or now_iso()
    now_dt = _parse_iso(now_s, field="now")
    memory_cfg = muse_config.CONFIG.memory
    recall_cfg = memory_cfg.recall
    activation_cfg = recall_cfg.activation
    relevance_cfg = recall_cfg.relevance
    ranking_cfg = recall_cfg.ranking
    if top_k is None:
        top_k = int(memory_cfg.top_k)
    if pinned_limit is None:
        pinned_limit = int(memory_cfg.pinned_top_n)
    if max_chars is None:
        max_chars = int(memory_cfg.context_max_chars)
    top_k = max(0, int(top_k))
    pinned_limit = max(0, int(pinned_limit))
    max_chars = max(0, int(max_chars))
    if use_quotas is None:
        use_quotas = bool(recall_cfg.quota.enabled)

    if allowed_sensitivities is None:
        allowed = frozenset(recall_cfg.allowed_sensitivities)
    else:
        allowed = frozenset(allowed_sensitivities)
        unknown = allowed - SENSITIVITIES
        if unknown:
            raise ValueError(f"不支持的 sensitivity：{sorted(unknown)}")

    # TTL 到期项先走 v3/v4 的失效传播，再装配；explicit now 让测试可复现。
    expire_due(scope=scope, store=store, now=now_s)

    rows = store.list(include_inactive=True, scope=scope)
    visible = [m for m in rows if _is_visible(m, now_dt=now_dt, allowed=allowed)]
    active = [m for m in visible if m.status == STATUS_ACTIVE]
    active_by_id = {m.id: m for m in active}
    disputed_all = [m for m in visible if m.status == STATUS_DISPUTED]

    q = (query or "").strip()
    q_norm = _normalized(q)
    q_tokens = query_tokens(q) if q else []
    q_set = set(q_tokens)
    query_len = max(1, len(q_tokens))

    # 先选 pinned；它不参与随查询变化的排序。选择时沿用 v3 的 importance/updated_at，
    # 避免旧 profile/评测行为突然换人；展示顺序另用稳定键。
    pin_pool = [
        m
        for m in active
        if kind_of(m) in set(recall_cfg.pinnable_kinds)
        and int(m.importance) >= recall_cfg.pinned_min_importance
    ]
    pin_pool.sort(key=lambda m: (int(m.importance), m.updated_at or ""), reverse=True)
    pinned_ids = {m.id for m in pin_pool[:pinned_limit]}

    fts_scores: dict[str, float] = {}
    vector_scores: dict[str, float] = {}
    if q:
        if q_tokens:
            try:
                hits = store.fts_search(
                    build_match_query(q),
                    scope=scope,
                    limit=max(
                        recall_cfg.fts_min_candidates,
                        top_k * recall_cfg.fts_top_k_factor,
                        pinned_limit * recall_cfg.fts_pinned_factor,
                    ),
                )
            except Exception:
                hits = []
            for rank, item in enumerate(hits, start=1):
                if item.id in active_by_id:
                    fts_scores[item.id] = 1.0 / math.sqrt(float(rank))
        if embedder is not None:
            try:
                if hasattr(embedder, "embed"):
                    q_vec = embedder.embed(q)
                else:
                    embedded = embedder([q])
                    q_vec = embedded[0] if embedded else None
                if q_vec:
                    model_name = getattr(embedder, "model", "default")
                    for item_id, vec in store.active_embeddings(model=model_name, scope=scope):
                        if item_id not in active_by_id:
                            continue
                        sim = _cosine(q_vec, vec)
                        if sim > 0:
                            vector_scores[item_id] = max(0.0, min(1.0, sim))
            except Exception as exc:  # 向量是增强项，不能拖垮文本召回
                logger.warning("记忆向量召回失败，回退 FTS：%s", exc)

    evidence_stats: dict[str, tuple[int, str | None]] = {}

    def stats(item_id: str) -> tuple[int, str | None]:
        if item_id not in evidence_stats:
            evidence_stats[item_id] = _evidence_stats(store, item_id)
        return evidence_stats[item_id]

    candidates: list[RecallCandidate] = []
    for item in active:
        if item.id in pinned_ids:
            continue
        kind = kind_of(item)
        text = " ".join(x for x in (item.subject or "", item.content or "") if x)
        text_norm = _normalized(text)
        overlap = (
            _overlap(
                q_set,
                text,
                query_len,
                long_token_weight=relevance_cfg.lexical_long_token_weight,
            )
            if q
            else 0.0
        )
        subject_bonus = bool(
            q_norm
            and (
                (item.subject and _normalized(item.subject) in q_norm)
                or (item.subject_key and item.subject_key.lower() in q_norm)
            )
        )
        exact_bonus = bool(q_norm and (q_norm in text_norm or text_norm in q_norm))
        if q:
            # FTS 命中或足够高的词重叠进入候选集合；向量仅作加分。
            if not (
                item.id in fts_scores
                or item.id in vector_scores
                or overlap >= relevance_cfg.candidate_min_overlap
                or subject_bonus
                or exact_bonus
            ):
                continue
        activation, activation_reasons = _activation(
            item, now_dt, activation_cfg
        )
        count, latest = stats(item.id)
        evidence_strength = min(
            1.0, math.log1p(count) / math.log1p(ranking_cfg.evidence_cap)
        )
        relevance = 0.0
        if q:
            relevance = min(
                relevance_cfg.max_score,
                relevance_cfg.fts_weight * fts_scores.get(item.id, 0.0)
                + relevance_cfg.lexical_weight * overlap
                + relevance_cfg.vector_weight * vector_scores.get(item.id, 0.0)
                + (relevance_cfg.subject_bonus if subject_bonus else 0.0)
                + (relevance_cfg.exact_bonus if exact_bonus else 0.0),
            )
        score = (
            ranking_cfg.relevance_weight * relevance
            + ranking_cfg.activation_weight * activation
            + ranking_cfg.evidence_weight * evidence_strength
        )
        if not q:
            score = activation
        reasons = list(activation_reasons)
        if item.id in fts_scores:
            reasons.append("fts")
        if overlap >= relevance_cfg.candidate_min_overlap:
            reasons.append("lexical_overlap")
        if item.id in vector_scores:
            reasons.append("vector")
        if subject_bonus:
            reasons.append("subject")
        if exact_bonus:
            reasons.append("exact_phrase")
        candidates.append(
            RecallCandidate(
                item=item,
                kind=kind,
                score=round(float(score), 6),
                relevance=round(float(relevance), 6),
                activation=round(float(activation), 6),
                evidence_count=count,
                latest_evidence_at=latest,
                pinned=False,
                reasons=tuple(reasons),
            )
        )

    candidates.sort(key=lambda c: (_rank_key(c), c.id), reverse=True)
    if use_quotas:
        selected, quota_dropped_ids = _select_with_quotas(
            candidates, top_k, quota_cfg=recall_cfg.quota
        )
    else:
        selected = candidates[:top_k]
        quota_dropped_ids = ()

    # 冲突项即使没命中 FTS 也不能被藏起来：按主题/词重叠挑出相关冲突，
    # 与 active 冲突分别展示，最多也占 top_k 的一部分。
    disputed_selected: list[RecallCandidate] = []
    for item in disputed_all:
        kind = kind_of(item)
        text = " ".join(x for x in (item.subject or "", item.content or "") if x)
        overlap = (
            _overlap(
                q_set,
                text,
                query_len,
                long_token_weight=relevance_cfg.lexical_long_token_weight,
            )
            if q
            else 0.0
        )
        relevant = (not q) or overlap > 0 or item.id in fts_scores or item.id in vector_scores
        if not relevant:
            continue
        activation, reasons = _activation(item, now_dt, activation_cfg)
        count, latest = stats(item.id)
        relevance = relevance_cfg.disputed_lexical_weight * overlap if q else 0.0
        score = (
            ranking_cfg.disputed_relevance_weight * relevance
            + ranking_cfg.disputed_activation_weight * activation
        )
        disputed_selected.append(
            RecallCandidate(
                item=item,
                kind=kind,
                score=round(float(score), 6),
                relevance=round(float(relevance), 6),
                activation=round(float(activation), 6),
                evidence_count=count,
                latest_evidence_at=latest,
                disputed=True,
                reasons=tuple([*reasons, "disputed"]),
            )
        )
    disputed_selected.sort(key=lambda c: (_rank_key(c), c.id), reverse=True)
    disputed_selected = (
        disputed_selected[: min(top_k, ranking_cfg.disputed_top_k_cap)]
        if top_k and ranking_cfg.disputed_top_k_cap > 0
        else []
    )

    pinned_candidates: list[RecallCandidate] = []
    for item in active:
        if item.id not in pinned_ids:
            continue
        kind = kind_of(item)
        activation, reasons = _activation(item, now_dt, activation_cfg)
        count, latest = stats(item.id)
        pinned_candidates.append(
            RecallCandidate(
                item=item,
                kind=kind,
                score=round(float(activation), 6),
                relevance=0.0,
                activation=round(float(activation), 6),
                evidence_count=count,
                latest_evidence_at=latest,
                pinned=True,
                reasons=tuple([*reasons, "pinned"]),
            )
        )
    pinned_candidates.sort(key=_pinned_sort_key, reverse=True)

    header = recall_cfg.header
    disclosure = recall_cfg.disclosure
    if disclosure.enabled and disclosure.hint.strip():
        header = header.rstrip() + "\n" + disclosure.hint.strip()
    text, kept_pinned, kept_relevant, kept_disputed = _budgeted_text(
        pinned_candidates,
        selected,
        disputed_selected,
        max_chars=max_chars,
        header=header,
    )
    kept_ids = {c.id for c in (*kept_pinned, *kept_relevant, *kept_disputed)}
    all_selected = [*pinned_candidates, *selected, *disputed_selected]
    dropped_ids = tuple(c.id for c in all_selected if c.id not in kept_ids)

    # 程序记忆仅作为当前任务的建议候选，不参与“事实真值”的判断，也不
    # 与语义记忆争抢 pinned 前缀。无查询时不主动注入；只展示已获批的
    # active 版本，且仍受剩余字符预算和敏感级约束。
    recalled_procedures: tuple[Procedure, ...] = ()
    if q and top_k > 0 and recall_cfg.procedure_top_k > 0:
        try:
            from muse.memory.evolution.procedures import ProcedureService, procedure_card

            candidates_for_procedures = ProcedureService(
                store=store, scope=scope
            ).search_procedures(
                q,
                limit=int(recall_cfg.procedure_top_k),
                allowed_sensitivities=allowed,
            )
            if candidates_for_procedures:
                prefix = str(recall_cfg.procedure_header or "").strip()
                separator = "\n" if text and prefix else ""
                available = max_chars - len(text) - len(separator)
                if prefix and available > len(prefix) + 1:
                    lines: list[str] = []
                    kept_procedures: list[Procedure] = []
                    for procedure in candidates_for_procedures:
                        evidence = list_evidence(
                            store, procedure.id, target_kind="procedure"
                        )
                        line = procedure_card(
                            procedure,
                            evidence_count=len(evidence),
                            max_chars=int(memory_cfg.procedures.max_card_chars),
                        )
                        candidate_text = "\n".join([*lines, line])
                        if len(prefix) + 1 + len(candidate_text) > available:
                            break
                        lines.append(line)
                        kept_procedures.append(procedure)
                    if lines:
                        block = prefix + "\n" + "\n".join(lines)
                        text = text + separator + block
                        recalled_procedures = tuple(kept_procedures)
        except Exception:
            # 程序记忆是增强项，失败不能阻塞语义记忆召回。
            logger.warning("程序记忆召回失败，已跳过", exc_info=True)

    context = MemoryContext(
        query=q,
        pinned=tuple(kept_pinned),
        relevant=tuple(kept_relevant),
        disputed=tuple(kept_disputed),
        dropped=len(dropped_ids),
        text=text,
        dropped_ids=dropped_ids,
        procedures=recalled_procedures,
        quota_dropped=len(quota_dropped_ids),
        quota_dropped_ids=quota_dropped_ids,
    )
    if touch and context.relevant:
        try:
            store.touch(
                [c.id for c in context.relevant if not c.disputed and c.item.status == STATUS_ACTIVE],
                when=now_s,
            )
        except Exception:
            logger.debug("touch recall hits failed", exc_info=True)
    return context


def recall_context(*args: Any, **kwargs: Any) -> MemoryContext:
    """``assemble_memory_context`` 的语义化别名。"""
    return assemble_memory_context(*args, **kwargs)


__all__ = [
    "MemoryContext",
    "RecalledMemoryContext",
    "RecallCandidate",
    "assemble_memory_context",
    "recall_context",
]
