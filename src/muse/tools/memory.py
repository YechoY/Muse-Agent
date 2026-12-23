"""v4 记忆工具：先找原文与长期记忆，再以原文证据写入、纠正、反思和遗忘。

工具只暴露模型可以调用的薄入口：写入走 ``MemoryService``，原始对话走
``EpisodeRecorder``；不直接把 SQL 或未验证的模型猜测写进长期记忆。
参数仍只用 str/int/float/bool，方便 ``tool.py`` 从签名生成 schema。
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import json

from muse.core.capabilities import Capability
from muse.core.tool import tool
from muse.memory.episodes import (
    EpisodeMessage,
    EpisodeRecorder,
    search_episodes,
)
from muse.memory.kinds import MEMORY_KINDS, validate_kind
from muse.memory.models import STATUS_ACTIVE, STATUS_DISPUTED
from muse.memory.recall_assembly import _render, assemble_memory_context
from muse.memory.service import EvidenceRef, MemoryService
from muse.memory.store import get_store

_KIND_ALIASES = {
    "profile": "identity",
    "reflection": "insight",
    "event": "fact",
}


def _normalize_search_kind(kind: str) -> str | None:
    """把搜索过滤词归一；空/all 表示不过滤，episode 是单独的原文通道。"""
    k = (kind or "").strip().lower()
    if k in {"", "all", "any", "*", "memory", "semantic"}:
        return None
    if k in {"episode", "episodes", "raw", "对话", "原文"}:
        return "episode"
    k = _KIND_ALIASES.get(k, k)
    return validate_kind(k)


def _parse_time_range(value: str) -> tuple[str | None, str | None]:
    """解析 UTC 的 ``start..end`` 或单日；返回可比较的 ISO 上下界。"""

    raw = (value or "").strip()
    if not raw:
        return None, None
    if ".." in raw:
        parts = raw.split("..", 1)
        if not parts[0].strip() or not parts[1].strip():
            raise ValueError("time_range 需要写成 start..end")
        start_raw, end_raw = parts[0].strip(), parts[1].strip()
    else:
        start_raw = end_raw = raw

    def one_bound(text: str, *, end: bool) -> str:
        if len(text) == 10 and text[4] == "-" and text[7] == "-":
            try:
                dt = datetime.strptime(text, "%Y-%m-%d").replace(tzinfo=timezone.utc)
            except ValueError as exc:
                raise ValueError(f"time_range 日期不合法：{text}") from exc
            if end:
                dt = dt.replace(hour=23, minute=59, second=59, microsecond=999999)
            return dt.isoformat()
        from muse.memory.pipeline import _parse_iso

        return _parse_iso(text, field="time_range").astimezone(timezone.utc).isoformat()

    start = one_bound(start_raw, end=False)
    end = one_bound(end_raw, end=True)
    if start > end:
        raise ValueError("time_range 的起点晚于终点")
    return start, end


def _open_user_messages(store) -> list[EpisodeMessage]:
    """只从当前未封存的 Episode 取用户原话，用来给本轮工具操作做证据。"""
    recorder = EpisodeRecorder(store)
    messages: list[EpisodeMessage] = []
    for episode in recorder.list_episodes(status="open", limit=30):
        for message in reversed(recorder.messages(episode.id)):
            if message.role != "user" or message.sensitivity != "normal":
                continue
            messages.append(message)
            if len(messages) >= 30:
                break
        if len(messages) >= 30:
            break
    messages.sort(key=lambda m: m.effective_time or "", reverse=True)
    return messages


def _evidence_for_quote(store, quote: str = "") -> EvidenceRef:
    """把证据固定在最近的一条用户原话；引文必须能在原文里逐字核对。"""
    messages = _open_user_messages(store)
    if not messages:
        raise ValueError("没有找到当前未封存的用户消息，无法生成可核对证据")
    wanted = " ".join((quote or "").split())
    if wanted:
        for message in messages:
            if wanted in " ".join(message.content.split()):
                return EvidenceRef(message_id=message.message_id, quote=quote)
        raise ValueError("evidence_quote 不在当前未封存的用户消息中，请原文引用用户的话")
    message = messages[0]
    return EvidenceRef(message_id=message.message_id, quote=message.content)


def _item_stamp(item) -> str:
    return item.valid_from or item.created_at or ""


@tool(capabilities=(Capability.READ,))
def memory_search(
    query: str = "",
    kind: str = "",
    time_range: str = "",
    limit: int = 8,
) -> str:
    """查找长期记忆和原始对话。query 可为关键词/问题/空串；kind 留空查全部，可选 identity/preference/fact/insight/appraisal，或 episode(只查原文)；time_range 可写 2026-12-20..2026-12-21 或单个日期（UTC）；limit 1~20。返回中 [mem_] 是带证据的长期记忆，[ep_] 是待核对的原始对话（原文不是已确认事实）。引用有冲突(disputed)的条目之前先向用户澄清。"""
    try:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 20:
            return "limit 必须是 1~20 的整数"
        kind_filter = _normalize_search_kind(kind)
        start, end = _parse_time_range(time_range)
    except ValueError as exc:
        return f"搜索参数有误：{exc}"

    store = get_store()
    q = (query or "").strip()
    sections: list[str] = []

    if kind_filter != "episode":
        # 统一用同一个隐私感知装配器：默认只看 active/disputed 且 normal 敏感级，
        # 再按 kind / 时间过滤；不直接暴露 SQL 或 internal score。
        ctx = assemble_memory_context(
            q,
            top_k=max(limit * 4, 24),
            store=store,
            touch=False,
            max_chars=10_000_000,
            pinned_limit=0,
        )
        candidates = [*ctx.relevant, *ctx.disputed]
        if kind_filter is not None:
            candidates = [c for c in candidates if c.kind == kind_filter]
        if start is not None or end is not None:
            candidates = [
                c
                for c in candidates
                if (start is None or _item_stamp(c.item) >= start)
                and (end is None or _item_stamp(c.item) <= end)
            ]
        if candidates:
            sections.append(
                "语义记忆（带证据；disputed 表示有待澄清的冲突）：\n"
                + "\n".join(_render(candidate) for candidate in candidates[:limit])
            )

    if kind_filter in {None, "episode"}:
        try:
            hits = search_episodes(
                store, q, start=start, end=end, limit=limit
            )
        except ValueError as exc:
            return f"搜索参数有误：{exc}"
        if hits:
            lines = []
            for hit in hits:
                message = hit.message
                text = " ".join((message.content or "").split())
                if len(text) > 300:
                    text = text[:297] + "…"
                lines.append(
                    f"- [{hit.episode.id}] {message.effective_time or '时间未知'}｜"
                    f"{message.role}｜{message.message_id}：{text}"
                )
            sections.append(
                "原始对话（原文，不等同于已验证事实；用 memory_get(episode_id) 查看完整时间线）：\n"
                + "\n".join(lines)
            )

    if not sections:
        return "没有找到相关记忆或原始对话。"
    return "\n\n".join(sections)


@tool(capabilities=(Capability.READ,))
def memory_get(id: str) -> str:
    """查看一条记忆或一个 Episode 的完整记录。记忆返回证据、链接、状态、有效期与变更历史；Episode 返回整段原始时间线。敏感级不是 normal 的内容默认不返回。"""
    store = get_store()
    target = (id or "").strip()
    if not target:
        return "id 不能为空"

    if target.startswith("ep_"):
        recorder = EpisodeRecorder(store)
        episode = recorder.get_episode(target)
        if episode is None:
            return f"没有找到这个 Episode：{target}"
        messages = recorder.messages(target)
        visible = [m for m in messages if m.sensitivity == "normal"]
        payload = dict(asdict(episode))
        payload["messages"] = [asdict(message) for message in visible]
        payload["隐藏消息数"] = len(messages) - len(visible)
        return json.dumps(payload, ensure_ascii=False, indent=2, default=str)

    try:
        service = MemoryService(store)
        service.expire_due()
        detail = service.get(target)
    except (ValueError, KeyError) as exc:
        return f"读取记忆失败：{exc}"
    if detail is None:
        return f"没有找到这条记忆或 Episode：{target}"
    item = detail["item"]
    if item.sensitivity != "normal":
        return f"这条记忆的敏感级为 {item.sensitivity}，默认对话工具不返回其内容。"
    return json.dumps(
        {
            "memory": item.to_dict(),
            "evidence": [asdict(ev) for ev in detail["evidence"]],
            "links": [asdict(link) for link in detail["links"]],
            "history": detail["history"][-30:],
        },
        ensure_ascii=False,
        indent=2,
        default=str,
    )


@tool(capabilities=(Capability.MEMORY_WRITE,))
def memory_remember(
    content: str,
    kind: str = "fact",
    subject_key: str = "",
    importance: int = 3,
    confidence: float = 0.8,
    evidence_quote: str = "",
    ttl_days: int = 0,
    expires_at: str = "",
    sensitivity: str = "normal",
) -> str:
    """用当前用户原话作证据，写入一条长期记忆。content 是一句完整事实；kind 可选 identity/preference/fact（insight/appraisal 请用 memory_reflect）；subject_key 是单值主题（同主题的新权威值会取代旧值，可并存信息不要共用）；importance 1~5；confidence 0~1；evidence_quote 留空则自动引用当前用户最近一条原话；ttl_days>0 或 expires_at 二选一；不确定的信息不要写成高置信事实。"""
    if ttl_days < 0:
        return "ttl_days 必须 >= 0（0 表示不设置过期）"
    try:
        kind_value = validate_kind(kind)
        if kind_value not in {"identity", "preference", "fact"}:
            return "memory_remember 只用于 identity/preference/fact；insight/appraisal 请用 memory_reflect。"
        store = get_store()
        evidence = _evidence_for_quote(store, evidence_quote)
        service = MemoryService(store)
        result = service.remember(
            content,
            kind=kind_value,
            subject_key=subject_key.strip() or None,
            importance=importance,
            confidence=confidence,
            evidence=evidence,
            ttl_days=ttl_days or None,
            expires_at=expires_at.strip() or None,
            sensitivity=sensitivity,
            source="tool:memory_remember",
        )
    except (ValueError, KeyError) as exc:
        return f"记忆未写入：{exc}"
    return result.message


@tool(capabilities=(Capability.MEMORY_WRITE,))
def memory_correct(
    id: str,
    content: str = "",
    importance: int = 0,
    confidence: float = -1.0,
    evidence_quote: str = "",
) -> str:
    """纠正一条已有记忆（按 id），不原地覆写旧值：写入新版本并保留旧版本与证据。只传要修改的字段；content 是纠正后的正文，importance 1~5（0 不改），confidence 0~1（-1 不改）；evidence_quote 是当前用户纠正原话的逐字引文，留空自动取最近一条用户消息。只有 active/disputed 的记忆可以纠正。"""
    try:
        store = get_store()
        evidence = _evidence_for_quote(store, evidence_quote)
        service = MemoryService(store)
        result = service.correct(
            (id or "").strip(),
            content.strip() or None,
            evidence=evidence,
            source_kind="user_correction",
            confidence=None if confidence is None or confidence < 0 else confidence,
            importance=None if not importance else importance,
            reason="user_corrected",
        )
    except (ValueError, KeyError) as exc:
        return f"纠正未写入：{exc}"
    return result.message


@tool(capabilities=(Capability.MEMORY_WRITE,))
def memory_forget(id: str) -> str:
    """遗忘一条长期记忆（按 id；软删除为 expired 并对依赖它的反思做失效传播）。用户明确要求忘记/删除某条记忆，或信息已过时时调用。Episode 原文不会因此被删除。"""
    try:
        return MemoryService(get_store()).forget((id or "").strip())
    except (ValueError, KeyError) as exc:
        return f"遗忘失败：{exc}"


def _parse_ids(text: str) -> list[str]:
    normalized = (text or "").replace("，", ",").replace("；", ",").replace(";", ",")
    normalized = normalized.replace("\n", ",")
    out: list[str] = []
    for piece in normalized.split(","):
        value = piece.strip()
        if value and value not in out:
            out.append(value)
    return out


@tool(capabilities=(Capability.MEMORY_WRITE,))
def memory_reflect(
    content: str,
    evidence_ids: str = "",
    kind: str = "insight",
    importance: int = 4,
    confidence: float = 0.75,
) -> str:
    """基于已有记忆写一条有证据的洞见/反思(kind=insight)，或记录 Agent 的评价/立场(kind=appraisal)。insight 的 evidence_ids 必须给出至少一条生效记忆 id（逗号分隔），证据被遗忘/过期时这条洞见会自动失效；appraisal 可没有 evidence_ids，但会标明 author=agent，不能冒充客观事实。importance 1~5；confidence 0~1。"""
    k = (kind or "insight").strip().lower()
    if k not in {"insight", "appraisal"}:
        return "kind 只能是 insight 或 appraisal"
    ids = _parse_ids(evidence_ids)
    refs: list[EvidenceRef] = []
    try:
        store = get_store()
        service = MemoryService(store)
        for memory_id in ids:
            detail = service.get(memory_id)
            if detail is None:
                return f"反思未写入：作为依据的记忆不存在：{memory_id}"
            item = detail["item"]
            if item.status != STATUS_ACTIVE:
                return f"反思未写入：依据记忆不处于生效状态：{memory_id}（{item.status}）"
            supports = [ev for ev in detail["evidence"] if ev.relation == "supports"]
            if not supports:
                return f"反思未写入：依据记忆没有可引用的 supports 证据：{memory_id}"
            for ev in supports:
                refs.append(
                    EvidenceRef(
                        message_id=ev.message_id,
                        quote=ev.quote,
                        relation="supports",
                        source_kind=ev.source_kind,
                        observed_at=ev.observed_at,
                        episode_id=ev.episode_id,
                    )
                )
        if k == "insight" and not ids:
            return "反思未写入：insight 需要至少一条生效记忆的 id；只是你的看法请用 kind=appraisal"
        result = service.remember(
            content,
            kind=k,
            importance=importance,
            confidence=confidence,
            evidence=refs or None,
            source="tool:memory_reflect",
            meta={"derived_from": ids} if ids else None,
        )
    except (ValueError, KeyError) as exc:
        return f"反思未写入：{exc}"
    return result.message


@tool(capabilities=(Capability.MEMORY_WRITE,))
def memory_consolidate(scope: str = "") -> str:
    """整理记忆：结算到期条目并汇总当前生效/争议数量、后台抽取任务状态与最近失败原因。不会自动删除原文，也不会把未核实的候选直接写成事实。scope 留空为 default。"""
    store = get_store()
    s = (scope or "").strip() or "default"
    try:
        service = MemoryService(store, scope=s)
        expired = service.expire_due(scope=s)
        all_items = store.list(include_inactive=True, scope=s)
        active = [item for item in all_items if item.status == STATUS_ACTIVE]
        disputed = [item for item in all_items if item.status == STATUS_DISPUTED]
        with store.transaction() as conn:
            rows = conn.execute(
                "SELECT status, COUNT(*) AS n FROM memory_jobs WHERE scope = ? GROUP BY status",
                (s,),
            ).fetchall()
            job_counts = {row["status"]: int(row["n"]) for row in rows}
            failed = conn.execute(
                """SELECT id, type, attempts, last_error FROM memory_jobs
                   WHERE scope = ? AND status = 'failed'
                   ORDER BY updated_at DESC LIMIT 3""",
                (s,),
            ).fetchall()
    except Exception as exc:  # pragma: no cover - 存储损坏是运维错误，需直接反馈给模型
        return f"整理失败：{exc}"
    pending = job_counts.get("pending", 0)
    running = job_counts.get("running", 0)
    failed_count = job_counts.get("failed", 0)
    pieces = [
        f"整理完成：本次结算到期 {len(expired)} 条。",
        f"当前生效 {len(active)} 条，争议 {len(disputed)} 条。",
        f"未完成抽取任务：待处理 {pending}、运行中 {running}、失败 {failed_count}。",
    ]
    if failed:
        pieces.append(
            "最近失败："
            + "；".join(
                f"{row['id']}（{row['type']}，attempts={row['attempts']}）：{row['last_error'] or '无错误信息'}"
                for row in failed
            )
        )
    if pending:
        pieces.append("后台抽取由 muse-memory-worker 或下一次 CLI 对话自动处理。")
    return " ".join(pieces)


@tool(capabilities=(Capability.WRITE,))
def memory_followup(
    memory_id: str,
    at: str,
    title: str = "",
    instructions: str = "",
    approval_policy: str = "default",
) -> str:
    """为一条尚未闭环的长期记忆安排一次主动跟进提醒（例如「下周问用户面试结果」）。memory_id 是已有生效记忆的 id；at 是未来的 ISO-8601 时间（如 2026-12-25T09:00:00+08:00）；title/instructions 可选；任务会在主动引擎下一次 tick 时到期，实际执行仍受审批策略约束。"""
    from muse.memory.followup import schedule_memory_followup
    from muse.proactive.runtime import build_engine

    engine = build_engine()
    try:
        try:
            result = schedule_memory_followup(
                engine,
                memory_id,
                at=at,
                title=title or None,
                instructions=instructions or None,
                approval_policy=approval_policy,
            )
        except ValueError as exc:
            return f"未安排跟进：{exc}"
        state = "已创建" if result["created"] else "已存在"
        return (
            f"{state}跟进任务 {result['task_id']}（goal={result['goal_id']}，"
            f"下次运行：{result['next_run_at']}，状态：{result['status']}）。"
            "用 muse-proactive tick 到点运行，用 muse-proactive inbox 查看通知。"
        )
    finally:
        engine.store.close()


__all__ = [
    "memory_search",
    "memory_get",
    "memory_remember",
    "memory_correct",
    "memory_forget",
    "memory_reflect",
    "memory_consolidate",
    "memory_followup",
]
