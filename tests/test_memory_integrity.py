"""v4 记忆首批不变量：Episode、原文证据、版本、争议与失效传播。"""

from __future__ import annotations

import shutil
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from muse.memory.ingest.episodes import EpisodeRecorder, episode_content_hash, list_links
from muse.memory.storage.jobs import (
    JobLeaseLostError,
    claim_due_job,
    enqueue_job,
    fail_job,
    finish_job,
    get_job,
    list_jobs,
)
from muse.memory.contracts.models import (
    STATUS_ACTIVE,
    STATUS_DISPUTED,
    STATUS_EXPIRED,
    STATUS_INVALIDATED,
    STATUS_SUPERSEDED,
)
from muse.memory.ingest.service import EvidenceRef, MemoryService
from muse.memory.storage.store import SqliteMemoryStore


class Clock:
    def __init__(self) -> None:
        self.value = "2026-12-22T20:00:00+00:00"

    def __call__(self) -> str:
        return self.value

    def advance(self, seconds: int = 1) -> str:
        current = datetime.fromisoformat(self.value)
        self.value = (current + timedelta(seconds=seconds)).isoformat()
        return self.value


@pytest.fixture
def tmp_path():
    base = Path(__file__).resolve().parent / "_tmp"
    base.mkdir(exist_ok=True)
    d = base / ("v4_" + uuid.uuid4().hex)
    d.mkdir()
    try:
        yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)
        try:
            base.rmdir()
        except OSError:
            pass


@pytest.fixture
def store(tmp_path):
    s = SqliteMemoryStore(tmp_path / "memory" / "memory.db")
    try:
        yield s
    finally:
        s.close()


def _episode(store: SqliteMemoryStore, *, scope: str = "alice", clock: Clock | None = None):
    clock = clock or Clock()
    rec = EpisodeRecorder(store, scope=scope, now=clock)
    ep = rec.ensure_open_episode("s1")
    return rec, ep, clock


def test_episode_append_only_redaction_seal_and_job(store):
    rec, ep, clock = _episode(store)
    assert ep.status == "open"
    assert rec.ensure_open_episode("s1").id == ep.id

    first = rec.append_message(
        ep.id,
        "user",
        "我住在成都。",
        message_id="msg_fixed_1",
        occurred_at="2026-12-22T19:59:00+00:00",
    )
    assert first.seq == 1
    same = rec.append_message(
        ep.id, "user", "我住在成都。", message_id="msg_fixed_1"
    )
    assert same.seq == 1
    assert same.message_id == first.message_id
    with pytest.raises(ValueError, match="message_id"):
        rec.append_message(ep.id, "user", "不同内容", message_id="msg_fixed_1")

    rec.record_messages(
        ep.id,
        [
            {"role": "system", "content": "SYSTEM SECRET"},
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "PRIVATE CHAIN OF THOUGHT",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "clock", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "content": "2026-12-22", "tool_call_id": "call_1"},
        ],
    )
    messages = rec.messages(ep.id)
    assert [m.role for m in messages] == ["user", "assistant", "tool"]
    assert [m.seq for m in messages] == [1, 2, 3]
    assert messages[2].tool_name == "clock"
    assert messages[2].meta["tool_call_id"] == "call_1"
    assert "SYSTEM SECRET" not in str(messages)
    assert "PRIVATE CHAIN OF THOUGHT" not in str(messages)

    clock.advance(30)
    sealed = rec.seal_episode(ep.id, summary="用户说住在成都")
    assert sealed.status == "sealed"
    assert sealed.ended_at == clock.value
    assert sealed.content_hash == episode_content_hash(messages)
    jobs = list_jobs(store, type="extract_episode")
    assert len(jobs) == 1
    assert jobs[0].status == "pending"
    assert jobs[0].target_id == ep.id
    assert jobs[0].meta["content_hash"] == sealed.content_hash

    again = rec.seal_episode(ep.id, summary="不会被覆盖")
    assert again.ended_at == sealed.ended_at
    assert again.summary == "用户说住在成都"
    assert len(list_jobs(store, type="extract_episode")) == 1
    with pytest.raises(ValueError, match="已封存"):
        rec.append_message(ep.id, "user", "封存后还能追加吗")
    assert rec.get_open_episode("s1") is None
    new_ep = rec.ensure_open_episode("s1")
    assert new_ep.id != ep.id


def test_evidence_requires_verbatim_quote_in_same_scope(store):
    rec, ep, clock = _episode(store)
    user_message = rec.append_message(ep.id, "user", "我平时喝黑咖啡，也养了一只叫团子的橘猫。")
    svc = MemoryService(store, scope="alice", now=clock)

    with pytest.raises(ValueError, match="supports"):
        svc.remember("用户喝黑咖啡", kind="preference", subject_key="drink")
    assert svc.list(include_inactive=True) == []

    result = svc.remember(
        "用户喝黑咖啡",
        kind="preference",
        subject_key="drink.coffee",
        evidence=EvidenceRef(user_message.message_id, "平时喝黑咖啡"),
    )
    assert result.action == "added"
    assert result.item.status == STATUS_ACTIVE
    assert result.item.kind == "preference"
    loaded = svc.get(result.item.id)
    assert loaded is not None
    assert len(loaded["evidence"]) == 1
    evidence = loaded["evidence"][0]
    assert evidence.quote == "平时喝黑咖啡"
    assert evidence.message_id == user_message.message_id
    assert evidence.source_kind == "user_statement"
    assert evidence.observed_at == user_message.recorded_at

    with pytest.raises(ValueError, match="可核对"):
        svc.remember(
            "用户喝拿铁",
            kind="preference",
            evidence=EvidenceRef(user_message.message_id, "每天喝拿铁"),
        )
    with pytest.raises(ValueError, match="不能为空"):
        svc.remember(
            "用户喝拿铁",
            kind="preference",
            evidence=EvidenceRef(user_message.message_id, "   "),
        )
    assert len(svc.list(include_inactive=True)) == 1

    bob_rec = EpisodeRecorder(store, scope="bob", now=clock)
    bob_ep = bob_rec.ensure_open_episode("bob-s1")
    bob_message = bob_rec.append_message(bob_ep.id, "user", "我在另一段记忆里也喝黑咖啡。")
    with pytest.raises(ValueError, match="当前 scope"):
        svc.remember(
            "用户喝黑咖啡",
            kind="preference",
            evidence=EvidenceRef(bob_message.message_id, "也喝黑咖啡"),
        )


def test_dedup_evidence_and_authoritative_supersede(store):
    rec, ep, clock = _episode(store)
    m1 = rec.append_message(ep.id, "user", "我住在成都。")
    m2 = rec.append_message(ep.id, "user", "更正一下，我现在住在北京。")
    svc = MemoryService(store, scope="alice", now=clock)

    first = svc.remember(
        "用户住在成都",
        kind="fact",
        subject_key="user.city",
        evidence=EvidenceRef(m1.message_id, "我住在成都"),
    )
    duplicate = svc.remember(
        "用户住在成都",
        kind="fact",
        subject_key="user.city",
        evidence=EvidenceRef(m1.message_id, "我住在成都"),
    )
    assert duplicate.action == "deduplicated"
    assert duplicate.item.id == first.item.id
    assert len(svc.get(first.item.id)["evidence"]) == 1

    updated = svc.remember(
        "用户住在北京",
        kind="fact",
        subject_key="user.city",
        evidence=EvidenceRef(m2.message_id, "我现在住在北京"),
    )
    assert updated.action == "superseded"
    assert updated.old_item is not None and updated.old_item.id == first.item.id
    assert updated.item.status == STATUS_ACTIVE
    old = store.get(first.item.id)
    assert old is not None
    assert old.status == STATUS_SUPERSEDED
    assert old.superseded_by == updated.item.id
    assert old.valid_to == clock.value
    links = svc.get(updated.item.id)["links"]
    assert any(
        link.from_id == updated.item.id
        and link.to_id == first.item.id
        and link.relation == "supersedes"
        for link in links
    )
    assert [m.id for m in svc.search("北京")] == [updated.item.id]
    assert any(
        h["action"] == "superseded" for h in svc.get(first.item.id)["history"]
    )


def test_non_authoritative_conflict_is_disputed_then_authoritative_resolves_it(store):
    rec, ep, clock = _episode(store)
    m_user = rec.append_message(ep.id, "user", "我最喜欢喝美式咖啡。")
    m_inferred = rec.append_message(ep.id, "assistant", "我记得你更喜欢拿铁咖啡。")
    svc = MemoryService(store, scope="alice", now=clock)

    first = svc.remember(
        "用户喜欢美式咖啡",
        kind="preference",
        subject_key="drink.coffee",
        importance=4,
        evidence=EvidenceRef(m_user.message_id, "喜欢喝美式咖啡"),
    )
    assert first.action == "added"
    conflict = svc.remember(
        "用户喜欢拿铁咖啡",
        kind="preference",
        subject_key="drink.coffee",
        evidence=EvidenceRef(m_inferred.message_id, "更喜欢拿铁咖啡"),
    )
    assert conflict.action == "disputed"
    assert store.get(first.item.id).status == STATUS_DISPUTED
    assert store.get(conflict.item.id).status == STATUS_DISPUTED
    assert svc.get(conflict.item.id)["evidence"][0].source_kind == "assistant_inference"
    assert any(
        link.from_id == conflict.item.id
        and link.to_id == first.item.id
        and link.relation == "contradicts"
        for link in svc.get(conflict.item.id)["links"]
    )
    disputed = {m.id for m in svc.search("咖啡", kind="preference")}
    assert disputed == {first.item.id, conflict.item.id}
    assert svc.search("咖啡", kind="preference", include_disputed=False) == []

    m_confirm = rec.append_message(ep.id, "user", "对，我现在最喜欢喝拿铁咖啡。")
    confirmed = svc.remember(
        "用户喜欢拿铁咖啡",
        kind="preference",
        subject_key="drink.coffee",
        evidence=EvidenceRef(m_confirm.message_id, "现在最喜欢喝拿铁咖啡"),
    )
    assert confirmed.action == "deduplicated"
    assert confirmed.item.id == conflict.item.id
    assert store.get(conflict.item.id).status == STATUS_ACTIVE
    assert store.get(first.item.id).status == STATUS_SUPERSEDED
    assert len(svc.get(conflict.item.id)["evidence"]) == 2
    assert [m.id for m in svc.search("咖啡", kind="preference")] == [conflict.item.id]
    assert any(
        h["action"] == "reinstated"
        for h in svc.get(conflict.item.id)["history"]
    )


def test_correct_creates_new_version_and_keeps_old(store):
    rec, ep, clock = _episode(store)
    m1 = rec.append_message(ep.id, "user", "我住在成都。")
    m2 = rec.append_message(ep.id, "user", "说错了，我住在杭州。")
    svc = MemoryService(store, scope="alice", now=clock)
    old = svc.remember(
        "用户住在成都",
        kind="fact",
        subject_key="user.city",
        evidence=EvidenceRef(m1.message_id, "我住在成都"),
    ).item

    with pytest.raises(ValueError, match="supports"):
        svc.correct(old.id, "用户住在杭州")
    corrected = svc.correct(
        old.id,
        "用户住在杭州",
        evidence=EvidenceRef(m2.message_id, "我住在杭州"),
    )
    assert corrected.action == "corrected"
    assert corrected.item.id != old.id
    assert corrected.item.status == STATUS_ACTIVE
    assert corrected.item.subject_key == "user.city"
    assert corrected.evidence[0].source_kind == "user_correction"
    archived = store.get(old.id)
    assert archived.status == STATUS_SUPERSEDED
    assert archived.superseded_by == corrected.item.id
    assert any(
        link.from_id == corrected.item.id
        and link.to_id == old.id
        and link.relation == "supersedes"
        for link in svc.get(corrected.item.id)["links"]
    )
    actions = [h["action"] for h in svc.get(old.id)["history"]]
    assert "superseded" in actions
    assert "created_from_correction" in [
        h["action"] for h in svc.get(corrected.item.id)["history"]
    ]
    with pytest.raises(ValueError, match="只能纠正"):
        svc.correct(
            old.id,
            "用户住在上海",
            evidence=EvidenceRef(m2.message_id, "说错了"),
        )


def test_forget_and_ttl_propagate_to_derived_insight(store):
    rec, ep, clock = _episode(store)
    mc = rec.append_message(ep.id, "user", "我对花生过敏。")
    ma = rec.append_message(ep.id, "assistant", "既然你对花生过敏，我应该避免推荐含花生的食物。")
    svc = MemoryService(store, scope="alice", now=clock)
    source = svc.remember(
        "用户对花生过敏",
        kind="fact",
        subject_key="allergy.peanut",
        importance=5,
        evidence=EvidenceRef(mc.message_id, "我对花生过敏"),
    ).item
    insight = svc.remember(
        "推荐食物时应避免含花生的选项",
        kind="insight",
        meta={"derived_from": [source.id]},
        evidence=EvidenceRef(ma.message_id, "我应该避免推荐含花生的食物"),
    ).item
    assert any(
        link.from_id == insight.id
        and link.to_id == source.id
        and link.relation == "derived_from"
        for link in svc.get(insight.id)["links"]
    )
    svc.forget(source.id, reason="user_requested")
    assert store.get(source.id).status == STATUS_EXPIRED
    assert store.get(insight.id).status == STATUS_INVALIDATED

    mt = rec.append_message(ep.id, "user", "我下个月要去上海出差。")
    expiring = svc.remember(
        "用户下个月去上海出差",
        kind="fact",
        subject_key="trip.shanghai",
        evidence=EvidenceRef(mt.message_id, "我下个月要去上海出差"),
        expires_at=(datetime.fromisoformat(clock.value) + timedelta(seconds=60)).isoformat(),
    ).item
    derived = svc.remember(
        "可以为用户准备上海行程建议",
        kind="insight",
        meta={"derived_from": [expiring.id]},
        evidence=EvidenceRef(mt.message_id, "要去上海出差"),
    ).item
    clock.advance(120)
    expired = svc.expire_due()
    assert expiring.id in {m.id for m in expired}
    assert store.get(expiring.id).status == STATUS_EXPIRED
    assert store.get(derived.id).status == STATUS_INVALIDATED


def test_memory_jobs_claim_retry_finish(store):
    clock = Clock()
    job = enqueue_job(
        store,
        "expire_due",
        "alice",
        dedupe_key="expire:alice",
        now=clock.value,
        run_after=clock.value,
    )
    again = enqueue_job(
        store,
        "expire_due",
        "alice",
        dedupe_key="expire:alice",
        now=clock.value,
    )
    assert again.id == job.id
    claimed = claim_due_job(store, "worker-1", type="expire_due", now=clock.value)
    assert claimed is not None and claimed.id == job.id
    assert claimed.status == "running" and claimed.attempts == 1
    assert claim_due_job(store, "worker-2", type="expire_due", now=clock.value) is None

    clock.advance(60)
    next_status = fail_job(
        store,
        job.id,
        "temporary failure",
        retry_after_seconds=10,
        now=clock.value,
        claim_token=claimed.claim_token,
    )
    assert next_status == "pending"
    assert claim_due_job(store, "worker-2", type="expire_due", now=clock.value) is None
    clock.advance(11)
    retried = claim_due_job(store, "worker-2", type="expire_due", now=clock.value)
    assert retried is not None and retried.attempts == 2
    finish_job(
        store,
        job.id,
        result={"ok": True},
        claim_token=retried.claim_token,
        now=clock.value,
    )
    done = get_job(store, job.id)
    assert done.status == "done"
    assert done.meta["result"] == {"ok": True}


def test_appraisal_and_insight_boundaries(store):
    rec, ep, clock = _episode(store)
    message = rec.append_message(ep.id, "user", "我喜欢在终端里工作。")
    svc = MemoryService(store, scope="alice", now=clock)

    appraisal = svc.remember("我认为终端优先的工作流更适合这个项目", kind="appraisal", importance=4)
    assert appraisal.action == "added"
    assert appraisal.item.meta["author"] == "agent"
    assert svc.get(appraisal.item.id)["evidence"] == []

    with pytest.raises(ValueError, match="derived_from"):
        svc.remember(
            "用户偏好终端工作流",
            kind="insight",
            evidence=EvidenceRef(message.message_id, "喜欢在终端里工作"),
        )
    source = svc.remember(
        "用户喜欢在终端里工作",
        kind="preference",
        subject_key="workflow.terminal",
        evidence=EvidenceRef(message.message_id, "喜欢在终端里工作"),
    )
    insight = svc.remember(
        "用户偏好终端工作流",
        kind="insight",
        meta={"derived_from": [source.item.id]},
        evidence=EvidenceRef(message.message_id, "在终端里工作"),
        source_kind="assistant_inference",
    )
    assert insight.action == "added"
    links = list_links(store, insight.item.id, scope="alice")
    assert any(
        link.to_id == source.item.id and link.relation == "derived_from" for link in links
    )

    with pytest.raises(ValueError, match="derived_from"):
        svc.remember(
            "这是无来源的归纳",
            kind="insight",
            meta={"derived_from": ["mem_does_not_exist"]},
            evidence=EvidenceRef(message.message_id, "喜欢在终端里工作"),
        )


def test_authoritative_source_must_come_from_user_message(store):
    rec, ep, clock = _episode(store)
    assistant_message = rec.append_message(ep.id, "assistant", "我记得用户住在北京。")
    svc = MemoryService(store, scope="alice", now=clock)

    with pytest.raises(ValueError, match="只有 user 消息才能作为权威来源"):
        svc.remember(
            "用户住在北京",
            kind="fact",
            subject_key="user.city",
            evidence=EvidenceRef(assistant_message.message_id, "用户住在北京"),
            source_kind="user_statement",
        )
    assert svc.list(include_inactive=True) == []


def test_disputed_memory_can_be_forgotten(store):
    rec, ep, clock = _episode(store)
    user_message = rec.append_message(ep.id, "user", "我喜欢美式咖啡。")
    assistant_message = rec.append_message(ep.id, "assistant", "我记得你喜欢拿铁咖啡。")
    svc = MemoryService(store, scope="alice", now=clock)
    first = svc.remember(
        "用户喜欢美式咖啡",
        kind="preference",
        subject_key="drink.coffee",
        evidence=EvidenceRef(user_message.message_id, "喜欢美式咖啡"),
    ).item
    second = svc.remember(
        "用户喜欢拿铁咖啡",
        kind="preference",
        subject_key="drink.coffee",
        evidence=EvidenceRef(assistant_message.message_id, "喜欢拿铁咖啡"),
    ).item
    assert store.get(first.id).status == STATUS_DISPUTED
    assert store.get(second.id).status == STATUS_DISPUTED

    svc.forget(first.id)
    assert store.get(first.id).status == STATUS_EXPIRED
    assert store.get(second.id).status == STATUS_DISPUTED


def test_disputed_memory_expires_with_ttl(store):
    rec, ep, clock = _episode(store)
    user_message = rec.append_message(ep.id, "user", "我喜欢美式咖啡。")
    assistant_message = rec.append_message(ep.id, "assistant", "我记得你喜欢拿铁咖啡。")
    svc = MemoryService(store, scope="alice", now=clock)
    first = svc.remember(
        "用户喜欢美式咖啡",
        kind="preference",
        subject_key="drink.coffee",
        evidence=EvidenceRef(user_message.message_id, "喜欢美式咖啡"),
        ttl_days=1,
    ).item
    second = svc.remember(
        "用户喜欢拿铁咖啡",
        kind="preference",
        subject_key="drink.coffee",
        evidence=EvidenceRef(assistant_message.message_id, "喜欢拿铁咖啡"),
        ttl_days=1,
    ).item
    clock.advance(86401)
    expired = {item.id for item in svc.expire_due()}
    assert {first.id, second.id} <= expired
    assert store.get(first.id).status == STATUS_EXPIRED
    assert store.get(second.id).status == STATUS_EXPIRED


def test_unslotted_duplicate_with_explicit_subject_enters_slot_resolution(store):
    rec, ep, clock = _episode(store)
    m_dark = rec.append_message(ep.id, "user", "我喜欢深色模式。")
    m_light = rec.append_message(ep.id, "user", "现在改成喜欢浅色模式。")
    m_dark_again = rec.append_message(ep.id, "user", "还是深色模式更适合我。")
    svc = MemoryService(store, scope="alice", now=clock)
    first = svc.remember(
        "用户喜欢深色模式",
        kind="preference",
        evidence=EvidenceRef(m_dark.message_id, "喜欢深色模式"),
    ).item
    light = svc.remember(
        "用户喜欢浅色模式",
        kind="preference",
        subject_key="ui.theme",
        evidence=EvidenceRef(m_light.message_id, "喜欢浅色模式"),
    ).item

    confirmed = svc.remember(
        "用户喜欢深色模式",
        kind="preference",
        subject_key="ui.theme",
        evidence=EvidenceRef(m_dark_again.message_id, "深色模式更适合我"),
    )
    assert confirmed.item.id == first.id
    assert confirmed.item.subject_key == "ui.theme"
    assert store.get(first.id).status == STATUS_ACTIVE
    assert store.get(light.id).status == STATUS_SUPERSEDED
    assert store.get(light.id).superseded_by == first.id


def test_same_content_correction_resolves_dispute_and_supersedes_other(store):
    rec, ep, clock = _episode(store)
    m_user = rec.append_message(ep.id, "user", "我喜欢美式咖啡。")
    m_inferred = rec.append_message(ep.id, "assistant", "我记得你喜欢拿铁咖啡。")
    m_confirm = rec.append_message(ep.id, "user", "对，我喜欢美式咖啡。")
    svc = MemoryService(store, scope="alice", now=clock)
    first = svc.remember(
        "用户喜欢美式咖啡",
        kind="preference",
        subject_key="drink.coffee",
        evidence=EvidenceRef(m_user.message_id, "喜欢美式咖啡"),
    ).item
    conflict = svc.remember(
        "用户喜欢拿铁咖啡",
        kind="preference",
        subject_key="drink.coffee",
        evidence=EvidenceRef(m_inferred.message_id, "喜欢拿铁咖啡"),
    ).item
    assert store.get(first.id).status == STATUS_DISPUTED
    assert store.get(conflict.id).status == STATUS_DISPUTED

    resolved = svc.correct(
        conflict.id,
        evidence=EvidenceRef(m_confirm.message_id, "我喜欢美式咖啡"),
    )
    assert resolved.item.id == conflict.id
    assert store.get(conflict.id).status == STATUS_ACTIVE
    assert store.get(first.id).status == STATUS_SUPERSEDED
    assert store.get(first.id).superseded_by == conflict.id


def test_insight_derived_from_must_be_active(store):
    rec, ep, clock = _episode(store)
    m_old = rec.append_message(ep.id, "user", "我住在成都。")
    m_new = rec.append_message(ep.id, "user", "我搬到北京了。")
    svc = MemoryService(store, scope="alice", now=clock)
    old = svc.remember(
        "用户住在成都",
        kind="fact",
        subject_key="user.city",
        evidence=EvidenceRef(m_old.message_id, "我住在成都"),
    ).item
    svc.remember(
        "用户住在北京",
        kind="fact",
        subject_key="user.city",
        evidence=EvidenceRef(m_new.message_id, "我搬到北京了"),
    )
    assert store.get(old.id).status == STATUS_SUPERSEDED
    with pytest.raises(ValueError, match="active"):
        svc.remember(
            "用户常在成都生活",
            kind="insight",
            meta={"derived_from": [old.id]},
            evidence=EvidenceRef(m_new.message_id, "我搬到北京了"),
            source_kind="assistant_inference",
        )


def test_job_lease_expires_recovers_and_fences_stale_worker(store):
    clock = Clock()
    job = enqueue_job(
        store,
        "expire_due",
        "alice",
        dedupe_key="lease:alice",
        now=clock.value,
        run_after=clock.value,
    )
    claimed = claim_due_job(
        store,
        "worker-1",
        type="expire_due",
        now=clock.value,
        lease_seconds=30,
    )
    assert claimed is not None and claimed.claim_token
    clock.advance(31)
    with pytest.raises(JobLeaseLostError, match="过期|失效"):
        finish_job(store, job.id, claim_token=claimed.claim_token, now=clock.value)

    reclaimed = claim_due_job(
        store,
        "worker-2",
        type="expire_due",
        now=clock.value,
        lease_seconds=30,
    )
    assert reclaimed is not None
    assert reclaimed.id == job.id
    assert reclaimed.attempts == 2
    assert reclaimed.claim_token != claimed.claim_token
    with pytest.raises(JobLeaseLostError):
        finish_job(store, job.id, claim_token=claimed.claim_token, now=clock.value)
    with pytest.raises(JobLeaseLostError):
        fail_job(
            store,
            job.id,
            "stale worker",
            claim_token=claimed.claim_token,
            now=clock.value,
        )
    finish_job(
        store,
        job.id,
        result={"recovered": True},
        claim_token=reclaimed.claim_token,
        now=clock.value,
    )
    done = get_job(store, job.id)
    assert done.status == "done"
    assert done.claim_token is None
    assert done.lease_until is None


def test_job_lease_exhaustion_marks_failed(store):
    clock = Clock()
    job = enqueue_job(
        store,
        "expire_due",
        "alice",
        dedupe_key="lease:exhaust",
        now=clock.value,
        max_attempts=1,
    )
    claimed = claim_due_job(store, "worker-1", now=clock.value, lease_seconds=30)
    assert claimed is not None and claimed.id == job.id
    clock.advance(31)
    assert claim_due_job(store, "worker-2", now=clock.value) is None
    failed = get_job(store, job.id)
    assert failed.status == "failed"
    assert failed.last_error == "lease_expired"
    assert failed.claim_token is None


def test_job_dedupe_is_scoped_and_concurrent_claim_has_one_winner(tmp_path):
    path = tmp_path / "memory" / "memory.db"
    seed = SqliteMemoryStore(path)
    try:
        alice = enqueue_job(
            seed,
            "expire_due",
            "alice",
            dedupe_key="same-key",
            now="2026-12-22T20:00:00+00:00",
        )
        bob = enqueue_job(
            seed,
            "expire_due",
            "bob",
            dedupe_key="same-key",
            now="2026-12-22T20:00:00+00:00",
        )
        assert alice.id != bob.id
        with seed.transaction() as conn:
            conn.execute("DELETE FROM memory_jobs WHERE id = ?", (bob.id,))
    finally:
        seed.close()

    stores = [SqliteMemoryStore(path) for _ in range(2)]
    barrier = threading.Barrier(2)
    results: list[str | None] = []

    def claim(name: str, memory_store: SqliteMemoryStore) -> None:
        barrier.wait(timeout=5)
        claimed = claim_due_job(
            memory_store,
            name,
            type="expire_due",
            now="2026-12-22T20:00:00+00:00",
        )
        results.append(claimed.id if claimed else None)

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [
                pool.submit(claim, f"worker-{i}", memory_store)
                for i, memory_store in enumerate(stores)
            ]
            for future in futures:
                future.result(timeout=10)
    finally:
        for memory_store in stores:
            memory_store.close()
    assert sorted(value or "" for value in results) == sorted(["", alice.id])


def test_stale_authoritative_candidate_cannot_supersede_newer_slot(store):
    rec, ep, clock = _episode(store)
    m_new = rec.append_message(
        ep.id,
        "user",
        "更正一下，我现在住在北京。",
        occurred_at="2026-12-22T19:59:00+00:00",
    )
    svc = MemoryService(store, scope="alice", now=clock)
    current = svc.remember(
        "用户住在北京",
        kind="fact",
        subject_key="user.city",
        evidence=EvidenceRef(m_new.message_id, "现在住在北京"),
    )
    assert current.action == "added"

    m_old = rec.append_message(
        ep.id,
        "user",
        "其实我之前住在成都。",
        occurred_at="2026-12-20T10:00:00+00:00",
    )
    with pytest.raises(ValueError, match="迟到"):
        svc.remember(
            "用户住在成都",
            kind="fact",
            subject_key="user.city",
            evidence=EvidenceRef(m_old.message_id, "之前住在成都"),
        )
    assert store.get(current.item.id).status == STATUS_ACTIVE
    assert [
        m.id for m in svc.list(kind="fact") if m.subject_key == "user.city"
    ] == [current.item.id]

    clock.advance(1)
    m_later = rec.append_message(
        ep.id,
        "user",
        "后来又搬到上海了。",
        occurred_at=clock.value,
    )
    later = svc.remember(
        "用户住在上海",
        kind="fact",
        subject_key="user.city",
        evidence=EvidenceRef(m_later.message_id, "又搬到上海了"),
    )
    assert later.action == "superseded"
    assert store.get(current.item.id).status == STATUS_SUPERSEDED
    assert store.get(later.item.id).status == STATUS_ACTIVE


def test_legacy_memory_db_migrates_without_losing_rows(tmp_path):
    """旧库没有 expires_at/evidence 等列时，打开不能崩溃，也不能丢旧记忆。"""
    import sqlite3

    from muse.memory.contracts.kinds import kind_of

    path = tmp_path / "memory.db"
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE memory_items (
            id TEXT PRIMARY KEY, scope TEXT NOT NULL, category TEXT NOT NULL,
            content TEXT NOT NULL, subject TEXT, importance INTEGER NOT NULL,
            confidence REAL NOT NULL, status TEXT NOT NULL, superseded_by TEXT,
            source TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
            last_used_at TEXT, keywords TEXT NOT NULL DEFAULT '',
            meta TEXT NOT NULL DEFAULT '{}'
        );
        INSERT INTO memory_items
            (id, scope, category, content, importance, confidence, status, source,
             created_at, updated_at, keywords)
        VALUES ('mem_legacy', 'default', 'preference', '用户喜欢喝美式咖啡', 4, 0.9,
                'active', 'legacy', '2026-01-01T00:00:00+00:00',
                '2026-01-01T00:00:00+00:00', '美式 咖啡');
        """
    )
    conn.commit()
    conn.close()

    migrated = SqliteMemoryStore(path)
    try:
        items = migrated.list(include_inactive=True, scope="default")
        assert [m.id for m in items] == ["mem_legacy"]
        item = items[0]
        assert item.content == "用户喜欢喝美式咖啡"
        assert item.evidence == ""
        assert item.expires_at is None
        assert item.access_count == 0
        assert item.sensitivity == "normal"
        assert kind_of(item) == "preference"
    finally:
        migrated.close()

    reopened = SqliteMemoryStore(path)
    try:
        assert [m.id for m in reopened.list(scope="default")] == ["mem_legacy"]
    finally:
        reopened.close()
