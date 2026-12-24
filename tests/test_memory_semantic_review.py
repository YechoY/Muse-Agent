"""v4 语义审校：冲突争议、跨 Episode 反思与后台调度。"""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path

import pytest

from muse import config as muse_config
from muse.memory.ingest.episodes import EpisodeRecorder, list_evidence, list_links
from muse.memory.ingest.extractor import ExtractionBatch
from muse.memory.storage.jobs import claim_due_job, enqueue_job, list_jobs
from muse.memory.contracts.models import (
    STATUS_ACTIVE,
    STATUS_DISPUTED,
    MemoryItem,
    now_iso,
)
from muse.memory.ingest.semantic_review import (
    ConflictBatch,
    ConflictFinding,
    ReflectionBatch,
    ReflectionProposal,
    parse_conflict_response,
    parse_reflection_response,
)
from muse.memory.ingest.service import EvidenceRef, MemoryService
from muse.memory.storage.store import SqliteMemoryStore
from muse.memory.ingest.worker import (
    MemoryWorker,
    ReflectScopeHandler,
    ResolveScopeHandler,
    _maybe_enqueue_reflection,
)


@pytest.fixture
def tmp_path():
    base = Path(__file__).resolve().parent / "_tmp"
    base.mkdir(exist_ok=True)
    directory = base / ("semantic_" + uuid.uuid4().hex)
    directory.mkdir()
    try:
        yield directory
    finally:
        shutil.rmtree(directory, ignore_errors=True)
        try:
            base.rmdir()
        except OSError:
            pass


@pytest.fixture
def store(tmp_path):
    value = SqliteMemoryStore(tmp_path / "memory" / "memory.db")
    try:
        yield value
    finally:
        value.close()


def _remember(
    service: MemoryService,
    recorder: EpisodeRecorder,
    episode_id: str,
    quote: str,
    content: str,
    *,
    kind: str = "fact",
):
    message = recorder.append_message(episode_id, "user", quote)
    return service.remember(
        content,
        kind=kind,
        evidence=[
            EvidenceRef(
                message_id=message.message_id,
                quote=quote,
                relation="supports",
            )
        ],
        source="test:semantic_review",
    )


class _ConflictDetector:
    def __init__(self, memory_id: str, *, confidence: float = 0.94) -> None:
        self.memory_id = memory_id
        self.confidence = confidence

    def detect(self, anchor: MemoryItem, candidates: list[MemoryItem]) -> ConflictBatch:
        return ConflictBatch(
            conflicts=[
                ConflictFinding(
                    memory_id=self.memory_id,
                    reason="常住城市互相排斥",
                    confidence=self.confidence,
                )
            ],
            model="test-conflict-model",
        )


def test_conflict_handler_marks_both_disputed_with_evidence_and_links(store):
    recorder = EpisodeRecorder(store)
    episode = recorder.ensure_open_episode("s1", started_at="2026-12-23T10:00:00+00:00")
    service = MemoryService(store)
    old = _remember(service, recorder, episode.id, "我住在成都。", "用户住在成都")
    new = _remember(service, recorder, episode.id, "我现在住在重庆。", "用户住在重庆")
    assert old.action == "added" and new.action == "added"

    jobs = [
        job
        for job in list_jobs(store, type="resolve_scope", status="pending")
        if job.target_id == new.item.id
    ]
    assert len(jobs) == 1
    handler = ResolveScopeHandler(
        _ConflictDetector(old.item.id), now=lambda: "2026-12-23T10:00:05+00:00"
    )
    result = handler.handle(store, jobs[0])

    assert result["status"] == "checked"
    assert result["marked"] == 1
    old_after = store.get(old.item.id)
    new_after = store.get(new.item.id)
    assert old_after is not None and old_after.status == STATUS_DISPUTED
    assert new_after is not None and new_after.status == STATUS_DISPUTED
    assert len(list_evidence(store, old.item.id)) == 1
    assert len(list_evidence(store, new.item.id)) == 1
    old_links = list_links(store, old.item.id, scope="default")
    new_links = list_links(store, new.item.id, scope="default")
    assert any(link.relation == "contradicts" and link.to_id == new.item.id for link in old_links)
    assert any(link.relation == "contradicts" and link.to_id == old.item.id for link in new_links)
    assert any(
        row["action"] == "semantic_conflict_disputed" for row in store.history(old.item.id)
    )

    again = handler.handle(store, jobs[0])
    assert again["status"] == "skipped"
    assert again["marked"] == 0


class _Proposer:
    def __init__(self, batch: ReflectionBatch) -> None:
        self.batch = batch
        self.called = False

    def propose(self, memories, evidence_by_memory) -> ReflectionBatch:
        self.called = True
        assert evidence_by_memory
        return self.batch


def _two_episodes(store: SqliteMemoryStore):
    recorder = EpisodeRecorder(store)
    service = MemoryService(store)
    one = recorder.ensure_open_episode("s1", started_at="2026-12-23T10:00:00+00:00")
    first = _remember(
        service,
        recorder,
        one.id,
        "回答技术问题时，我希望先给结论再展开。",
        "用户希望技术回答先给结论",
    )
    recorder.seal_episode(one.id)
    two = recorder.ensure_open_episode("s2", started_at="2026-12-23T11:00:00+00:00")
    second = _remember(
        service,
        recorder,
        two.id,
        "讲东西别绕，先告诉我答案。",
        "用户希望回答直接、先告诉答案",
    )
    recorder.seal_episode(two.id)
    return recorder, service, first, second


def test_reflection_handler_writes_grounded_insight_from_two_episodes(store):
    _recorder, service, first, second = _two_episodes(store)
    proposer = _Proposer(
        ReflectionBatch(
            proposals=[
                ReflectionProposal(
                    content="用户偏好先给结论、再展开说明的交流方式",
                    memory_ids=(first.item.id, second.item.id),
                    confidence=0.91,
                    importance=4,
                )
            ],
            model="test-reflection-model",
        )
    )
    job = enqueue_job(
        store,
        "reflect_scope",
        "default",
        dedupe_key="test:reflect:1",
        now="2026-12-23T11:05:00+00:00",
    )
    result = ReflectScopeHandler(proposer).handle(store, job)

    assert proposer.called is True
    assert result["status"] == "checked"
    assert result["written"] == 1
    insights = [item for item in service.list() if item.kind == "insight"]
    assert len(insights) == 1
    insight = insights[0]
    assert "先给结论" in insight.content
    evidence = list_evidence(store, insight.id)
    assert len({e.episode_id for e in evidence}) >= 2
    assert all(e.source_kind == "user_statement" for e in evidence)
    links = list_links(store, insight.id, scope="default")
    derived = {link.to_id for link in links if link.relation == "derived_from"}
    assert derived == {first.item.id, second.item.id}
    assert insight.meta["origin"] == "auto_reflection"


def test_reflection_accepts_one_memory_supported_by_two_episodes(store):
    recorder = EpisodeRecorder(store)
    service = MemoryService(store)
    one = recorder.ensure_open_episode("s1", started_at="2026-12-23T10:00:00+00:00")
    first = _remember(
        service,
        recorder,
        one.id,
        "我习惯先看结论。",
        "用户习惯先看结论",
    )
    recorder.seal_episode(one.id)

    two = recorder.ensure_open_episode("s2", started_at="2026-12-23T11:00:00+00:00")
    quote = "还是先说结论吧。"
    message = recorder.append_message(two.id, "user", quote)
    repeated = service.remember(
        "用户习惯先看结论",
        kind="fact",
        evidence=[EvidenceRef(message_id=message.message_id, quote=quote)],
        source="test:semantic_review",
    )
    assert repeated.action == "deduplicated"
    assert repeated.item.id == first.item.id
    recorder.seal_episode(two.id)

    proposer = _Proposer(
        ReflectionBatch(
            proposals=[
                ReflectionProposal(
                    content="用户多次表现出先看结论的阅读偏好",
                    memory_ids=(first.item.id,),
                    confidence=0.9,
                    importance=4,
                )
            ]
        )
    )
    job = enqueue_job(store, "reflect_scope", "default", dedupe_key="test:reflect:one-memory")
    outcome = ReflectScopeHandler(proposer).handle(store, job)
    assert outcome["status"] == "checked"
    assert outcome["written"] == 1
    insight = [item for item in service.list() if item.kind == "insight"][0]
    assert len({item.episode_id for item in list_evidence(store, insight.id)}) >= 2


def test_reflection_handler_refuses_single_episode(store):
    recorder = EpisodeRecorder(store)
    service = MemoryService(store)
    episode = recorder.ensure_open_episode("s1", started_at="2026-12-23T10:00:00+00:00")
    first = _remember(service, recorder, episode.id, "我偏好先给结论。", "用户偏好先给结论")
    second = _remember(service, recorder, episode.id, "请直接说答案。", "用户希望直接说答案")
    proposer = _Proposer(
        ReflectionBatch(
            proposals=[
                ReflectionProposal(
                    content="用户偏好直接结论",
                    memory_ids=(first.item.id, second.item.id),
                    confidence=0.95,
                )
            ]
        )
    )
    job = enqueue_job(store, "reflect_scope", "default", dedupe_key="test:reflect:single")
    result = ReflectScopeHandler(proposer).handle(store, job)
    assert result["status"] == "insufficient_evidence"
    assert proposer.called is False
    assert not [item for item in service.list() if item.kind == "insight"]


def test_reflection_handler_rejects_low_confidence(store):
    _recorder, service, first, second = _two_episodes(store)
    low = _Proposer(
        ReflectionBatch(
            proposals=[
                ReflectionProposal(
                    content="用户偏好先给结论",
                    memory_ids=(first.item.id, second.item.id),
                    confidence=0.31,
                )
            ]
        )
    )
    job2 = enqueue_job(store, "reflect_scope", "default", dedupe_key="test:reflect:low")
    result2 = ReflectScopeHandler(low).handle(store, job2)
    assert result2["written"] == 0
    assert any("低于置信度阈值" in item["reason"] for item in result2["rejected"])
    assert not [item for item in service.list() if item.kind == "insight"]


def test_remember_schedules_semantic_review_but_appraisal_does_not(store):
    recorder = EpisodeRecorder(store)
    episode = recorder.ensure_open_episode("s1", started_at="2026-12-23T10:00:00+00:00")
    service = MemoryService(store)
    fact = _remember(service, recorder, episode.id, "我住在成都。", "用户住在成都")
    jobs = [
        job
        for job in list_jobs(store, type="resolve_scope")
        if job.target_id == fact.item.id
    ]
    assert len(jobs) == 1
    assert jobs[0].meta["trigger"] == "remember"

    recorder.append_message(episode.id, "user", "我住在成都。")
    duplicate = service.remember(
        "用户住在成都",
        kind="fact",
        evidence=[
            EvidenceRef(
                message_id=recorder.messages(episode.id)[-1].message_id,
                quote="我住在成都。",
            )
        ],
    )
    assert duplicate.action == "deduplicated"
    assert (
        len(
            [
                job
                for job in list_jobs(store, type="resolve_scope")
                if job.target_id == fact.item.id
            ]
        )
        == 1
    )
    appraisal = service.remember("助手希望回答更简洁", kind="appraisal")
    assert appraisal.action == "added"
    assert not [
        job
        for job in list_jobs(store, type="resolve_scope")
        if job.target_id == appraisal.item.id
    ]


def test_extract_completion_enqueues_reflection_on_cadence(store, monkeypatch):
    monkeypatch.setattr(muse_config.CONFIG.memory.reflection, "enabled", True)
    monkeypatch.setattr(muse_config.CONFIG.memory.reflection, "every_extractions", 1)
    recorder = EpisodeRecorder(store)
    episode = recorder.ensure_open_episode("s1", started_at="2026-12-23T10:00:00+00:00")
    recorder.append_message(episode.id, "user", "记一下，我喜欢简洁的回答。")
    recorder.seal_episode(episode.id)

    class _EmptyExtractor:
        def extract(self, _episode, _messages):
            return ExtractionBatch(model="test-empty-extractor")

    worker = MemoryWorker(store, extractor=_EmptyExtractor(), now=now_iso)
    outcome = worker.run_once(scope="default")
    assert outcome is not None and outcome.status == "done"
    assert outcome.result is not None
    reflection_job_id = outcome.result.get("reflection_job_id")
    assert reflection_job_id
    pending = [
        job
        for job in list_jobs(store, type="reflect_scope", status="pending")
        if job.id == reflection_job_id
    ]
    assert len(pending) == 1
    assert _maybe_enqueue_reflection(store, "default", now=now_iso()) is None


def test_response_parsers_reject_unknown_ids_and_keep_valid_ones(store):
    conflict = parse_conflict_response(
        '{"conflicts":[{"memory_id":"bad","reason":"x","confidence":0.9},'
        '{"memory_id":"good","reason":"矛盾","confidence":0.92}]}',
        allowed_ids={"good"},
    )
    assert [item.memory_id for item in conflict.conflicts] == ["good"]
    assert conflict.rejected[0]["memory_id"] == "bad"

    reflection = parse_reflection_response(
        '{"insights":[{"content":"用户偏好简洁","memory_ids":["a","b"],'
        '"confidence":0.9,"importance":4},'
        '{"content":"不受支持","memory_ids":["bad"],"confidence":0.9,"importance":4}]}',
        allowed_ids={"a", "b"},
    )
    assert len(reflection.proposals) == 1
    assert reflection.rejected[0]["memory_ids"] == ["bad"]


def test_worker_claims_earliest_due_across_handlers_not_by_registration_order(store):
    enqueue_job(
        store,
        "extract_episode",
        "default",
        dedupe_key="test:extract:fair",
        now="2026-12-23T10:00:00+00:00",
        run_after="2026-12-23T10:02:00+00:00",
    )
    reflection = enqueue_job(
        store,
        "reflect_scope",
        "default",
        dedupe_key="test:reflect:fair",
        now="2026-12-23T10:00:00+00:00",
        run_after="2026-12-23T10:01:00+00:00",
    )
    claimed = claim_due_job(
        store,
        "worker-fair",
        types=("extract_episode", "reflect_scope"),
        now="2026-12-23T10:05:00+00:00",
    )
    assert claimed is not None
    assert claimed.id == reflection.id
