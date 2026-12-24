"""事件驱动记忆 worker 的确定性端到端测试。"""

from __future__ import annotations

import shutil
import uuid
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from muse.memory.ingest.episodes import EpisodeRecorder, list_evidence
from muse.memory.ingest.extractor import (
    EvidenceCandidate,
    ExtractionBatch,
    ExtractionCandidate,
    ExtractionError,
)
from muse.memory.storage.jobs import enqueue_job, get_job, list_jobs
from muse.memory.contracts.models import STATUS_ACTIVE
from muse.memory.ingest.service import MemoryService
from muse.memory.storage.store import SqliteMemoryStore
from muse.memory.ingest.worker import ExtractEpisodeHandler, MemoryWorker, list_candidates


class Clock:
    def __init__(self) -> None:
        self.value = "2026-12-22T20:00:00+00:00"

    def __call__(self) -> str:
        return self.value

    def advance(self, seconds: int = 1) -> str:
        self.value = (
            datetime.fromisoformat(self.value) + timedelta(seconds=seconds)
        ).isoformat()
        return self.value


@pytest.fixture
def tmp_path():
    base = Path(__file__).resolve().parent / "_tmp"
    base.mkdir(exist_ok=True)
    d = base / ("worker_" + uuid.uuid4().hex)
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


class FakeExtractor:
    model = "fake-extractor"
    prompt_version = "fake-prompt.v1"
    schema_version = "fake-schema.v1"
    extractor_version = "fake-extractor.v1"

    def __init__(self, batch: ExtractionBatch) -> None:
        self.batch = batch
        self.calls = 0

    def extract(self, episode, messages):
        self.calls += 1
        return self.batch


def _sealed(store: SqliteMemoryStore, clock: Clock, *, text: str, session: str = "s1"):
    rec = EpisodeRecorder(store, scope="alice", now=clock)
    ep = rec.ensure_open_episode(session)
    user_msg = rec.append_message(
        ep.id,
        "user",
        text,
        message_id=f"msg_{session}_user",
        occurred_at=clock(),
    )
    rec.append_message(ep.id, "assistant", "好的。")
    sealed = rec.seal_episode(ep.id)
    assert sealed is not None and sealed.status == "sealed"
    return sealed, user_msg, rec


def _batch(text: str, message_id: str) -> ExtractionBatch:
    candidates = [
        ExtractionCandidate(
            kind="identity",
            content="用户常住在成都",
            subject_key="location.city",
            importance=4,
            confidence=0.9,
            evidence=(EvidenceCandidate(message_id, "我住在成都"),),
        ),
        ExtractionCandidate(
            kind="preference",
            content="用户喜欢喝手冲咖啡",
            evidence=(EvidenceCandidate(message_id, text),),
        ),
    ]
    return ExtractionBatch(
        candidates=candidates,
        model="fake-extractor",
        prompt_version="fake-prompt.v1",
        schema_version="fake-schema.v1",
        extractor_version="fake-extractor.v1",
    )


def test_sealed_episode_to_candidates_to_memory_and_restart_recall(store):
    clock = Clock()
    ep, user_msg, _ = _sealed(store, clock, text="我住在成都，喜欢喝手冲咖啡。")
    jobs = list_jobs(store, scope="alice", type="extract_episode")
    assert len(jobs) == 1
    job = jobs[0]
    extractor = FakeExtractor(_batch(user_msg.content, user_msg.message_id))
    worker = MemoryWorker(
        store,
        extractor=extractor,
        now=clock,
        worker_id="worker-test",
    )

    outcome = worker.run_once(scope="alice")
    assert outcome is not None
    assert outcome.status == "done"
    assert outcome.result is not None
    assert outcome.result["counts"] == {"added": 2}
    assert outcome.result["candidates"] == 2
    assert extractor.calls == 1

    finished = get_job(store, job.id)
    assert finished is not None
    assert finished.status == "done"
    assert finished.claim_token is None
    assert finished.meta["result"]["counts"] == {"added": 2}

    audit = list_candidates(store, job_id=job.id)
    assert [row["status"] for row in audit] == ["added", "added"]
    assert all(row["memory_id"] for row in audit)
    assert all(row["evidence"][0]["message_id"] == user_msg.message_id for row in audit)

    # 模拟新进程：不保留内存状态，重新从 SQLite 召回。
    service = MemoryService(store, scope="alice")
    items = service.list()
    assert len(items) == 2
    assert {item.kind for item in items} == {"identity", "preference"}
    home = next(item for item in items if item.kind == "identity")
    assert home.subject_key == "location.city"
    assert home.status == STATUS_ACTIVE
    assert "成都" in [item.content for item in service.search("成都")][0]
    evidence = list_evidence(store, home.id)
    assert len(evidence) == 1
    assert evidence[0].quote == "我住在成都"
    assert evidence[0].source_kind == "user_statement"
    assert evidence[0].observed_at == clock()
    assert home.meta["origin"] == "auto_extract"
    assert home.meta["job_id"] == job.id


def test_worker_retries_transient_extraction_error_after_backoff(store):
    clock = Clock()
    ep, user_msg, _ = _sealed(store, clock, text="我住在成都。")

    class FlakyExtractor(FakeExtractor):
        def extract(self, episode, messages):
            self.calls += 1
            if self.calls == 1:
                raise ExtractionError("模型暂时不可用")
            return self.batch

    extractor = FlakyExtractor(_batch(user_msg.content, user_msg.message_id))
    worker = MemoryWorker(
        store,
        extractor=extractor,
        now=clock,
        worker_id="worker-retry",
        retry_after_seconds=60,
    )

    first = worker.run_once(scope="alice")
    assert first is not None
    assert first.status == "retry"
    job = list_jobs(store, scope="alice", type="extract_episode")[0]
    retried = get_job(store, job.id)
    assert retried is not None
    assert retried.status == "pending"
    assert retried.attempts == 1
    assert retried.claim_token is None
    assert "ExtractionError" in (retried.last_error or "")

    assert worker.run_once(scope="alice") is None
    clock.advance(61)
    second = worker.run_once(scope="alice")
    assert second is not None
    assert second.status == "done"
    assert second.attempts == 2
    assert extractor.calls == 2
    final_job = get_job(store, job.id)
    assert final_job is not None and final_job.status == "done"
    assert final_job.meta["result"]["counts"] == {"added": 2}


def test_worker_audits_rejected_candidate_but_still_finishes_job(store):
    clock = Clock()
    _, _, _ = _sealed(store, clock, text="我喜欢猫。")
    # 故意构造一条引用内容不在原始消息里的候选。
    bad = ExtractionCandidate(
        kind="preference",
        content="用户喜欢狗",
        evidence=(EvidenceCandidate("msg_s1_user", "我喜欢狗"),),
    )
    batch = ExtractionBatch(candidates=[bad], model="fake-extractor")
    worker = MemoryWorker(
        store, extractor=FakeExtractor(batch), now=clock, worker_id="worker-reject"
    )

    outcome = worker.run_once(scope="alice")
    assert outcome is not None
    assert outcome.status == "done"
    assert outcome.result["counts"] == {"rejected": 1}
    assert outcome.result["rejected"] == []
    job = list_jobs(store, scope="alice", type="extract_episode")[0]
    assert get_job(store, job.id).status == "done"
    audit = list_candidates(store, job_id=job.id)
    assert len(audit) == 1
    assert audit[0]["status"] == "rejected"
    assert audit[0]["memory_id"] is None
    assert "quote" in audit[0]["reason"].lower() or "原文" in audit[0]["reason"]
    assert MemoryService(store, scope="alice").list() == []


def test_worker_marks_hash_mismatch_as_permanent_failure_without_extraction(store):
    clock = Clock()
    ep, user_msg, _ = _sealed(store, clock, text="我住在成都。")
    with store.transaction() as conn:
        conn.execute("UPDATE episodes SET content_hash = 'tampered' WHERE id = ?", (ep.id,))
    extractor = FakeExtractor(_batch(user_msg.content, user_msg.message_id))
    worker = MemoryWorker(
        store, extractor=extractor, now=clock, worker_id="worker-integrity"
    )

    outcome = worker.run_once(scope="alice")
    assert outcome is not None
    assert outcome.status == "failed"
    assert outcome.attempts == 1
    assert "hash" in (outcome.error or "").lower()
    assert extractor.calls == 0
    job = list_jobs(store, scope="alice", type="extract_episode")[0]
    stored = get_job(store, job.id)
    assert stored is not None and stored.status == "failed"
    assert MemoryService(store, scope="alice").list() == []


def test_replaying_extraction_is_idempotent_and_auditable(store):
    clock = Clock()
    ep, user_msg, _ = _sealed(store, clock, text="我住在成都，喜欢喝手冲咖啡。")
    extractor = FakeExtractor(_batch(user_msg.content, user_msg.message_id))
    worker = MemoryWorker(store, extractor=extractor, now=clock, worker_id="worker-replay")
    first = worker.run_once(scope="alice")
    assert first is not None and first.status == "done"
    first_job = list_jobs(store, scope="alice", type="extract_episode")[0]

    # 进程崩溃后可能用新任务重放同一个已封存 Episode；不能产生新的语义
    # 记忆，而且每条候选仍要有审计记录。
    replay = enqueue_job(
        store,
        "extract_episode",
        "alice",
        target_id=ep.id,
        dedupe_key="manual-replay",
        meta={"content_hash": ep.content_hash},
        now=clock(),
    )
    second = worker.run_once(scope="alice")
    assert second is not None and second.job_id == replay.id
    assert second.status == "done"
    assert second.result["counts"] == {"deduplicated": 2}
    assert len(MemoryService(store, scope="alice").list()) == 2
    assert [row["status"] for row in list_candidates(store, job_id=replay.id)] == [
        "deduplicated",
        "deduplicated",
    ]
    # 第一条任务的审计记录保持完整。
    assert [row["status"] for row in list_candidates(store, job_id=first_job.id)] == [
        "added",
        "added",
    ]


def test_drain_respects_budget_and_default_handler_metadata(store):
    clock = Clock()
    ep1, msg1, _ = _sealed(store, clock, text="我住在成都，喜欢喝手冲咖啡。", session="s1")
    ep2, msg2, _ = _sealed(store, clock, text="我现在住在上海，也喜欢喝手冲咖啡。", session="s2")
    # 处理器可使用每批候选自己的元数据；一个共享抽取器即可。
    extractor = FakeExtractor(_batch(msg1.content, msg1.message_id))
    worker = MemoryWorker(store, extractor=extractor, now=clock, worker_id="worker-budget")
    outcomes = worker.drain(scope="alice", max_jobs=1)
    assert len(outcomes) == 1 and outcomes[0].status == "done"
    pending = list_jobs(store, scope="alice", status="pending", type="extract_episode")
    assert len(pending) == 1
    # 第二个情节自带引用：新的用户权威位置更新会取代旧槽位，而重复偏好
    # 只会被去重。
    extractor.batch = ExtractionBatch(
        candidates=[
            ExtractionCandidate(
                kind="identity",
                content="用户常住在上海",
                subject_key="location.city",
                importance=4,
                confidence=0.9,
                evidence=(EvidenceCandidate(msg2.message_id, "我现在住在上海"),),
            ),
            ExtractionCandidate(
                kind="preference",
                content="用户喜欢喝手冲咖啡",
                evidence=(EvidenceCandidate(msg2.message_id, "也喜欢喝手冲咖啡"),),
            ),
        ],
        model="fake-extractor",
    )
    outcomes2 = worker.drain(scope="alice", max_jobs=1)
    assert len(outcomes2) == 1 and outcomes2[0].status == "done"
    assert outcomes2[0].result["counts"] == {"superseded": 1, "deduplicated": 1}
    assert ep1.id != ep2.id
    assert worker.run_once(scope="alice") is None
    assert isinstance(worker.handlers["extract_episode"], ExtractEpisodeHandler)
