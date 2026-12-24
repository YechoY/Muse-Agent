"""关系/自我模型投影：可重建、带证据、区分评价与事实、遵守隐私与 scope。"""

from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path

import pytest

from muse.memory.contracts.entities import normalize_entity_key
from muse.memory.ingest.episodes import EpisodeRecorder
from muse.memory.ingest.extractor import (
    EvidenceCandidate,
    ExtractionBatch,
    ExtractionCandidate,
    parse_extraction_response,
)
from muse.memory.contracts.kinds import LINK_RELATIONS
from muse.memory.contracts.models import STATUS_ACTIVE, STATUS_SUPERSEDED
from muse.memory.evolution.projection import MemoryProjectionService
from muse.memory.ingest.service import MemoryService
from muse.memory.storage.store import SqliteMemoryStore
from muse.memory.ingest.worker import MemoryWorker
from muse.tools import memory as memory_tools


@pytest.fixture
def tmp_path():
    base = Path(__file__).resolve().parent / "_tmp"
    base.mkdir(exist_ok=True)
    directory = base / ("projection_" + uuid.uuid4().hex)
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
    s = SqliteMemoryStore(tmp_path / "memory" / "memory.db")
    try:
        yield s
    finally:
        s.close()


def _episode_with_user_message(store, scope: str, session: str, text: str):
    recorder = EpisodeRecorder(store, scope=scope)
    episode = recorder.ensure_open_episode(
        session, started_at="2026-12-22T20:00:00+00:00"
    )
    message = recorder.append_message(
        episode.id,
        "user",
        text,
        occurred_at="2026-12-22T20:01:00+00:00",
    )
    return recorder, episode, message


def test_relationship_projection_groups_facts_and_separates_appraisal(store):
    _recorder, episode, message = _episode_with_user_message(
        store, "default", "s1", "小王是我大学同学，平时喜欢喝乌龙茶。"
    )
    service = MemoryService(store)
    first = service.remember(
        "小王是用户的大学同学",
        kind="identity",
        subject_key="person.xiaowang.role",
        evidence_message_id=message.message_id,
        evidence_quote="小王是我大学同学",
        entity_key="Person:小王",
    )
    second = service.remember(
        "小王喜欢喝乌龙茶",
        kind="preference",
        subject_key="person.xiaowang.drink",
        evidence_message_id=message.message_id,
        evidence_quote="喜欢喝乌龙茶",
        entity_key="person:小王",
    )
    appraisal = service.remember(
        "用户认为小王是值得信赖的搭档",
        kind="appraisal",
        evidence_message_id=message.message_id,
        evidence_quote="小王是我大学同学",
        entity_key="person:小王",
    )
    assert {first.action, second.action, appraisal.action} == {"added"}

    projection = MemoryProjectionService(store).relationship("PERSON:小王")
    assert projection["view"] == "relationship"
    assert projection["entity_key"] == "person:小王"
    assert {fact["content"] for fact in projection["facts"]} == {
        "小王是用户的大学同学",
        "小王喜欢喝乌龙茶",
    }
    assert projection["facts"][0]["evidence"][0]["quote"]
    assert projection["facts"][0]["evidence"][0]["episode_id"] == episode.id
    assert len(projection["appraisals"]) == 1
    assert projection["appraisals"][0]["author"] == "agent"
    assert projection["appraisals"][0]["revisable"] is True
    assert projection["shared_episodes"][0]["id"] == episode.id
    assert "不是用户事实" in projection["disclosure"]

    filtered = MemoryProjectionService(store).relationship("person:小王", query="乌龙")
    assert [fact["content"] for fact in filtered["facts"]] == ["小王喜欢喝乌龙茶"]
    assert filtered["appraisals"] == []

    limited = MemoryProjectionService(store).relationship("person:小王", limit=1)
    assert limited["truncated"] is True
    assert len(limited["facts"]) + len(limited["appraisals"]) == 1

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(memory_tools, "get_store", lambda: store)
    try:
        view = json.loads(memory_tools.memory_relationship("person:小王", query="乌龙"))
    finally:
        monkeypatch.undo()
    assert view["view"] == "relationship"
    assert view["facts"][0]["content"] == "小王喜欢喝乌龙茶"


def test_correction_inherits_entity_and_projection_keeps_history(store):
    recorder, episode, message = _episode_with_user_message(
        store, "default", "s1", "小王喜欢喝乌龙茶。"
    )
    service = MemoryService(store)
    old = service.remember(
        "小王喜欢喝乌龙茶",
        kind="preference",
        subject_key="person.xiaowang.drink",
        evidence_message_id=message.message_id,
        evidence_quote="小王喜欢喝乌龙茶",
        entity_key="person:小王",
    ).item
    assert old is not None
    new_message = recorder.append_message(
        episode.id,
        "user",
        "更正一下，小王现在喜欢喝绿茶，不喝乌龙茶了。",
        occurred_at="2026-12-22T20:02:00+00:00",
    )

    result = service.correct(
        old.id,
        "小王现在喜欢喝绿茶",
        evidence_message_id=new_message.message_id,
        evidence_quote="小王现在喜欢喝绿茶",
    )
    assert result.action == "corrected"
    assert store.get(old.id).status == STATUS_SUPERSEDED

    projection = MemoryProjectionService(store).relationship("person:小王")
    assert [fact["content"] for fact in projection["facts"]] == ["小王现在喜欢喝绿茶"]
    assert projection["history"][0]["id"] == old.id
    assert projection["history"][0]["status"] == STATUS_SUPERSEDED
    assert projection["facts"][0]["evidence"][0]["message_id"] == new_message.message_id
    active = service.search("绿茶")
    assert any(memory.id == result.item.id for memory in active)


def test_projection_privacy_and_scope_isolation(store):
    _recorder, _episode, message = _episode_with_user_message(
        store, "default", "s1", "小王喜欢喝乌龙茶，这件事别告诉别人。"
    )
    service = MemoryService(store)
    normal = service.remember(
        "小王喜欢喝乌龙茶",
        evidence_message_id=message.message_id,
        evidence_quote="小王喜欢喝乌龙茶",
        entity_key="person:小王",
    )
    private = service.remember(
        "小王在准备一个暂时保密的项目",
        evidence_message_id=message.message_id,
        evidence_quote="这件事别告诉别人",
        entity_key="person:小王",
        sensitivity="private",
    )
    local = service.remember(
        "小王有一条只允许留在本机的记录",
        evidence_message_id=message.message_id,
        evidence_quote="这件事别告诉别人",
        entity_key="person:小王",
        sensitivity="local_only",
    )
    assert normal.action == private.action == local.action == "added"

    default = MemoryProjectionService(store).relationship("person:小王")
    assert [fact["id"] for fact in default["facts"]] == [normal.item.id]
    assert default["hidden_count"] == 2
    with_private = MemoryProjectionService(store).relationship(
        "person:小王", include_private=True
    )
    assert {fact["id"] for fact in with_private["facts"]} == {
        normal.item.id,
        private.item.id,
    }
    assert with_private["hidden_count"] == 1

    _other_recorder, _other_episode, other_message = _episode_with_user_message(
        store, "other", "s2", "小王住在上海。"
    )
    other_item = service.remember(
        "小王住在上海",
        scope="other",
        evidence_message_id=other_message.message_id,
        evidence_quote="小王住在上海",
        entity_key="person:小王",
    )
    assert other_item.action == "added"
    assert MemoryProjectionService(store).relationship("person:小王")["facts"][0]["id"] == normal.item.id
    other_view = MemoryProjectionService(store, scope="other").relationship("person:小王")
    assert [fact["id"] for fact in other_view["facts"]] == [other_item.item.id]
    assert other_view["facts"][0]["content"] == "小王住在上海"


def test_self_model_uses_self_entity_and_validates_inputs(store):
    _recorder, _episode, message = _episode_with_user_message(
        store, "default", "s1", "你以后回答前先查证据，不确定就说不确定。"
    )
    service = MemoryService(store)
    service.remember(
        "助手承诺回答前先查证据，不确定时明确说不确定",
        kind="preference",
        evidence_message_id=message.message_id,
        evidence_quote="回答前先查证据，不确定就说不确定",
        entity_key="SELF:MUSE",
    )
    service.remember(
        "助手认为自己最近容易在不确定时说得太满",
        kind="appraisal",
        evidence_message_id=message.message_id,
        evidence_quote="不确定就说不确定",
        entity_key="self:muse",
    )

    view = MemoryProjectionService(store).self_model()
    assert view["view"] == "self_model"
    assert view["entity_key"] == "self:muse"
    assert view["facts"][0]["id"]
    assert view["appraisals"][0]["author"] == "agent"

    with pytest.raises(ValueError, match="entity_key"):
        MemoryProjectionService(store).relationship("")
    with pytest.raises(ValueError, match="limit"):
        MemoryProjectionService(store).relationship("person:小王", limit=True)
    with pytest.raises(ValueError, match="query"):
        MemoryProjectionService(store).relationship("person:小王", query=123)


def test_entity_links_are_validated_and_extractor_keeps_entity_key(store):
    assert normalize_entity_key(" Project:Muse ") == "project:muse"
    assert normalize_entity_key("SELF:MUSE") == "self:muse"
    assert "about" in LINK_RELATIONS

    _recorder, _episode, message = _episode_with_user_message(
        store, "default", "s1", "小王喜欢喝乌龙茶。"
    )
    raw = json.dumps(
        {
            "candidates": [
                {
                    "kind": "preference",
                    "content": "小王喜欢喝乌龙茶",
                    "subject_key": "person.xiaowang.drink",
                    "entity_key": "Person:小王",
                    "evidence": [
                        {"message_id": message.message_id, "quote": "喜欢喝乌龙茶"}
                    ],
                },
                {
                    "kind": "preference",
                    "content": "另一条非法实体候选",
                    "entity_key": "x" * 200,
                    "evidence": [
                        {"message_id": message.message_id, "quote": "喜欢喝乌龙茶"}
                    ],
                },
            ]
        },
        ensure_ascii=False,
    )
    batch = parse_extraction_response(raw, {message.message_id: message})
    assert len(batch.candidates) == 1
    assert batch.candidates[0].entity_key == "person:小王"
    assert batch.rejected and batch.rejected[0]["reason"].startswith("entity_key")

    with pytest.raises(ValueError, match="entity_key"):
        service = MemoryService(store)
        service.remember(
            "非法实体键",
            evidence_message_id=message.message_id,
            evidence_quote="小王喜欢喝乌龙茶",
            entity_key=123,
        )


def test_worker_propagates_extracted_entity_to_projection(store):
    recorder = EpisodeRecorder(store, scope="alice")
    episode = recorder.ensure_open_episode(
        "s1", started_at="2026-12-22T20:00:00+00:00"
    )
    message = recorder.append_message(
        episode.id,
        "user",
        "小王喜欢喝乌龙茶。",
        occurred_at="2026-12-22T20:01:00+00:00",
    )
    assert recorder.seal_episode(episode.id) is not None

    batch = ExtractionBatch(
        candidates=[
            ExtractionCandidate(
                kind="preference",
                content="小王喜欢喝乌龙茶",
                subject_key="person.xiaowang.drink",
                entity_key="person:小王",
                evidence=(
                    EvidenceCandidate(message.message_id, "小王喜欢喝乌龙茶"),
                ),
            )
        ],
        model="fake-extractor",
    )

    class FakeExtractor:
        model = "fake-extractor"
        prompt_version = "fake-prompt.v1"
        schema_version = "fake-schema.v1"
        extractor_version = "fake-extractor.v1"

        def extract(self, _episode, _messages):
            return batch

    outcome = MemoryWorker(
        store,
        extractor=FakeExtractor(),
        worker_id="worker-projection-test",
    ).run_once(scope="alice")
    assert outcome is not None and outcome.status == "done"
    assert outcome.result is not None
    assert outcome.result["counts"] == {"added": 1}
    assert outcome.result["outcomes"][0]["entity_key"] == "person:小王"

    projection = MemoryProjectionService(store, scope="alice").relationship("person:小王")
    assert [fact["content"] for fact in projection["facts"]] == ["小王喜欢喝乌龙茶"]
    assert projection["facts"][0]["evidence"][0]["message_id"] == message.message_id
