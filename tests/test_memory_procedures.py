"""程序记忆（SOP）：证据 → draft → 人工批准 → 召回/使用 → 修订/退役。"""

from __future__ import annotations

import json
import re
import shutil
import uuid
from pathlib import Path

import pytest

from muse import config as muse_config
from muse.memory.ingest.episodes import EpisodeRecorder
from muse.memory.contracts.models import (
    PROCEDURE_ACTIVE,
    PROCEDURE_DRAFT,
    PROCEDURE_RETIRED,
)
from muse.memory.evolution.procedures import ProcedureService
from muse.memory.recall.recall_assembly import assemble_memory_context
from muse.memory.ingest.service import EvidenceRef
from muse.memory.storage.store import SqliteMemoryStore
from muse.tools import memory as memory_tools


@pytest.fixture
def tmp_path():
    base = Path(__file__).resolve().parent / "_tmp"
    base.mkdir(exist_ok=True)
    directory = base / ("procedures_" + uuid.uuid4().hex)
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


def _user_message(store, scope="default"):
    recorder = EpisodeRecorder(store, scope=scope)
    episode = recorder.ensure_open_episode(
        "s1", started_at="2026-12-23T02:00:00+00:00"
    )
    message = recorder.append_message(
        episode.id,
        "user",
        "以后代码评审就先跑测试，再检查报错，最后列出风险。",
        occurred_at="2026-12-23T02:01:00+00:00",
    )
    return recorder, episode, message


def _draft(service, message, *, when="审查代码或 PR 时", body=None):
    return service.propose_procedure(
        "代码评审流程",
        when,
        body or "1. 先运行测试\n2. 再检查报错\n3. 最后列出风险",
        evidence=EvidenceRef(message_id=message.message_id, quote="先跑测试"),
        source="test",
    )


def test_draft_needs_approval_and_active_procedure_is_recalled(store):
    _recorder, _episode, message = _user_message(store)
    service = ProcedureService(store)
    draft = _draft(service, message)
    assert draft.status == PROCEDURE_DRAFT
    assert service.search_procedures("代码评审") == []
    assert service.search_procedures("代码评审", allowed_sensitivities={"normal"}) == []

    approved = service.approve_procedure(draft.id)
    assert approved.status == PROCEDURE_ACTIVE
    hits = service.search_procedures("代码评审")
    assert [p.id for p in hits] == [draft.id]

    context = assemble_memory_context("代码评审流程是什么", store=store, top_k=3)
    assert context.procedure_ids == (draft.id,)
    assert "程序记忆" in context.text
    assert "先运行测试" in context.text
    assert "步骤摘要" in context.text

    detail = service.get_procedure(draft.id)
    assert detail is not None
    assert detail["procedure"].status == PROCEDURE_ACTIVE
    assert detail["evidence"][0].quote == "先跑测试"
    assert [ev["action"] for ev in detail["history"]] == ["proposed", "approved"]

    usage = service.record_outcome(draft.id, success=True)
    bad = service.record_outcome(draft.id, success=False)
    assert usage.success_count == 1
    assert bad.failure_count == 1
    retired = service.retire_procedure(draft.id, reason="改为新流程")
    assert retired.status == PROCEDURE_RETIRED
    assert service.search_procedures("代码评审") == []
    context = assemble_memory_context("代码评审流程是什么", store=store, top_k=3)
    assert context.procedure_ids == ()
    assert service.get_procedure(draft.id)["procedure"].status == PROCEDURE_RETIRED


def test_procedure_requires_real_evidence(store):
    _recorder, _episode, message = _user_message(store)
    service = ProcedureService(store)
    with pytest.raises(ValueError, match="supports"):
        service.propose_procedure(
            "无依据流程", "任何时候", "凭空步骤",
        )
    with pytest.raises(ValueError, match="证据"):
        service.propose_procedure(
            "错误引用", "任何时候", "步骤",
            evidence=EvidenceRef(message_id=message.message_id, quote="从不存在的引文"),
        )
    assert service.list_procedures(status="draft") == []


def test_revision_creates_new_draft_retires_old_and_keeps_link(store):
    _recorder, _episode, message = _user_message(store)
    service = ProcedureService(store)
    v1 = _draft(service, message)
    service.approve_procedure(v1.id)

    v2 = service.revise_procedure(
        v1.id,
        name="代码评审流程（新版）",
        body_md="1. 先运行相关测试\n2. 再检查变更和报错\n3. 最后列出风险",
    )
    assert v2.id != v1.id
    assert v2.version == 2
    assert v2.status == PROCEDURE_DRAFT
    assert v2.supersedes_id == v1.id
    assert service.get_procedure(v1.id)["procedure"].status == PROCEDURE_RETIRED
    assert service.search_procedures("代码评审") == []

    service.approve_procedure(v2.id)
    hits = service.search_procedures("代码评审")
    assert [p.id for p in hits] == [v2.id]
    detail = service.get_procedure(v2.id)
    assert any(
        link.relation == "supersedes" and link.from_id == v2.id and link.to_id == v1.id
        for link in detail["links"]
    )
    assert [ev.quote for ev in detail["evidence"]] == ["先跑测试"]


def test_procedure_sensitivity_scope_and_disable_are_respected(store, monkeypatch):
    _recorder, _episode, message = _user_message(store, scope="work")
    service = ProcedureService(store, scope="work")
    private = service.propose_procedure(
        "秘密代码评审流程", "审查密钥相关代码时", "不要写入日志",
        evidence=EvidenceRef(message_id=message.message_id, quote="先跑测试"),
        sensitivity="private",
        scope="work",
    )
    service.approve_procedure(private.id)
    assert service.search_procedures("密钥") == []
    assert all(p.id != private.id for p in service.list_procedures())

    public = service.propose_procedure(
        "公开代码评审流程", "审查普通代码时", "先跑测试",
        evidence=EvidenceRef(message_id=message.message_id, quote="先跑测试"),
        scope="work",
    )
    service.approve_procedure(public.id)
    assert service.search_procedures("代码评审")[0].id == public.id
    assert all(p.id != public.id for p in ProcedureService(store, scope="default").list_procedures())
    assert all(
        p.id != public.id
        for p in service.search_procedures("代码评审", scope="default")
    )

    monkeypatch.setattr(muse_config.CONFIG.memory.procedures, "enabled", False)
    assert service.search_procedures("代码评审") == []
    context = assemble_memory_context("代码评审流程", scope="work", store=store)
    assert public.id not in context.procedure_ids

    monkeypatch.setattr(muse_config.CONFIG.memory.procedures, "enabled", True)
    monkeypatch.setattr(muse_config.CONFIG.memory.recall, "procedure_top_k", 0)
    context = assemble_memory_context("代码评审流程", scope="work", store=store)
    assert public.id not in context.procedure_ids


def test_memory_tools_propose_draft_then_search_and_get_after_approval(
    store, monkeypatch
):
    monkeypatch.setattr(memory_tools, "get_store", lambda: store)
    recorder, episode, _message = _user_message(store)
    reply = memory_tools.memory_procedure_propose(
        "代码评审流程",
        "审查代码或 PR 时",
        "1. 先跑测试\n2. 检查报错\n3. 列出风险",
        evidence_quote="先跑测试",
    )
    assert "draft" in reply
    match = re.search(r"proc_[0-9a-f]+", reply)
    assert match
    pid = match.group(0)

    assert "没有找到" in memory_tools.memory_search("代码评审", kind="procedure")
    assert pid not in memory_tools.memory_search("代码评审")

    service = ProcedureService(store)
    service.approve_procedure(pid)
    search = memory_tools.memory_search("代码评审", kind="procedure")
    assert pid in search
    assert "先跑测试" in search
    detail = json.loads(memory_tools.memory_get(pid))
    assert detail["procedure"]["status"] == PROCEDURE_ACTIVE
    assert detail["evidence"][0]["quote"] == "先跑测试"

    recorder.seal_episode(episode.id)
    summary = memory_tools.memory_consolidate()
    assert "当前生效 0 条" in summary
