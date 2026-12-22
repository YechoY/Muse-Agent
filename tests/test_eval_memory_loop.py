"""确定性薄纵切评测，不访问网络、不调用 LLM。"""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path

import pytest

from muse.eval.memory_loop import evaluate


@pytest.fixture
def tmp_path():
    base = Path(__file__).resolve().parent / "_tmp"
    base.mkdir(exist_ok=True)
    d = base / ("eval_memory_loop_" + uuid.uuid4().hex)
    d.mkdir()
    try:
        yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)
        try:
            base.rmdir()
        except OSError:
            pass


def test_memory_loop_vertical_slice_passes_every_check(tmp_path):
    report = evaluate(tmp_path)
    assert report["all_passed"] is True, report["checks"]
    assert report["passed"] == report["total"]
    assert report["total"] >= 10
    names = {check["name"] for check in report["checks"]}
    assert {
        "reopen_recall",
        "correction_supersedes",
        "snapshot_rollback_restores_state_and_fts",
        "forget_after_rollback",
        "memory_to_proactive_followup",
        "followup_is_idempotent",
    } <= names
