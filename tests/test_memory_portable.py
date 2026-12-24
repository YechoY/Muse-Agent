"""记忆可读导出、快照与回滚（离线，独立临时库）。"""

from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path

import pytest

from muse.memory.evolution import portable
from muse.memory.ingest.pipeline import write_memory
from muse.memory.recall import recall_memories
from muse.memory.storage.store import SqliteMemoryStore


@pytest.fixture
def tmp_path():
    base = Path(__file__).resolve().parent / "_tmp"
    base.mkdir(exist_ok=True)
    d = base / ("portable_" + uuid.uuid4().hex)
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
    s = SqliteMemoryStore(tmp_path / "memory.db")
    try:
        yield s
    finally:
        s.close()


def test_markdown_and_jsonl_exports_keep_audit_state(store):
    old = write_memory(
        "用户喜欢喝美式咖啡",
        category="preference",
        subject="咖啡偏好",
        importance=4,
        evidence="用户原话：早上必喝美式",
        store=store,
    )
    new = write_memory(
        "用户现在不喝咖啡了",
        category="preference",
        subject="咖啡偏好",
        importance=4,
        evidence="用户说：最近戒咖啡了",
        store=store,
    )
    markdown = portable.export_markdown(store, scope="default", include_history=True)
    assert "# Muse Memory Export" in markdown
    assert old.item.content in markdown
    assert new.item.content in markdown
    assert "superseded" in markdown
    assert "## History" in markdown
    assert old.item.id in markdown and new.item.id in markdown
    assert "咖啡偏好" in markdown

    rows = [json.loads(line) for line in portable.export_jsonl(store).splitlines()]
    assert {row["record"] for row in rows} == {"memory", "history"}
    actions = {row["action"] for row in rows if row["record"] == "history"}
    assert {"created", "superseded"} <= actions
    memory_rows = [row for row in rows if row["record"] == "memory"]
    assert {row["status"] for row in memory_rows} == {"active", "superseded"}


def test_full_snapshot_roundtrip_rolls_back_items_history_and_fts(tmp_path, store):
    old = write_memory(
        "用户住在成都",
        category="profile",
        subject="所在城市",
        importance=5,
        evidence="用户说自己在成都读书",
        store=store,
    )
    snap_dir = tmp_path / "snapshots"
    snapshot = portable.create_snapshot(store, directory=snap_dir, name="before-move")
    assert snapshot.is_file()
    assert snapshot in portable.list_snapshots(snap_dir)

    new = write_memory(
        "用户搬到上海了",
        category="profile",
        subject="所在城市",
        importance=5,
        evidence="用户说：我搬到上海了",
        store=store,
    )
    other = write_memory("用户喜欢喝绿茶", category="preference", store=store)
    assert store.get(old.item.id).status == "superseded"

    result = portable.restore_snapshot(snapshot, store)
    assert result["restored_items"] == 1
    assert store.get(old.item.id).status == "active"
    assert store.get(old.item.id).superseded_by is None
    assert store.get(new.item.id) is None
    assert store.get(other.item.id) is None
    # FTS 在恢复后仍可命中，而不是返回恢复前的旧索引。
    hits = recall_memories("我住在哪里", top_k=8, store=store, touch=False)
    assert [item.id for item in hits] == [old.item.id]
    assert "用户住在成都" in portable.export_markdown(store)


def test_scoped_snapshot_restores_only_its_scope(store):
    alice_old = write_memory("alice 喜欢猫", scope="alice", subject="宠物", store=store)
    bob_old = write_memory("bob 喜欢狗", scope="bob", subject="宠物", store=store)
    snapshot = portable.create_snapshot(
        store,
        directory=store.path.parent / "alice-snaps",
        scope="alice",
        name="alice-only",
    )
    try:
        write_memory("alice 现在喜欢狗", scope="alice", subject="宠物", store=store)
        write_memory("bob 现在喜欢猫", scope="bob", subject="宠物", store=store)
        portable.restore_snapshot(snapshot, store)

        assert store.get(alice_old.item.id).status == "active"
        assert any(item.content == "alice 喜欢猫" for item in recall_memories("宠物", scope="alice", store=store, touch=False))
        # bob 的作用域不在快照里，修改应保留。
        assert any(item.content == "bob 现在喜欢猫" for item in store.list(scope="bob"))
        assert store.get(bob_old.item.id).status == "superseded"
    finally:
        snapshot.unlink(missing_ok=True)


def test_bad_scope_or_file_is_rejected_without_changes(store):
    write_memory("alice 喜欢猫", scope="alice", subject="宠物", store=store)
    snapshot = portable.create_snapshot(store, directory=store.path.parent / "snaps", scope="alice")
    with pytest.raises(ValueError, match="scope"):
        portable.restore_snapshot(snapshot, store, scope="bob")
    assert any(item.content == "alice 喜欢猫" for item in store.list(scope="alice"))

    bad = snapshot.with_name("bad.json")
    bad.write_text('{"format": "not-muse"}', encoding="utf-8")
    with pytest.raises(ValueError, match="快照"):
        portable.load_snapshot(bad)


def test_cli_export_and_cli_restore_confirmation(tmp_path, store, capsys):
    write_memory("用户喜欢美式咖啡", store=store)
    snapshot = portable.create_snapshot(store, directory=tmp_path / "cli_snaps", name="cli")
    output = tmp_path / "memory.md"
    db = str(store.path)
    assert portable.main(["--db", db, "export", "--format", "markdown", "-o", str(output)]) == 0
    assert "用户喜欢美式咖啡" in output.read_text(encoding="utf-8")

    assert portable.main(["--db", db, "snapshot", "list", "--dir", str(snapshot.parent)]) == 0
    assert str(snapshot) in capsys.readouterr().out

    write_memory("用户现在不喝咖啡了", subject="咖啡偏好", store=store)
    assert portable.main(["--db", db, "snapshot", "restore", str(snapshot)]) == 2
    assert "加 --yes" in capsys.readouterr().out
    assert store.get(store.find_duplicate("用户现在不喝咖啡了", "default").id).status == "active"

    assert portable.main(["--db", db, "snapshot", "restore", str(snapshot), "--yes"]) == 0
    assert store.get(store.find_duplicate("用户喜欢美式咖啡", "default").id).status == "active"
