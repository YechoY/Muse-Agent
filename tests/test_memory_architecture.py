"""静态结构回归：业务规则与 SQLite 访问的分层不变量。"""

from pathlib import Path


REPO = Path(__file__).resolve().parents[1]


def test_memory_service_does_not_execute_sql_directly() -> None:
    source = (REPO / "src" / "muse" / "memory" / "ingest" / "service.py").read_text(
        encoding="utf-8"
    )
    assert ".execute(" not in source
    assert ".executemany(" not in source
    assert ".executescript(" not in source
    assert "import sqlite3" not in source

    repo_source = (REPO / "src" / "muse" / "memory" / "storage" / "repository.py").read_text(
        encoding="utf-8"
    )
    for function in (
        "supporting_quotes",
        "direct_derived_children",
        "find_episode_message",
        "insert_evidence",
        "insert_link",
        "authoritative_observations",
    ):
        assert f"def {function}(" in repo_source
