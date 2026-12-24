"""RAG 检索层单测：全部不联网、不碰真实 Chroma（用 fake 集合/monkeypatch）"""

import sys
import types
from pathlib import Path

import pytest

from muse.core.errors import FatalToolError, RetryableToolError
from muse.rag import bm25, ingest, retrieve
from muse.rag.fusion import rrf_fuse
from muse.rag.retrieve import retrieve as run_retrieve
from muse.tools.rag import rag_search


# ---------------- RRF ----------------

def test_rrf_fuses_ranks_across_channels():
    """同一文档在两路都排第一，融合分高于只在单路排第一的文档"""
    dense = [(0.1, "A"), (0.2, "B")]
    sparse = [(10.0, "A"), (5.0, "C")]
    fused = rrf_fuse([dense, sparse], k=60)
    scores = {text: score for score, text in fused}
    assert scores["A"] == pytest.approx(2 / 61)
    assert scores["B"] == pytest.approx(1 / 62)
    assert scores["C"] == pytest.approx(1 / 62)
    assert [text for _, text in fused][0] == "A"


def test_rrf_only_counts_rank_not_raw_score():
    """原始分数量纲不同也不影响：只看排名"""
    fused = rrf_fuse([[(9999.0, "x")], [(0.0001, "y"), (0.0002, "x")]], k=60)
    assert fused[0][1] == "x"


# ---------------- 文本处理 ----------------

def test_chunk_text_overlaps_and_advances():
    text = "abcdefghij"  # 10 chars
    chunks = ingest.chunk_text(text, chunk_size=4, overlap=2)
    # step=2: abc d / cdef / efgh / ghij / ij
    assert chunks == ["abcd", "cdef", "efgh", "ghij", "ij"]


def test_chunk_text_rejects_bad_overlap():
    with pytest.raises(ValueError):
        ingest.chunk_text("abc", chunk_size=3, overlap=3)
    with pytest.raises(ValueError):
        ingest.chunk_text("abc", chunk_size=3, overlap=-1)


def test_slice_text_uses_markers():
    text = "前言|第一回 起点|第一回 内容 A|第二回 终点|第二回 内容 B"
    # end_marker 是右开区间：包含起始标记，不包含结束标记
    assert ingest.slice_text(text, "第一回 起点", "第二回 终点") == "第一回 起点|第一回 内容 A|"
    with pytest.raises(ValueError):
        ingest.slice_text(text, "不存在", "")


def test_split_chapters():
    text = "封面\n第一回 甲\n正文一\n第二回 乙\n正文二"
    chapters = ingest.split_chapters(text)
    assert [c[0] for c in chapters] == ["第一回 甲", "第二回 乙"]
    assert chapters[0][1].endswith("正文一\n")


def test_ingest_text_embeds_before_touching_collection(monkeypatch):
    """embedding 失败时不能先删旧数据；这条命令曾经把整库删空再报错。"""
    calls = []
    monkeypatch.setattr(ingest, "RAG_EMBEDDING_MODEL", "fake-embed")
    monkeypatch.setattr(ingest, "resolve_collection", lambda name: "docs")
    monkeypatch.setattr(ingest, "delete_collection", lambda name: calls.append(("delete", name)))
    monkeypatch.setattr(ingest, "get_collection", lambda name: calls.append(("get", name)))

    def fail_embed(texts):
        calls.append(("embed", list(texts)))
        raise RuntimeError("embedding unavailable")

    monkeypatch.setattr(ingest, "embed_texts", fail_embed)
    with pytest.raises(RuntimeError, match="embedding unavailable"):
        ingest.ingest_text("旧承诺不能丢", source="承诺.txt", replace=True)
    assert [call[0] for call in calls] == ["embed"]


def test_cli_replace_prepares_all_files_before_deleting(monkeypatch):
    """--replace 遇到第二个文件 embedding 失败，也不能先清空已有知识库。"""
    calls = []
    inputs = [(Path("a.txt"), "a.txt"), (Path("b.txt"), "b.txt")]
    monkeypatch.setattr(ingest, "collect_inputs", lambda raw: inputs)
    monkeypatch.setattr(ingest, "resolve_collection", lambda name: "docs")
    monkeypatch.setattr(ingest, "delete_collection", lambda name: calls.append(("delete", name)))
    monkeypatch.setattr(ingest, "bm25", types.SimpleNamespace(clear_cache=lambda: None))

    def prepare(path, source, section_regex=""):
        calls.append(("prepare", source))
        if source == "b.txt":
            raise RuntimeError("embedding unavailable")
        return ingest._PreparedIngest(source=source, chunks=[], vectors=[])

    monkeypatch.setattr(ingest, "_prepare_file", prepare)
    with pytest.raises(RuntimeError, match="embedding unavailable"):
        ingest.main(["--file", "unused", "--replace"])
    assert calls == [("prepare", "a.txt"), ("prepare", "b.txt")]


def test_cli_replace_deletes_once_then_writes_prepared(monkeypatch):
    calls = []
    inputs = [(Path("a.txt"), "a.txt"), (Path("b.txt"), "b.txt")]
    monkeypatch.setattr(ingest, "collect_inputs", lambda raw: inputs)
    monkeypatch.setattr(ingest, "resolve_collection", lambda name: "docs")
    monkeypatch.setattr(ingest, "bm25", types.SimpleNamespace(clear_cache=lambda: None))
    monkeypatch.setattr(
        ingest,
        "_prepare_file",
        lambda path, source, section_regex="": calls.append(("prepare", source)) or source,
    )
    monkeypatch.setattr(ingest, "delete_collection", lambda name: calls.append(("delete", name)))
    monkeypatch.setattr(
        ingest,
        "_write_prepared",
        lambda name, prepared: calls.append(("write", prepared, name)) or 1,
    )
    assert ingest.main(["--file", "a.txt", "--file", "b.txt", "--replace"]) == 0
    assert calls == [
        ("prepare", "a.txt"),
        ("prepare", "b.txt"),
        ("delete", "docs"),
        ("write", "a.txt", "docs"),
        ("write", "b.txt", "docs"),
    ]


# ---------------- 检索编排与降级 ----------------

@pytest.fixture
def fake_channels(monkeypatch: pytest.MonkeyPatch):
    """替换 BM25 / 稠密召回 / 精排，默认都成功"""
    calls: dict[str, list] = {"bm25": [], "dense": [], "rerank": []}

    def fake_bm25(question, top_k=20, collection=None):
        calls["bm25"].append(question)
        return [(5.0, "B"), (4.0, "A")]

    def fake_dense(question, top_k=20, collection=None):
        calls["dense"].append(question)
        return [(0.1, "A"), (0.4, "C")]

    def fake_rerank(question, candidates, top_n=3):
        calls["rerank"].append([text for _, text in candidates])
        return [(0.9, "A"), (0.5, "B"), (0.1, "C")][:top_n]

    monkeypatch.setattr(retrieve.bm25, "search", fake_bm25)
    monkeypatch.setattr(retrieve, "retrieve_dense", fake_dense)
    monkeypatch.setattr(retrieve, "rerank", fake_rerank)
    return calls


def test_retrieve_runs_both_channels_then_rerank(fake_channels):
    result = run_retrieve("桃园三结义", top_n=2, min_score=0)
    assert result["channels"] == ["bm25", "dense"]
    assert result["degraded"] == []
    assert [h["text"] for h in result["hits"]] == ["A", "B"]
    # rerank 拿到的是 RRF 融合后的候选，A 因两路都出现而排最前
    assert fake_channels["rerank"][0][0] == "A"
    assert set(fake_channels["rerank"][0]) == {"A", "B", "C"}


def test_retrieve_reports_per_stage_timings(fake_channels):
    """延迟拆分：每个检索阶段都有独立计时，且总耗时覆盖各阶段之和"""
    result = run_retrieve("桃园三结义", top_n=2, min_score=0)
    timings = result["timings_ms"]
    assert {"bm25", "dense", "fuse", "rerank", "metadata", "setup"} <= set(timings)
    assert all(v >= 0 for v in timings.values())
    assert sum(timings.values()) == pytest.approx(result["elapsed_ms"], abs=0.05)


def test_retrieve_still_reports_timings_when_degraded(fake_channels, monkeypatch: pytest.MonkeyPatch):
    """降级（dense 失败）时阶段计时依然存在且非负"""
    def broken_dense(question, top_k=20, collection=None):
        raise ConnectionError("embedding timeout")

    monkeypatch.setattr(retrieve, "retrieve_dense", broken_dense)
    result = run_retrieve("桃园三结义")
    assert result["timings_ms"]["dense"] >= 0
    assert result["timings_ms"]["bm25"] >= 0
    assert sum(result["timings_ms"].values()) == pytest.approx(result["elapsed_ms"], abs=0.05)


def test_retrieve_degrades_when_dense_fails(fake_channels, monkeypatch: pytest.MonkeyPatch):
    def broken_dense(question, top_k=20, collection=None):
        raise ConnectionError("embedding timeout")

    monkeypatch.setattr(retrieve, "retrieve_dense", broken_dense)
    result = run_retrieve("桃园三结义")
    assert result["channels"] == ["bm25"]
    assert any("dense" in d and "embedding timeout" in d for d in result["degraded"])
    assert result["hits"]  # 仍然有结果


def test_retrieve_falls_back_to_rrf_when_rerank_fails(fake_channels, monkeypatch: pytest.MonkeyPatch):
    def broken_rerank(question, candidates, top_n=3):
        raise RuntimeError("rerank 500")

    monkeypatch.setattr(retrieve, "rerank", broken_rerank)
    result = run_retrieve("桃园三结义")
    assert any("rerank" in d and "500" in d for d in result["degraded"])
    assert result["hits"][0]["text"] == "A"  # RRF 顺序，A 两路都命中排第一
    assert len(result["hits"]) <= 3


def test_retrieve_raises_only_when_all_channels_fail(fake_channels, monkeypatch: pytest.MonkeyPatch):
    def broken(question, top_k=20, collection=None):
        raise ConnectionError("down")

    monkeypatch.setattr(retrieve.bm25, "search", broken)
    monkeypatch.setattr(retrieve, "retrieve_dense", broken)
    with pytest.raises(RuntimeError, match="两路召回均失败"):
        run_retrieve("桃园三结义")


def test_retrieve_applies_min_score_threshold(fake_channels):
    """精排分数低于阈值的片段被过滤，全部过滤后 answerable=False 并给出原因码"""
    result = run_retrieve("桃园三结义", top_n=3, min_score=0.6)
    assert [h["text"] for h in result["hits"]] == ["A"]
    assert result["answerable"] is True
    assert result["min_score"] == 0.6

    empty = run_retrieve("桃园三结义", top_n=3, min_score=0.95)
    assert empty["hits"] == []
    assert empty["answerable"] is False
    assert empty["reason"] == "no_relevant_chunks"


def test_retrieve_min_score_zero_disables_threshold(fake_channels):
    """阈值 0 表示不启用：精排结果全部保留"""
    result = run_retrieve("桃园三结义", top_n=3, min_score=0)
    assert [h["text"] for h in result["hits"]] == ["A", "B", "C"]
    assert result["answerable"] is True
    assert result["min_score"] == 0


def test_retrieve_no_threshold_when_rerank_fails(fake_channels, monkeypatch: pytest.MonkeyPatch):
    """精排失败时分数不确定，退回 RRF 顺序，不应该用 min_score 把结果清空"""
    def broken_rerank(question, candidates, top_n=3):
        raise RuntimeError("rerank 500")

    monkeypatch.setattr(retrieve, "rerank", broken_rerank)
    result = run_retrieve("桃园三结义", top_n=3, min_score=0.9)
    assert result["hits"][0]["text"] == "A"
    assert result["answerable"] is True
    assert any("rerank" in d for d in result["degraded"])


# ---------------- 工具包装 ----------------

def test_rag_search_formats_hits(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        "muse.tools.rag.rag_retrieve.retrieve",
        lambda query, **kw: {
            "query": query,
            "hits": [{"score": 0.9, "text": "桃园结义的三兄弟是刘备、关羽、张飞"}],
            "channels": ["bm25", "dense"],
            "degraded": [],
        },
    )
    out = rag_search("桃园结义是谁", top_n=1)
    assert "桃园结义的三兄弟" in out
    assert "[片段1] score=0.9000" in out
    assert "[片段N]" in out  # 要求在回答中用片段编号标注引用


def test_rag_search_no_hits_tells_model_to_refuse(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        "muse.tools.rag.rag_retrieve.retrieve",
        lambda query, **kw: {
            "query": query,
            "hits": [],
            "answerable": False,
            "reason": "no_relevant_chunks",
            "min_score": 0.6,
            "degraded": [],
        },
    )
    out = rag_search("关羽的生日是哪天", top_n=3)
    assert "没有找到" in out and "0.60" in out
    assert "不要凭记忆编造" in out
    assert "[片段" not in out


def test_rag_search_rejects_empty_query():
    with pytest.raises(FatalToolError):
        rag_search("   ")


def test_rag_search_rejects_bad_top_n():
    with pytest.raises(FatalToolError):
        rag_search("x", top_n=0)
    with pytest.raises(FatalToolError):
        rag_search("x", top_n=11)


def test_rag_search_timeout_is_retryable(monkeypatch: pytest.MonkeyPatch):
    def timeout(*a, **kw):
        raise TimeoutError("cloud timed out")

    monkeypatch.setattr("muse.tools.rag.rag_retrieve.retrieve", timeout)
    with pytest.raises(RetryableToolError):
        rag_search("桃园结义")


def test_rag_search_config_error_is_fatal(monkeypatch: pytest.MonkeyPatch):
    def boom(*a, **kw):
        raise RuntimeError("两路召回均失败")

    monkeypatch.setattr("muse.tools.rag.rag_retrieve.retrieve", boom)
    with pytest.raises(FatalToolError):
        rag_search("桃园结义")


# ---------------- BM25 ----------------

def test_bm25_search_ranks_matching_doc_first(monkeypatch: pytest.MonkeyPatch):
    class FakeCollection:
        def get(self, include=None):
            return {"documents": [
                "曹操刺杀董卓失败",
                "桃园三结义三人结为兄弟",
                "关羽过五关斩六将",
                "诸葛亮草船借箭",
                "刘备三顾茅庐请诸葛亮",
            ]}

    monkeypatch.setattr(bm25, "get_collection", lambda *a, **k: FakeCollection())
    bm25.clear_cache()
    bm25._tokenize_cache.clear()
    hits = bm25.search("桃园三结义", top_k=2)
    assert "桃园三结义" in hits[0][1]
    assert hits[0][0] > hits[1][0]


def test_bm25_empty_index_raises(monkeypatch: pytest.MonkeyPatch):
    class EmptyCollection:
        def get(self, include=None):
            return {"documents": []}

    monkeypatch.setattr(bm25, "get_collection", lambda *a, **k: EmptyCollection())
    bm25.clear_cache()
    with pytest.raises(RuntimeError, match="知识库为空"):
        bm25.search("桃园")
