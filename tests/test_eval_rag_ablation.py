"""RAG 检索消融的单测：纯内存假数据，不联网、不碰 Chroma。"""

from muse.eval import rag_ablation
from muse.eval.rag import RagCase


def _dataset():
    return {
        "name": "t",
        "collection": "c",
        "cases": [
            RagCase(
                id="p",
                question="桃园结义有谁",
                answerable=True,
                answer_keywords=["刘备", "关羽", "张飞"],
            ),
            RagCase(id="n", question="无关问题", answerable=False, answer_keywords=[]),
        ],
    }


def _install_fakes(monkeypatch, *, rerank_score=0.9):
    def fake_bm25(question, top_k=20, collection=None):
        if question == "桃园结义有谁":
            return [(5.0, "桃园三结义：刘备、关羽、张飞"), (4.0, "别的片段")]
        return []

    def fake_dense(question, top_k=20, collection=None):
        if question == "桃园结义有谁":
            return [(1.0, "别的片段"), (0.1, "桃园三结义：刘备、关羽、张飞")]
        return [(0.4, "一个看似相关的无关片段")]

    def fake_rerank(question, candidates, top_n=3):
        if question == "桃园结义有谁":
            return [(rerank_score, "桃园三结义：刘备、关羽、张飞"), (0.1, "别的片段")][:top_n]
        return [(0.2, "一个看似相关的无关片段")][:top_n]

    monkeypatch.setattr(rag_ablation.bm25, "search", fake_bm25)
    monkeypatch.setattr(rag_ablation, "retrieve_dense", fake_dense)
    monkeypatch.setattr(rag_ablation, "rerank", fake_rerank)


def test_ablation_scores_four_modes_and_only_rerank_has_refusal(monkeypatch):
    _install_fakes(monkeypatch)
    out = rag_ablation.ablation_eval(_dataset(), top_k=20, top_n=3, min_score=0.6)
    summary = out["summary"]
    modes = summary["modes"]

    assert set(modes) == {"bm25", "dense", "hybrid", "hybrid_rerank"}
    for name in modes:
        assert modes[name]["positive_hits"] == 1
        assert modes[name]["positive_total"] == 1
        assert modes[name]["hit_rate"] == 1.0
        assert modes[name]["top1_hits"] == 1
        assert modes[name]["top1_hit_rate"] == 1.0

    # 只有带 0~1 精排阈值的模式才能对负样本做拒答评分
    for name in ("bm25", "dense", "hybrid"):
        assert modes[name]["negative_refused"] is None
        assert modes[name]["refusal_rate"] is None
        assert "N/A" in modes[name]["refusal_note"]
    assert modes["hybrid_rerank"]["negative_refused"] == 1
    assert modes["hybrid_rerank"]["negative_total"] == 1
    assert modes["hybrid_rerank"]["refusal_rate"] == 1.0
    # 非精排模式确实会召回负样本片段，只是不计成拒答失败
    assert out["rows"]["dense"][1]["n_hits"] == 1
    assert out["rows"]["hybrid_rerank"][1]["n_hits"] == 0


def test_ablation_min_score_filters_rerank_hits(monkeypatch):
    _install_fakes(monkeypatch, rerank_score=0.59)
    out = rag_ablation.ablation_eval(_dataset(), top_k=20, top_n=3, min_score=0.6)
    modes = out["summary"]["modes"]
    assert modes["bm25"]["positive_hits"] == 1
    assert modes["hybrid_rerank"]["positive_hits"] == 0
    assert modes["hybrid_rerank"]["top1_hits"] == 0
    assert modes["hybrid_rerank"]["hit_rate"] == 0.0
    assert out["rows"]["hybrid_rerank"][0]["n_hits"] == 0


def test_ablation_honours_top_n_and_reports_timings(monkeypatch):
    _install_fakes(monkeypatch)
    out = rag_ablation.ablation_eval(_dataset(), top_k=5, top_n=1, min_score=0.6)
    # 融合/召回都按 top_n 截断
    assert out["rows"]["bm25"][0]["n_hits"] == 1
    assert out["rows"]["dense"][0]["n_hits"] == 1
    assert out["rows"]["hybrid"][0]["n_hits"] == 1
    assert out["rows"]["hybrid_rerank"][0]["n_hits"] == 1
    assert out["summary"]["top_n"] == 1
    assert out["summary"]["top_k"] == 5
    for mode in rag_ablation.MODES:
        row = out["rows"][mode][0]
        assert isinstance(row["elapsed_ms"], float)
        assert "timings_ms" in row
    assert set(out["rows"]["hybrid_rerank"][0]["timings_ms"]) == {
        "bm25", "dense", "fuse", "rerank"
    }


def test_ablation_positive_without_keyword_or_empty_hits_is_not_hit(monkeypatch):
    _install_fakes(monkeypatch)
    dataset = _dataset()
    dataset["cases"][0] = RagCase(
        id="p", question="桃园结义有谁", answerable=True, answer_keywords=["曹操"]
    )
    out = rag_ablation.ablation_eval(dataset, top_k=5, top_n=3, min_score=0.6)
    for name in rag_ablation.MODES:
        assert out["summary"]["modes"][name]["positive_hits"] == 0
        assert out["summary"]["modes"][name]["hit_rate"] == 0.0

