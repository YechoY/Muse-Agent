from types import SimpleNamespace

from muse.rag import sag2_lite


def test_candidate_terms_drops_question_and_stop_words(monkeypatch):
    monkeypatch.setattr(sag2_lite.bm25, "tokenize", lambda s: s.split())
    seeds = [(0.9, "曹操 父亲 曹嵩 宦官 养子 沛国"), (0.5, "父亲 曹嵩")]
    idf = {"曹嵩": 4.0, "沛国": 3.0, "宦官": 2.5, "养子": 2.0, "父亲": 9.0}
    terms = sag2_lite.candidate_terms("曹操 父亲 是谁？", seeds, idf, limit=3)
    # 问句里已有的词（曹操/父亲）不能入选；累加多个种子里的 IDF。
    assert terms == ["曹嵩", "沛国", "宦官"]


def test_sag2_lite_search_expands_from_top_seed(monkeypatch):
    monkeypatch.setattr(sag2_lite.bm25, "tokenize", lambda s: s.split())
    initial = [(1.0, "甲 曹嵩 部下"), (0.8, "乙 其他 人物")]
    final_doc = "丙 曹嵩 父亲"

    def fake_search(query, top_k=None, collection=None):
        if query == "曹操 父亲":
            return initial
        if query == "曹嵩":
            return [(1.0, "乙 其他 人物"), (0.9, final_doc)]
        return []

    def fake_rerank(question, candidates, top_n=3):
        scores = {"甲 曹嵩 部下": 0.90, "乙 其他 人物": 0.40, final_doc: 0.95}
        ranked = sorted(((scores.get(text, 0.0), text) for _score, text in candidates),
                        key=lambda x: -x[0])
        return ranked[:top_n]

    monkeypatch.setattr(sag2_lite.bm25, "search", fake_search)
    monkeypatch.setattr(sag2_lite.bm25, "build_index",
                        lambda collection: (SimpleNamespace(idf={"曹嵩": 4.0, "部下": 1.1}), []))
    monkeypatch.setattr(sag2_lite, "rerank", fake_rerank)

    result = sag2_lite.sag2_lite_search(
        "曹操 父亲", top_k=2, top_n=2, min_score=0.6,
        seed_k=2, max_terms=3, expansion_budget=2,
    )

    assert "曹嵩" in result["expanded_terms"]
    assert [h["text"] for h in result["initial_hits"]] == ["甲 曹嵩 部下"]
    assert [h["text"] for h in result["hits"]] == [final_doc, "甲 曹嵩 部下"]
    assert result["candidate_counts"] == {"initial": 2, "expanded": 1, "pool": 3}
    assert result["answerable"] is True
    assert result["reason"] == ""


def test_sag2_lite_budget_zero_keeps_initial_ranking(monkeypatch):
    monkeypatch.setattr(sag2_lite.bm25, "tokenize", lambda s: s.split())
    initial = [(1.0, "甲 曹嵩 部下")]

    monkeypatch.setattr(sag2_lite.bm25, "search", lambda q, **kw: initial if q == "曹操 父亲" else [])
    monkeypatch.setattr(sag2_lite.bm25, "build_index",
                        lambda collection: (SimpleNamespace(idf={"曹嵩": 4.0}), []))
    monkeypatch.setattr(sag2_lite, "rerank",
                        lambda q, candidates, top_n=3: [(0.9, "甲 曹嵩 部下")])

    result = sag2_lite.sag2_lite_search(
        "曹操 父亲", top_k=2, top_n=1, min_score=0.6, expansion_budget=0,
    )
    assert result["candidate_counts"]["expanded"] == 0
    assert [h["text"] for h in result["hits"]] == ["甲 曹嵩 部下"]
