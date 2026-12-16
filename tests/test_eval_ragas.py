"""官方 RAGAS 后端适配层的单测：不联网、不导入 ragas 库"""

import asyncio
import sys
import types

from muse.eval import ragas_judge


def test_build_llm_passes_generous_max_tokens(monkeypatch):
    captured = {}

    def fake_factory(model, **kwargs):
        captured["model"] = model
        captured["client_obj"] = kwargs.pop("client")
        captured.update(kwargs)
        return types.SimpleNamespace(model=model)

    class _FakeClient:
        def __init__(self, **kwargs):
            captured["client"] = kwargs

    fake_openai = types.SimpleNamespace(AsyncOpenAI=_FakeClient)
    fake_ragas_llms = types.SimpleNamespace(llm_factory=fake_factory)
    monkeypatch.setitem(sys.modules, "openai", fake_openai)
    monkeypatch.setitem(sys.modules, "ragas", types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "ragas.llms", fake_ragas_llms)

    ragas_judge._build_llm("judge-x")
    assert captured["model"] == "judge-x"
    assert captured["max_tokens"] == 4096
    assert "temperature" not in captured and "top_p" not in captured
    assert captured["client"]["timeout"] == ragas_judge.default_judge_timeout()


class _FakeResult:
    def __init__(self, value, reason=None):
        self.value = value
        self.reason = reason


class _FakeMetric:
    def __init__(self, value=1.0, fail=None):
        self.value = value
        self.fail = fail
        self.calls = []

    async def ascore(self, **kwargs):
        self.calls.append(kwargs)
        if self.fail:
            raise self.fail
        return _FakeResult(self.value, "理由")


def _metrics():
    m = {name: _FakeMetric(0.5) for name in
         ("faithfulness", "context_precision", "context_recall", "answer_correctness", "answer_relevancy")}
    m["context_precision"] = _FakeMetric(0.75)
    m["answer_relevancy"] = _FakeMetric(0.9)
    m["llm"] = types.SimpleNamespace(model="qwen4-max")
    return m


def _row(retrievals=None, reply="关羽在麦城被东吴擒获 [片段1]。"):
    return {
        "id": "p06", "question": "是谁在麦城被东吴擒获？",
        "replies": [{"reply": reply, "retrievals": retrievals or []}],
    }


def _case(answerable=True):
    return types.SimpleNamespace(answerable=answerable, question="是谁在麦城被东吴擒获？",
                                 reference_answer="关公（关羽）在麦城被东吴擒获。")


def test_score_row_answerable_maps_metrics_and_reasons():
    metrics = _metrics()
    row = _row(retrievals=[{"contexts": ["关羽败走麦城，被东吴擒获。"]}])
    out = asyncio.run(ragas_judge._score_row(row, _case(), metrics, timeout=5))
    assert out["backend"] == "ragas"
    assert out["contexts_count"] == 1
    assert out["faithfulness"] == 0.5
    assert out["context_precision"] == 0.75
    assert out["answer_relevancy"] == 0.9
    assert out["faithfulness_reason"] == "理由"
    assert "error" not in out


def test_score_row_without_contexts_skips_context_metrics():
    metrics = _metrics()
    row = _row(retrievals=[], reply="知识库没有相关资料。")
    out = asyncio.run(ragas_judge._score_row(row, _case(answerable=False), metrics, timeout=5))
    assert out["faithfulness"] is None
    assert out["context_precision"] is None
    assert out["answer_correctness"] == 0.5  # 负样本仍用拒答参考行为评估
    assert metrics["faithfulness"].calls == []
    assert metrics["answer_relevancy"].calls == []


def test_score_row_records_error_without_raising():
    metrics = _metrics()
    metrics["faithfulness"] = _FakeMetric(fail=RuntimeError("bad gateway"))
    row = _row(retrievals=[{"contexts": ["片段"]}])
    out = asyncio.run(ragas_judge._score_row(row, _case(), metrics, timeout=5))
    assert out["faithfulness"] is None
    assert "faithfulness" in out["error"] and "bad gateway" in out["error"]
    assert out["answer_correctness"] == 0.5


def test_judge_rows_ragas_skips_answer_errors(monkeypatch):
    called = []

    async def fake_score(row, case, metrics, timeout):
        called.append(row["id"])
        return {"backend": "ragas", "model": "qwen4-max", "faithfulness": 1.0}

    async def fake_judge_all(rows, cases_by_id, model, workers):
        return await ragas_judge._judge_all(rows, cases_by_id, model, workers)

    monkeypatch.setattr(ragas_judge, "_score_row", fake_score)
    monkeypatch.setattr(ragas_judge, "_build_llm", lambda model: types.SimpleNamespace(model=model))
    monkeypatch.setattr(ragas_judge, "_build_embeddings", lambda: None)
    monkeypatch.setattr(ragas_judge, "_metrics", lambda llm, emb: {"llm": llm})
    monkeypatch.setattr(ragas_judge, "ragas_version", lambda: "0.4.4")
    rows = [
        {"id": "ok", "replies": [{"reply": "x", "retrievals": [], "reason": "done"}]},
        {"id": "err", "replies": [{"reply": "", "retrievals": [], "reason": "error"}]},
    ]
    meta = ragas_judge.judge_rows_ragas(rows, {"ok": object()}, model="qwen4-max", workers=1)
    assert meta == {"backend": "ragas", "version": "0.4.4"}
    assert called == ["ok"]
    assert rows[0]["quality"]["backend"] == "ragas"
    assert rows[1]["quality"] == {"skipped": "answer_error", "backend": "ragas"}
