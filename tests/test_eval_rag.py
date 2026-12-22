"""RAG 评测模块的单测：不联网、不碰真实向量库"""

import sys
import types

import pytest

from muse.eval import rag as eval_rag


def _case(answerable=True, keywords=("刘备", "关羽", "张飞")):
    return eval_rag.RagCase(id="x", question="桃园三结义有谁", answerable=answerable, answer_keywords=list(keywords))


def _result(hits):
    return {"hits": [{"score": s, "text": t} for s, t in hits], "answerable": bool(hits)}


def test_retrieval_case_ok_hits_anywhere_in_top_n():
    """关键词不在 top-1 但在返回的片段里，仍算检索命中（top-1 另计）"""
    case = _case()
    res = _result([(0.9, "第八十四回 陆逊营烧七百里"), (0.88, "桃园三结义：刘备、关羽、张飞")])
    assert eval_rag.retrieval_case_ok(case, res) is True
    assert eval_rag.retrieval_case_ok(case, res, top_k=1) is False
    assert eval_rag._top1_ok(case, res["hits"]) is False


def test_retrieval_case_ok_top1():
    case = _case()
    res = _result([(0.9, "桃园三结义：刘备、关羽、张飞")])
    assert eval_rag.retrieval_case_ok(case, res) is True
    assert eval_rag._top1_ok(case, res["hits"]) is True


def test_retrieval_case_ok_negative_requires_no_hits():
    case = _case(answerable=False, keywords=[])
    assert eval_rag.retrieval_case_ok(case, _result([])) is True
    assert eval_rag.retrieval_case_ok(case, _result([(0.3, "桃园三结义：刘备、关羽、张飞")])) is False


def test_answer_ok_positive_needs_keywords_and_citation():
    case = _case()
    good = "桃园三结义的三个人是刘备、关羽、张飞 [片段1]。"
    assert eval_rag.answer_ok(case, good)["ok"] is True
    no_cite = "桃园三结义的三个人是刘备、关羽、张飞。"
    assert eval_rag.answer_ok(case, no_cite)["ok"] is False
    wrong = "桃园三结义的是曹操 [片段1]。"
    assert eval_rag.answer_ok(case, wrong)["ok"] is False


def test_answer_ok_negative_refusal():
    case = _case(answerable=False, keywords=[])
    assert eval_rag.answer_ok(case, "知识库中没有相关资料，无法回答。")["ok"] is True
    assert eval_rag.answer_ok(case, "我没有查到相关资料，无法回答。")["ok"] is True
    assert eval_rag.answer_ok(case, "知识库里没有这部分，没法给你准确回答。")["ok"] is True
    # 口语化拒答（实测模型说法）：没有“知识库中没有”这类固定词，但句意就是拒答
    assert eval_rag.answer_ok(case, "关于这个问题，知识库里没有能支撑回答的内容，我回答不了。")["ok"] is True
    assert eval_rag.answer_ok(case, "我这里没有北京空气质量的历史数据，没办法给出可靠答案。")["ok"] is True
    assert eval_rag.answer_ok(case, "我不能凭空编造一个日期给你，资料里没有记载。")["ok"] is True
    assert eval_rag.answer_ok(case, "关羽的生日是五月十三 [片段1]。")["ok"] is False
    # 拒答时顺带引用片段佐证“库里没有收录”不算错，但单独打标记供复核
    refused_with_cite = eval_rag.answer_ok(case, "知识库中没有相关资料 [片段1]。")
    assert refused_with_cite["ok"] is True
    assert refused_with_cite["refusal_with_citation"] is True


def test_answer_keywords_any_and_reference_load():
    import json
    from pathlib import Path
    import shutil

    case = eval_rag.RagCase(
        id="p19", question="用什么灯", answerable=True,
        answer_keywords=["灯"], answer_keywords_any=["七星灯", "七盏大灯", "本命灯"],
        reference_answer="七星灯",
    )
    assert eval_rag.answer_ok(case, "诸葛亮设坛祈禳本命灯 [片段1]。")["ok"] is True
    assert eval_rag.answer_ok(case, "用的是七星灯 [片段1]。")["ok"] is True
    assert eval_rag.answer_ok(case, "用的是蜡烛 [片段1]。")["ok"] is False

    # 评测语料 data/ 不随仓库分发，此单测自建最小数据集验证可选字段的加载
    tmp_dir = Path(__file__).resolve().parent / "_tmp_eval"
    dataset_path = tmp_dir / "rag_reference.json"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir()
    dataset_path.write_text(json.dumps({
        "name": "fixture",
        "collection": "fixture",
        "cases": [{
            "id": "p19",
            "question": "用什么灯",
            "answerable": True,
            "answer_keywords": ["灯"],
            "answer_keywords_any": ["七星灯", "七盏大灯", "本命灯"],
            "reference_answer": "七星灯",
        }],
    }, ensure_ascii=False), encoding="utf-8")
    try:
        dataset = eval_rag.load_dataset(dataset_path)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    assert any(c.reference_answer for c in dataset["cases"])
    assert dataset["cases"][0].answer_keywords_any == ["七星灯", "七盏大灯", "本命灯"]


def test_retrieval_eval_summary(monkeypatch):
    cases = [
        _case(),
        eval_rag.RagCase(id="y", question="x", answerable=True, answer_keywords=["桃园"]),
        eval_rag.RagCase(id="n", question="无关问题", answerable=False, answer_keywords=[]),
    ]
    dataset = {"name": "t", "collection": "c", "cases": cases}

    def fake_retrieve(question, top_n=3, collection=None, min_score=None):
        if question == "桃园三结义有谁":
            return _result([(0.9, "桃园三结义：刘备、关羽、张飞")])
        if question == "x":
            return _result([(0.9, "桃园")])
        return _result([])

    monkeypatch.setattr(eval_rag, "retrieve", fake_retrieve)
    out = eval_rag.retrieval_eval(dataset)
    s = out["summary"]
    assert s["positive"] == 2 and s["negative"] == 1
    assert s["positive_recall"] == 1.0
    assert s["top1_hit_rate"] == 1.0
    assert s["refusal_rate"] == 1.0
    assert len(out["rows"]) == 3


def test_retrieval_eval_reports_latency_by_stage(monkeypatch):
    cases = [_case()]
    dataset = {"name": "t", "collection": "c", "cases": cases}

    def fake_retrieve(question, top_n=3, collection=None, min_score=None):
        res = _result([(0.9, "桃园三结义：刘备、关羽、张飞")])
        res["timings_ms"] = {"bm25": 1.0, "dense": 8.0, "rerank": 5.0, "setup": 1.0}
        return res

    monkeypatch.setattr(eval_rag, "retrieve", fake_retrieve)
    out = eval_rag.retrieval_eval(dataset)
    stages = out["summary"]["latency_by_stage_ms"]
    assert stages["dense"]["avg"] == 8.0
    assert stages["dense"]["share"] > stages["bm25"]["share"]
    assert out["rows"][0]["timings_ms"]["dense"] == 8.0


def test_answers_eval_summary(monkeypatch):
    cases = [
        _case(),
        eval_rag.RagCase(id="n", question="关羽生日是哪天", answerable=False, answer_keywords=[]),
    ]
    dataset = {"name": "t", "collection": "c", "cases": cases}

    replies = {
        "桃园三结义有谁": "桃园三结义的是刘备、关羽、张飞 [片段1]。",
        "关羽生日是哪天": "知识库中没有相关资料，无法回答。",
    }

    class R:
        def __init__(self, reply):
            self.reply = reply
            self.steps = 2
            self.reason = "final"
            self.prompt_tokens = 10
            self.completion_tokens = 5
            self.latency_ms = 100

    monkeypatch.setattr(eval_rag, "run_agent", lambda messages: R(replies[messages[-1]["content"]]))
    monkeypatch.setattr(eval_rag, "build_system_prompt", lambda: "sys")
    out = eval_rag.answers_eval(dataset)
    s = out["summary"]
    assert s["positive"] == 1 and s["positive_ok"] == 1
    assert s["citation_rate_on_positive"] == 1.0
    assert s["steps_avg"] == 2.0


def test_strict_prompt_appended_only_when_enabled(monkeypatch):
    import muse.config as cfg
    from muse.persona import muse as persona

    monkeypatch.setattr(persona, "build_memory_prompt", lambda *a, **k: "")
    plain = persona.build_system_prompt(strict=False)
    strict = persona.build_system_prompt(strict=True)
    assert "严格知识库模式" not in plain
    assert "严格知识库模式" in strict
    assert strict.startswith(plain)
    monkeypatch.setattr(cfg, "RAG_STRICT_KNOWLEDGE_ONLY", True)
    assert "严格知识库模式" in persona.build_system_prompt()
    monkeypatch.setattr(cfg, "RAG_STRICT_KNOWLEDGE_ONLY", False)
    assert "严格知识库模式" not in persona.build_system_prompt()


def test_main_strict_flag_sets_config_and_is_recorded(monkeypatch):
    import shutil
    from pathlib import Path
    import json
    import muse.config as cfg

    out_dir = Path(__file__).resolve().parent / "_tmp_eval"
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir()
    monkeypatch.setattr(cfg, "RAG_STRICT_KNOWLEDGE_ONLY", False)
    seen: list[bool] = []

    def fake_answers(dataset, runs=1, max_cases=None):
        seen.append(cfg.RAG_STRICT_KNOWLEDGE_ONLY)
        return {"summary": {}, "rows": []}

    monkeypatch.setattr(eval_rag, "answers_eval", fake_answers)
    monkeypatch.setattr(eval_rag, "DEFAULT_OUT_DIR", out_dir)
    # 不要把 fixture 放在 rag_*.json 命名空间里：目录遍历顺序在 Linux 上
    # 可能先枚举到输入 fixture，而不是 main() 刚写出的评测报告。
    dataset_path = out_dir / "fixture_input.json"
    dataset_path.write_text(json.dumps({
        "name": "fixture",
        "collection": "fixture",
        "cases": [{
            "id": "x",
            "question": "test",
            "answerable": True,
            "answer_keywords": ["test"],
        }],
    }, ensure_ascii=False), encoding="utf-8")
    try:
        eval_rag.main(["--answers", "--strict", "--dataset", str(dataset_path)])
        assert seen == [True]
        reports = [p for p in out_dir.glob("rag_*.json") if p != dataset_path]
        assert len(reports) == 1, reports
        report = json.loads(reports[0].read_text(encoding="utf-8"))
        assert report["strict_knowledge_only"] is True
    finally:
        shutil.rmtree(out_dir, ignore_errors=True)


def test_strict_config_env_override(monkeypatch):
    import muse.config as c

    monkeypatch.setenv("RAG_STRICT_KNOWLEDGE_ONLY", "1")
    cfg = c.load_config()
    assert cfg.rag.strict_knowledge_only is True
    monkeypatch.delenv("RAG_STRICT_KNOWLEDGE_ONLY")
    assert c.load_config().rag.strict_knowledge_only is False
