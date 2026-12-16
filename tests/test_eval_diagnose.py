"""失败归因与 RAGAS 质量汇总的单测：不联网、不导入 ragas 库"""

from muse.eval.diagnose import attribute_row, summarize_attribution
from muse.eval.ragas_judge import summarize_quality


def test_judge_failed_with_rule_pass_is_attributed_not_passed():
    out = attribute_row(True, {"ok": True, "has_keywords": True, "cited": True}, [],
                        {"error": "APITimeoutError: Request timed out."})
    assert out is not None and out["code"] == "judge_failed"


# ---------------- 失败归因 ----------------

def _retrieval(**kw):
    base = {"degraded": [], "hits": [{"text": "x"}], "dropped_by_threshold": 0, "min_score": 0.6}
    base.update(kw)
    return base


_FAIL_CHECK = {"ok": False, "has_keywords": False, "cited": False, "refused": False}


def test_ragas_continuous_correctness_does_not_trigger_judge_disagreement():
    # 官方 ragas 的 answer_correctness 是连续分：规则通过时不应被当成裁判判错
    ok_check = {"ok": True, "has_keywords": True, "cited": True}
    q = {"backend": "ragas", "answer_correctness": 0.56}
    assert attribute_row(True, ok_check, [_retrieval()], q) is None
    # ragas 裁判调用失败仍然要标出来（不能静默当通过）
    err = attribute_row(True, ok_check, [_retrieval()], {"backend": "ragas", "error": "timeout"})
    assert err is not None and err["code"] == "judge_failed"
    # 规则失败时 ragas 分数不改变规则结论：仍走检索/生成归因
    out = attribute_row(True, _FAIL_CHECK, [_retrieval()], q)
    assert out["code"] == "answer_incomplete"


def test_attribution_no_retrieval_call():
    out = attribute_row(True, _FAIL_CHECK, [])
    assert out["code"] == "no_retrieval_call"


def test_attribution_threshold_filtered_vs_empty_vs_degraded():
    a = attribute_row(False, _FAIL_CHECK, [_retrieval(hits=[], dropped_by_threshold=5)])
    assert a["code"] == "threshold_filtered"
    b = attribute_row(False, _FAIL_CHECK, [_retrieval(hits=[])])
    assert b["code"] == "retrieval_empty"
    c = attribute_row(False, _FAIL_CHECK, [_retrieval(hits=[], degraded=["dense: timeout"])])
    assert c["code"] == "retrieval_degraded"


def test_attribution_evidence_recall_and_generation():
    q0 = {"context_recall": 0.0}
    assert attribute_row(True, _FAIL_CHECK, [_retrieval()], q0)["code"] == "evidence_not_retrieved"
    q1 = {"context_recall": 0.5}
    assert attribute_row(True, _FAIL_CHECK, [_retrieval()], q1)["code"] == "evidence_partially_retrieved"
    # context_recall 为 1 但仍失败 -> 生成问题
    q2 = {"context_recall": 1.0, "answer_correctness": 0}
    assert attribute_row(True, _FAIL_CHECK, [_retrieval()], q2)["code"] == "answer_incomplete"
    check_kw = {"ok": False, "has_keywords": True, "cited": False}
    assert attribute_row(True, check_kw, [_retrieval()], q2)["code"] == "missing_citation"
    over = {"ok": False, "refused": False, "cited": False}
    assert attribute_row(False, over, [_retrieval()], {"context_recall": None})["code"] == "over_answer"


def test_attribution_passed_rule_only():
    ok_check = {"ok": True, "has_keywords": True, "cited": True}
    assert attribute_row(True, ok_check, [_retrieval()], {"answer_correctness": 1.0}) is None
    # 规则通过、裁判连续分低也不算失败（连续分只作质量指标）
    assert attribute_row(True, ok_check, [_retrieval()], {"answer_correctness": 0.0}) is None
    # 没有裁判结果时规则通过即通过
    assert attribute_row(True, ok_check, [_retrieval()]) is None
    # 规则失败、裁判分高也不能改成通过
    assert attribute_row(True, _FAIL_CHECK, [_retrieval()], {"answer_correctness": 1.0})["code"] == "answer_incomplete"


def test_summarize_attribution():
    rows = [
        {"id": "a", "answerable": True, "replies": [{"check": {"ok": True, "has_keywords": True, "cited": True}, "retrievals": []}]},
        {"id": "b", "answerable": True, "replies": [{"check": _FAIL_CHECK, "retrievals": []}]},
        {"id": "c", "answerable": False, "replies": [{"check": _FAIL_CHECK, "retrievals": [_retrieval(hits=[], dropped_by_threshold=2)]}]},
    ]
    s = summarize_attribution(rows)
    assert s["total"] == 3 and s["failed"] == 2
    assert s["failed_ids"] == ["b", "c"]
    codes = {x["code"]: x["count"] for x in s["counts"]}
    assert codes == {"no_retrieval_call": 1, "threshold_filtered": 1}


def test_answer_error_rows_are_not_counted_as_failures():
    rows = [
        {"id": "err", "answerable": True, "replies": [
            {"reason": "error", "reply": "模型调用失败：PermissionDeniedError", "check": _FAIL_CHECK,
             "retrievals": []}]},
        {"id": "real", "answerable": True, "replies": [
            {"reason": "final_answer", "reply": "r", "check": _FAIL_CHECK, "retrievals": []}]},
    ]
    s = summarize_attribution(rows)
    assert s["failed_ids"] == ["real"]
    assert s["errors"] == 1 and s["error_ids"] == ["err"]
    assert rows[0]["attribution"] is None
    assert rows[1]["attribution"]["code"] == "no_retrieval_call"


def test_summarize_quality_averages_and_counts():
    rows = [
        {"quality": {"backend": "ragas", "model": "judge-a", "faithfulness": 1.0,
                     "context_precision": 0.5, "context_recall": 1.0,
                     "answer_correctness": 0.4, "answer_relevancy": 0.8}},
        {"quality": {"backend": "ragas", "model": "judge-a", "faithfulness": 0.5,
                     "context_precision": None, "context_recall": None,
                     "answer_correctness": 0.6, "answer_relevancy": 1.0}},
        {"quality": {"backend": "ragas", "error": "timeout"}},
        {"quality": {"backend": "ragas", "skipped": "answer_error"}},
        {"quality": None},
    ]
    s = summarize_quality(rows)
    assert s["judged"] == 2 and s["failed"] == 1 and s["skipped_answer_errors"] == 1
    assert s["judge_model"] == "judge-a"
    assert s["faithfulness"] == 0.75 and s["faithfulness_n"] == 2
    assert s["context_precision"] == 0.5 and s["context_precision_n"] == 1
    assert s["context_recall_n"] == 1
    assert s["answer_correctness"] == 0.5 and s["answer_correctness_n"] == 2
    assert s["answer_relevancy"] == 0.9 and s["answer_relevancy_n"] == 2
