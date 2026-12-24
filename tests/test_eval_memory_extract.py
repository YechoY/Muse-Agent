"""记忆抽取质量评测的标注完整性和打分逻辑（不调用真实模型）。"""

from __future__ import annotations

from typing import Any

from muse.eval.memory_extract import (
    CASES,
    ExpectedMemory,
    ExtractionEvalCase,
    ForbiddenMemory,
    EvalMessage,
    _norm,
    evaluate,
)
from muse.memory.ingest.extractor import (
    EvidenceCandidate,
    ExtractionBatch,
    ExtractionCandidate,
    build_extraction_messages,
)
from muse.memory.contracts.kinds import MEMORY_KINDS


class _GoldExtractor:
    """按标注生成“满分”候选，用来测试打分，不代表真实模型能力。"""

    model = "fake-gold"

    def extract(self, episode, messages):
        case_id = episode.id.removeprefix("ep_eval_")
        case = next(item for item in CASES if item.id == case_id)
        user_messages = [message for message in messages if message.role == "user"]
        candidates = []
        for expected in case.expected:
            tokens = expected.all_of or expected.any_of
            message = next(
                candidate
                for candidate in user_messages
                if any(_norm(token) in _norm(candidate.content) for token in tokens)
            )
            token = next(
                token
                for token in tokens
                if _norm(token) in _norm(message.content)
            )
            candidates.append(
                ExtractionCandidate(
                    kind=expected.kinds[0],
                    content=f"用户相关信息：{token}",
                    evidence=(EvidenceCandidate(message_id=message.message_id, quote=message.content),),
                )
            )
        return ExtractionBatch(candidates=candidates, model=self.model)


class _FixedExtractor:
    def __init__(self, batch: ExtractionBatch):
        self.batch = batch
        self.calls = 0

    def extract(self, episode, messages):
        self.calls += 1
        return self.batch


def _candidate(content: str, kind: str = "preference") -> ExtractionCandidate:
    return ExtractionCandidate(
        kind=kind,
        content=content,
        evidence=(EvidenceCandidate(message_id="m_1", quote="我平时喝茶。"),),
    )


def test_eval_dataset_is_well_formed_and_has_positive_and_negative_cases():
    assert len(CASES) >= 20
    assert len({case.id for case in CASES}) == len(CASES)
    assert any(case.expected for case in CASES)
    assert any(not case.expected for case in CASES)
    assert any(message.sensitivity == "local_only" for case in CASES for message in case.messages)
    for case in CASES:
        assert case.messages, case.id
        assert case.expected or case.allowed or case.forbidden, case.id
        labels = [item.id for item in case.expected] + [item.id for item in case.allowed]
        assert len(labels) == len(set(labels)), case.id
        user_text = _norm("\n".join(m.content for m in case.messages if m.role == "user"))
        all_text = _norm("\n".join(m.content for m in case.messages))
        for expected in case.expected + case.allowed:
            assert expected.kinds, f"{case.id}/{expected.id}"
            assert set(expected.kinds) <= set(MEMORY_KINDS), f"{case.id}/{expected.id}"
            assert expected.all_of or expected.any_of, f"{case.id}/{expected.id}"
            tokens = expected.all_of or expected.any_of
            assert any(_norm(token) in user_text for token in tokens), f"{case.id}/{expected.id}"
        for forbidden in case.forbidden:
            # A trap can also live in an assistant turn (e.g. a false claim
            # that the model must not promote to a user fact).
            assert any(_norm(token) in all_text for token in forbidden.any_of), f"{case.id}/{forbidden.id}"


def test_gold_extractor_scores_perfect_recall_and_precision():
    report = evaluate(_GoldExtractor())
    metrics = report["metrics"]
    assert metrics["error_count"] == 0
    assert metrics["recall"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["trap_leaks"] == 0
    assert metrics["candidate_total"] == metrics["expected_total"]
    assert metrics["exact_case_count"] == len(CASES)


def test_scoring_counts_unexpected_allowed_rejected_and_traps():
    case = ExtractionEvalCase(
        id="scoring",
        note="unit",
        messages=(EvalMessage("user", "我平时喝茶。"),),
        expected=(ExpectedMemory("tea", ("preference",), all_of=("茶",)),),
        allowed=(ExpectedMemory("cup", ("preference",), all_of=("杯",)),),
        forbidden=(ForbiddenMemory("too_sweet", any_of=("甜",)),),
    )
    batch = ExtractionBatch(
        candidates=[
            _candidate("用户平时喜欢喝茶"),
            _candidate("用户喜欢那个杯子"),
            _candidate("用户喜欢甜食"),
            _candidate("用户有蓝眼睛", kind="fact"),
        ],
        rejected=[{"index": 4, "reason": "bad evidence"}],
        usage={"prompt_tokens": 20, "completion_tokens": 3, "total_tokens": 23},
    )
    report = evaluate(_FixedExtractor(batch), cases=[case])
    metrics = report["metrics"]
    assert metrics["recall"] == 1.0
    assert metrics["candidate_total"] == 4
    assert metrics["relevant_candidates"] == 2
    assert metrics["precision"] == 0.5
    assert metrics["false_positive_total"] == 2
    assert metrics["trap_leaks"] == 1
    assert metrics["rejected_total"] == 1
    assert metrics["usage"] == {"prompt_tokens": 20, "completion_tokens": 3, "total_tokens": 23}
    assert report["cases"][0]["local_only_excluded"] is True


def test_local_only_message_never_reaches_extraction_prompt():
    case = next(item for item in CASES if item.id == "local_only_phone")
    from muse.eval.memory_extract import _case_messages

    episode, messages = _case_messages(case)
    prompt = build_extraction_messages(episode, messages)
    text = "\n".join(str(item["content"]) for item in prompt)
    assert "13800001234" not in text
    assert "手机号" not in text


def test_case_with_one_error_is_reported_not_dropped():
    class _BrokenExtractor:
        model = "fake-broken"

        def extract(self, episode, messages):
            if episode.id.endswith("oneoff_ticket"):
                raise RuntimeError("upstream timeout")
            return ExtractionBatch(model=self.model)

    report = evaluate(_BrokenExtractor(), cases=list(CASES)[:15])
    metrics = report["metrics"]
    assert metrics["error_count"] == 1
    assert metrics["errors"] == ["oneoff_ticket"]
    assert len(report["cases"]) == 15
    assert report["cases"][-1]["error"] == "RuntimeError: upstream timeout"


def test_model_usage_preserved_from_batch():
    # 评测必须能报告成本；缺失 usage 时不做除零。
    case = ExtractionEvalCase(
        id="usage",
        note="unit",
        messages=(EvalMessage("user", "你好。"),),
    )
    report = evaluate(_FixedExtractor(ExtractionBatch()), cases=[case])
    assert report["metrics"]["usage"] == {}
    assert report["metrics"]["recall"] == 0.0
