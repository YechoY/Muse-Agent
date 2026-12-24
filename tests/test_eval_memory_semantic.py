"""语义审校留出评测的标注完整性、打分与误报口径（不调用真实模型）。"""

from __future__ import annotations

from typing import Any

from muse.eval.memory_semantic import (
    CONFLICT_CASES,
    REFLECTION_CASES,
    ConflictEvalCase,
    EvalMemory,
    ReflectionEvalCase,
    ReflectionMemorySpec,
    evaluate_conflicts,
    evaluate_reflections,
)
from muse.memory.contracts.kinds import MEMORY_KINDS
from muse.memory.ingest.semantic_review import (
    ConflictBatch,
    ConflictFinding,
    ReflectionBatch,
    ReflectionProposal,
)


_CONFLICT_BY_ANCHOR = {case.anchor.id: case for case in CONFLICT_CASES}
_REFLECTION_BY_MEMORY = {
    memory.id: case for case in REFLECTION_CASES for memory in case.memories
}


class _GoldConflictDetector:
    model = "fake-gold-conflict"

    def detect(self, anchor, candidates):
        case = _CONFLICT_BY_ANCHOR[anchor.id]
        return ConflictBatch(
            conflicts=[
                ConflictFinding(memory_id=memory_id, reason="标注冲突", confidence=0.93)
                for memory_id in case.expected_conflicts
            ],
            model=self.model,
        )


class _GoldReflectionProposer:
    model = "fake-gold-reflection"

    def propose(self, memories, evidence_by_memory):
        case = _REFLECTION_BY_MEMORY[memories[0].id]
        if not case.expected_theme_any_of:
            return ReflectionBatch(model=self.model)
        token = case.expected_theme_any_of[0]
        return ReflectionBatch(
            proposals=[
                ReflectionProposal(
                    content=f"用户有与“{token}”相关的稳定偏好",
                    memory_ids=tuple(memory.id for memory in memories[:2]),
                    confidence=0.92,
                    importance=4,
                )
            ],
            model=self.model,
        )


class _FixedConflictDetector:
    model = "fake-fixed-conflict"

    def __init__(self, findings):
        self.findings = findings
        self.calls = 0

    def detect(self, anchor, candidates):
        self.calls += 1
        return ConflictBatch(conflicts=list(self.findings), model=self.model)


class _FixedReflectionProposer:
    model = "fake-fixed-reflection"

    def __init__(self, proposals):
        self.proposals = proposals
        self.calls = 0

    def propose(self, memories, evidence_by_memory):
        self.calls += 1
        return ReflectionBatch(proposals=list(self.proposals), model=self.model)


def _unit_conflict_case(*, expected: tuple[str, ...] = ("c1",)) -> ConflictEvalCase:
    return ConflictEvalCase(
        id="unit_conflict",
        note="unit",
        anchor=EvalMemory("a", "identity", "用户目前常住成都。"),
        candidates=(
            EvalMemory("c1", "identity", "用户目前常住重庆。"),
            EvalMemory("c2", "identity", "用户目前常住北京。"),
            EvalMemory("c3", "fact", "用户计划去重庆出差。"),
        ),
        expected_conflicts=expected,
    )


def _unit_reflection_inputs(
    *, positive: bool, same_episode: bool = False
) -> ReflectionEvalCase:
    second_episode = "ep_1" if same_episode else "ep_2"
    case = ReflectionEvalCase(
        id="unit_reflection",
        note="unit",
        memories=(
            ReflectionMemorySpec(
                id="m1",
                kind="preference",
                content="用户喜欢简洁回答",
                evidence=(("ep_1", "回答简短一点。"),),
            ),
            ReflectionMemorySpec(
                id="m2",
                kind="preference",
                content="用户希望不要长篇解释",
                evidence=((second_episode, "别写那么长。"),),
            ),
        ),
        expected_theme_any_of=("简洁", "简短") if positive else (),
    )
    return case


def _proposal(content: str, *, confidence: float = 0.92, ids=("m1", "m2")):
    return ReflectionProposal(
        content=content,
        memory_ids=tuple(ids),
        confidence=confidence,
        importance=4,
    )


def test_datasets_are_well_formed_and_have_negative_cases():
    assert len(CONFLICT_CASES) >= 12
    assert len({case.id for case in CONFLICT_CASES}) == len(CONFLICT_CASES)
    conflict_ids = []
    for case in CONFLICT_CASES:
        conflict_ids.append(case.anchor.id)
        ids = [item.id for item in case.candidates]
        conflict_ids.extend(ids)
        assert len(ids) == len(set(ids)), case.id
        assert case.anchor.id not in ids, case.id
        assert set(case.expected_conflicts) <= set(ids), case.id
        assert case.anchor.kind in MEMORY_KINDS, case.id
        assert all(item.kind in MEMORY_KINDS for item in case.candidates), case.id
    assert len(conflict_ids) == len(set(conflict_ids))
    assert any(not case.expected_conflicts for case in CONFLICT_CASES)
    assert any(len(case.expected_conflicts) > 1 for case in CONFLICT_CASES)

    assert len(REFLECTION_CASES) >= 8
    assert len({case.id for case in REFLECTION_CASES}) == len(REFLECTION_CASES)
    for case in REFLECTION_CASES:
        assert len({memory.id for memory in case.memories}) == len(case.memories)
        for memory in case.memories:
            assert memory.kind in MEMORY_KINDS, f"{case.id}/{memory.id}"
            assert memory.evidence, f"{case.id}/{memory.id}"
            for episode_id, quote in memory.evidence:
                assert episode_id and quote, f"{case.id}/{memory.id}"
    positives = [case for case in REFLECTION_CASES if case.expected_theme_any_of]
    negatives = [case for case in REFLECTION_CASES if not case.expected_theme_any_of]
    assert positives and negatives
    for case in positives:
        episodes = {
            episode_id
            for memory in case.memories
            for episode_id, _quote in memory.evidence
        }
        assert len(episodes) >= 2, case.id
    single_episode = next(case for case in REFLECTION_CASES if case.id.endswith("one_episode"))
    assert len(
        {episode for memory in single_episode.memories for episode, _ in memory.evidence}
    ) == 1


def test_gold_fakes_score_perfect_on_both_components():
    conflict = evaluate_conflicts(_GoldConflictDetector())
    metrics = conflict["metrics"]
    assert metrics["error_count"] == 0
    assert metrics["recall"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["false_positive_total"] == 0
    assert metrics["missed_total"] == 0
    assert metrics["exact_case_count"] == len(CONFLICT_CASES)
    assert metrics["hits"] == metrics["expected_total"]

    reflection = evaluate_reflections(_GoldReflectionProposer())
    metrics = reflection["metrics"]
    assert metrics["error_count"] == 0
    assert metrics["positive_hits"] == metrics["positive_cases"]
    assert metrics["negative_false_positives"] == 0
    assert metrics["exact_positive_cases"] == metrics["positive_cases"]
    assert metrics["exact_negative_cases"] == metrics["negative_cases"]
    assert metrics["unmatched_eligible_total"] == 0


def test_conflict_scoring_uses_threshold_hits_and_false_positives():
    detector = _FixedConflictDetector(
        [
            ConflictFinding("c1", "标注冲突", 0.95),
            ConflictFinding("c2", "误报", 0.95),
            ConflictFinding("c3", "低于阈值", 0.3),
        ]
    )
    report = evaluate_conflicts(
        detector, cases=[_unit_conflict_case()], min_confidence=0.8
    )
    metrics = report["metrics"]
    assert metrics["hits"] == 1
    assert metrics["recall"] == 1.0
    assert metrics["predicted_total"] == 2
    assert metrics["precision"] == 0.5
    assert metrics["false_positive_total"] == 1
    assert metrics["exact_case_count"] == 0
    assert report["cases"][0]["predicted_conflicts"] == ["c1", "c2"]
    assert report["cases"][0]["false_positive"] == ["c2"]


def test_conflict_error_is_recorded_without_dropping_other_cases():
    calls = 0

    class _OneBrokenDetector:
        model = "fake-broken-conflict"

        def detect(self, anchor, candidates):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("upstream timeout")
            return ConflictBatch(model=self.model)

    first = _unit_conflict_case()
    second = ConflictEvalCase(
        id="second",
        note="unit",
        anchor=EvalMemory("a2", "identity", "用户住在成都。"),
        candidates=(EvalMemory("b1", "fact", "用户喜欢茶。"),),
    )
    report = evaluate_conflicts(_OneBrokenDetector(), cases=[first, second])
    assert report["case_count"] == 2
    assert report["metrics"]["error_count"] == 1
    assert report["metrics"]["errors"] == [first.id]
    assert report["cases"][0]["error"] == "RuntimeError: upstream timeout"
    assert report["cases"][1]["error"] is None


def test_reflection_scoring_requires_confidence_and_independent_episodes():
    positive = _unit_reflection_inputs(positive=True)
    proposal = _proposal("用户偏好简洁直接的回答")
    report = evaluate_reflections(
        _FixedReflectionProposer([proposal]),
        cases=[positive],
        min_confidence=0.8,
        min_independent_episodes=2,
    )
    assert report["metrics"]["positive_hits"] == 1
    assert report["metrics"]["eligible_total"] == 1
    assert report["metrics"]["matched_total"] == 1
    assert report["metrics"]["unmatched_eligible_total"] == 0

    below = _FixedReflectionProposer(
        [_proposal("用户偏好简洁直接的回答", confidence=0.7)]
    )
    report = evaluate_reflections(
        below, cases=[positive], min_confidence=0.8, min_independent_episodes=2
    )
    assert report["metrics"]["positive_hits"] == 0
    assert report["metrics"]["eligible_total"] == 0
    assert report["metrics"]["proposal_total"] == 1

    same_episode = _unit_reflection_inputs(positive=True, same_episode=True)
    report = evaluate_reflections(
        _FixedReflectionProposer([proposal]),
        cases=[same_episode],
        min_confidence=0.8,
        min_independent_episodes=2,
    )
    assert report["metrics"]["positive_hits"] == 0
    assert report["metrics"]["eligible_total"] == 0


def test_reflection_negative_case_counts_any_eligible_proposal_as_false_positive():
    negative = _unit_reflection_inputs(positive=False)
    report = evaluate_reflections(
        _FixedReflectionProposer([_proposal("用户偏好简洁的回答")]),
        cases=[negative],
        min_confidence=0.8,
        min_independent_episodes=2,
    )
    metrics = report["metrics"]
    assert metrics["positive_cases"] == 0
    assert metrics["negative_cases"] == 1
    assert metrics["negative_false_positives"] == 1
    assert report["cases"][0]["negative_false_positive"] is True

    single_episode = _unit_reflection_inputs(positive=False, same_episode=True)
    report = evaluate_reflections(
        _FixedReflectionProposer([_proposal("用户偏好简洁的回答")]),
        cases=[single_episode],
        min_confidence=0.8,
        min_independent_episodes=2,
    )
    assert report["metrics"]["negative_false_positives"] == 0


def test_reflection_positive_with_extra_eligible_proposal_is_not_exact():
    positive = _unit_reflection_inputs(positive=True)
    proposals = [
        _proposal("用户偏好简洁的回答"),
        _proposal("用户每天早上喝茶"),
    ]
    report = evaluate_reflections(
        _FixedReflectionProposer(proposals),
        cases=[positive],
        min_confidence=0.8,
        min_independent_episodes=2,
    )
    metrics = report["metrics"]
    assert metrics["positive_hits"] == 1
    assert metrics["eligible_total"] == 2
    assert metrics["matched_total"] == 1
    assert metrics["unmatched_eligible_total"] == 1
    assert metrics["exact_positive_cases"] == 0


def test_reflection_error_is_reported_per_case():
    class _BrokenProposer:
        model = "fake-broken-reflection"

        def propose(self, memories, evidence_by_memory):
            raise ValueError("not valid JSON")

    report = evaluate_reflections(_BrokenProposer(), limit=2)
    assert report["case_count"] == 2
    assert report["metrics"]["error_count"] == 2
    assert all(row["error"] == "ValueError: not valid JSON" for row in report["cases"])

