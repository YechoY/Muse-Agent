"""Agent Harness 故障注入回归套件的自检：全部过，且失败真能被报出来。"""

from muse.eval import reliability
from muse.tools import files


def test_reliability_suite_all_pass():
    workspace_before = files.WORKSPACE
    report = reliability.run_suite()

    failed = [row["id"] for row in report["scenarios"] if not row["passed"]]
    assert report["suite"] == "agent_harness_contracts"
    assert report["total"] == 10
    assert report["passed"] == report["total"], failed
    assert report["categories"]["fault_recovery"]["total"] == 6
    assert report["categories"]["guardrail"]["total"] == 2
    # 跑完必须把全局 workspace 还给原值，不能污染别的评测
    assert files.WORKSPACE == workspace_before


def test_reliability_reports_failed_assertion():
    scenario = reliability.Scenario(
        id="negative_control",
        title="故意写错预期，验证不会被假绿",
        category="meta",
        prompt="hello",
        script=[reliability._response(content="world")],
        reply_contains=("MISSING",),
        expected_files={"not_created.txt": "x"},
        success_tools=(),
    )
    row = reliability.run_scenario(scenario)

    assert row["passed"] is False
    failed_names = [c["name"] for c in row["checks"] if not c["passed"]]
    assert any("最终回复包含" in name for name in failed_names)
    assert any("not_created.txt" in name for name in failed_names)
    assert row["reason"] == "final_answer"
