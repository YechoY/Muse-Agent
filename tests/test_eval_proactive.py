from muse.eval.proactive import evaluate


def test_proactive_behavior_eval_is_all_green() -> None:
    report = evaluate()
    assert report["all_passed"] is True
    assert report["metrics"]["scenario_count"] == 9
    assert report["metrics"]["pass_rate"] == 1.0
    metrics = report["metrics"]
    assert metrics["unapproved_side_effect_count"] == 0
    assert metrics["denied_side_effect_count"] == 0
    assert metrics["crash_auto_rerun_count"] == 0
    assert metrics["duplicate_run_count"] == 0
    assert all(row["checks"] for row in report["scenarios"])
