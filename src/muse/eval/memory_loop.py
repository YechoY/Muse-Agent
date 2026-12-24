"""记忆系统的薄纵切：写入 → 重启后召回 → 修正 → 导出 → 快照回滚 → 遗忘 → 主动提醒。

全程使用临时 SQLite 与确定性数据，不调用 LLM、不消费真实记忆库。
这条链路验证的是「记忆在会话之间可用、可解释、可回滚、可交给主动层」，
不是模型抽取准确率或用户满意度。
"""

from __future__ import annotations

import argparse
import json
import shutil
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from muse.memory.followup import schedule_memory_followup
from muse.memory.ingest.pipeline import forget_memory, write_memory
from muse.memory.evolution.portable import (
    create_snapshot,
    export_jsonl,
    export_markdown,
    list_snapshots,
    restore_snapshot,
)
from muse.memory.recall import build_memory_prompt, recall_memories
from muse.memory.storage.store import SqliteMemoryStore
from muse.proactive.engine import ProactiveEngine
from muse.proactive.store import ProactiveStore

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUT_DIR = PROJECT_ROOT / "reports"


def _check(checks: list[dict[str, Any]], name: str, passed: bool, detail: str = "") -> None:
    checks.append({"name": name, "passed": bool(passed), "detail": detail})


def evaluate(tmp_root: Path | None = None) -> dict[str, Any]:
    root = tmp_root or (PROJECT_ROOT / "tests" / "_tmp" / "eval_memory_loop")
    root.mkdir(parents=True, exist_ok=True)
    work = root / ("loop_" + uuid.uuid4().hex)
    work.mkdir(parents=True, exist_ok=True)
    checks: list[dict[str, Any]] = []
    memory_store: SqliteMemoryStore | None = None
    proactive_store: ProactiveStore | None = None
    try:
        db_path = work / "memory.db"
        memory_store = SqliteMemoryStore(db_path)
        old = write_memory(
            "用户偏好简洁的回答",
            category="preference",
            subject="回答偏好",
            importance=4,
            confidence=0.85,
            evidence="用户说：回答我时简洁一点",
            source="eval:seed",
            store=memory_store,
        )
        snapshot = create_snapshot(
            memory_store,
            directory=work / "snapshots",
            name="before-correction",
        )
        _check(checks, "snapshot_created", snapshot.is_file() and snapshot.name.endswith(".json"))
        _check(checks, "snapshot_listed", snapshot in list_snapshots(work / "snapshots"))

        # 模拟进程关闭 + 重新打开：不是靠同一进程对象里的缓存。
        memory_store.close()
        memory_store = SqliteMemoryStore(db_path)
        reopened = recall_memories("回答偏好", top_k=8, store=memory_store, touch=False)
        _check(
            checks,
            "reopen_recall",
            any(item.id == old.item.id for item in reopened),
            f"命中 {len(reopened)} 条",
        )

        corrected = write_memory(
            "用户偏好带证据、简洁的回答",
            category="preference",
            subject="回答偏好",
            importance=4,
            confidence=0.9,
            evidence="用户纠正：回答要简洁，并给出依据",
            source="eval:correction",
            store=memory_store,
        )
        old_after = memory_store.get(old.item.id)
        _check(
            checks,
            "correction_supersedes",
            old_after is not None
            and old_after.status == "superseded"
            and old_after.superseded_by == corrected.item.id,
        )
        corrected_hits = recall_memories("回答偏好", top_k=8, store=memory_store, touch=False)
        corrected_ids = {item.id for item in corrected_hits}
        corrected_prompt = build_memory_prompt("回答偏好", scope="default", store=memory_store)
        _check(
            checks,
            "correction_recall_and_prompt",
            corrected.item.id in corrected_ids
            and old.item.id not in corrected_ids
            and corrected.item.content in corrected_prompt
            and old.item.content not in corrected_prompt,
        )

        markdown = export_markdown(memory_store, scope="default", include_history=True)
        _check(
            checks,
            "markdown_export_is_readable",
            all(
                needle in markdown
                for needle in (old.item.content, corrected.item.content, "superseded", "History")
            )
            and old.item.id in markdown
            and corrected.item.id in markdown,
        )
        jsonl_lines = [json.loads(line) for line in export_jsonl(memory_store).splitlines() if line]
        _check(
            checks,
            "jsonl_export_has_memory_and_history",
            {row.get("record") for row in jsonl_lines} == {"memory", "history"},
        )

        restored = restore_snapshot(snapshot, memory_store)
        rolled_old = memory_store.get(old.item.id)
        restored_hits = recall_memories("回答偏好", top_k=8, store=memory_store, touch=False)
        restored_prompt = build_memory_prompt("回答偏好", scope="default", store=memory_store)
        _check(
            checks,
            "snapshot_rollback_restores_state_and_fts",
            restored["restored_items"] == 1
            and rolled_old is not None
            and rolled_old.status == "active"
            and memory_store.get(corrected.item.id) is None
            and any(item.id == old.item.id for item in restored_hits)
            and corrected.item.content not in restored_prompt,
            f"恢复 {restored['restored_items']} 条",
        )

        # 回滚后重新修正，再遗忘：验证是正常路径，而不是回滚残留状态。
        corrected_again = write_memory(
            "用户偏好带证据、简洁的回答",
            category="preference",
            subject="回答偏好",
            importance=4,
            confidence=0.9,
            evidence="用户纠正：回答要简洁，并给出依据",
            source="eval:correction_again",
            store=memory_store,
        )
        forget_message = forget_memory(corrected_again.item.id, store=memory_store)
        after_forget = recall_memories("回答偏好", top_k=8, store=memory_store, touch=False)
        forget_history = memory_store.history(corrected_again.item.id)
        _check(
            checks,
            "forget_after_rollback",
            memory_store.get(corrected_again.item.id).status == "expired"
            and old.item.id not in {item.id for item in after_forget}
            and corrected_again.item.id not in {item.id for item in after_forget}
            and any(row["action"] == "expired" for row in forget_history)
            and ("已忘记" in forget_message or "expired" in forget_message),
        )

        followup = write_memory(
            "用户下周三有 Agent 面试，面完需要复盘",
            category="task",
            subject="面试跟进",
            importance=4,
            evidence="用户说：下周三面完记得问我复盘",
            source="eval:followup",
            store=memory_store,
        )
        proactive_store = ProactiveStore(work / "proactive.db")
        engine = ProactiveEngine(proactive_store)
        at = (datetime.now(timezone.utc) + timedelta(days=2)).replace(microsecond=0).isoformat()
        scheduled = schedule_memory_followup(
            engine,
            followup.item.id,
            at=at,
            memory_store=memory_store,
        )
        task = proactive_store.get_task(scheduled["task_id"])
        _check(
            checks,
            "memory_to_proactive_followup",
            scheduled["created"] is True
            and task is not None
            and task.handler == "agent"
            and task.trigger.get("type") == "once"
            and task.runs == 0
            and task.next_run_at is not None
            and any(
                row["action"] == "followup_scheduled"
                for row in memory_store.history(followup.item.id)
            ),
        )
        scheduled_again = schedule_memory_followup(
            engine,
            followup.item.id,
            at=at,
            memory_store=memory_store,
        )
        _check(
            checks,
            "followup_is_idempotent",
            scheduled_again["created"] is False
            and scheduled_again["task_id"] == scheduled["task_id"]
            and len(proactive_store.list_tasks()) == 1
            and len(proactive_store.list_goals()) == 1,
        )
    finally:
        if proactive_store is not None:
            proactive_store.close()
        if memory_store is not None:
            memory_store.close()
        shutil.rmtree(work, ignore_errors=True)
        try:
            root.rmdir()
        except OSError:
            pass

    passed = sum(1 for item in checks if item["passed"])
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "name": "memory_loop",
        "passed": passed,
        "total": len(checks),
        "all_passed": passed == len(checks),
        "checks": checks,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="记忆薄纵切评测（确定性，不调用 LLM）")
    parser.add_argument("--no-report", action="store_true", help="只打印结果，不写报告文件")
    args = parser.parse_args(argv)
    report = evaluate()
    for item in report["checks"]:
        mark = "PASS" if item["passed"] else "FAIL"
        suffix = f" — {item['detail']}" if item.get("detail") else ""
        print(f"[{mark}] {item['name']}{suffix}")
    print(f"\n{report['passed']}/{report['total']} checks passed")
    if not args.no_report:
        DEFAULT_OUT_DIR.mkdir(parents=True, exist_ok=True)
        out = DEFAULT_OUT_DIR / f"memory_loop_{datetime.now():%Y-%m-%d_%H%M}.json"
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"评测记录已存 {out}")
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
