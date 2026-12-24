"""持续在线闭环：确定性的 open loop 抽取、决策、动作与反馈测试。"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
import json
import shutil
import threading
import uuid

import pytest
from zoneinfo import ZoneInfo

from muse.config import CONFIG, MemoryOpenLoopConfig
from muse.app.open_loop_runtime import OpenLoopRuntime
from muse.core.policy import PermissionPolicy
from muse.memory.ingest.episodes import EpisodeRecorder
from muse.memory.open_loops import (
    OpenLoopService,
    extract_title_correction,
    feedback_needs_confirmation,
    infer_feedback_kind,
    parse_due_text,
)
from muse.memory.storage.store import SqliteMemoryStore
from muse.proactive.notify import FileNotifier

# 2026-12-24 09:00 Asia/Shanghai
T0 = "2026-12-24T01:00:00+00:00"


@pytest.mark.parametrize(
    ("text", "expected_date"),
    [
        ("下周四提醒我交报告", "2026-12-31"),
        ("下星期日提醒我", "2027-01-03"),
        ("下星期三提醒我", "2026-12-30"),
        ("下个星期一提醒我", "2026-12-28"),
    ],
)
def test_parse_due_next_week_is_always_next_natural_week(text: str, expected_date: str):
    tz = ZoneInfo("Asia/Shanghai")
    wednesday = datetime(2026, 12, 23, 9, 0, tzinfo=tz)

    due, _ = parse_due_text(text, wednesday, tz)

    assert due is not None
    assert datetime.fromisoformat(due).astimezone(tz).date().isoformat() == expected_date


def test_parse_due_this_week_rejects_a_day_already_past():
    tz = ZoneInfo("Asia/Shanghai")
    wednesday = datetime(2026, 12, 23, 9, 0, tzinfo=tz)

    assert parse_due_text("本周一提醒我交报告", wednesday, tz) == (None, "")

    due, _ = parse_due_text("本周四提醒我交报告", wednesday, tz)
    assert due is not None
    assert datetime.fromisoformat(due).astimezone(tz).date().isoformat() == "2026-12-24"


def utc(day: int, hour: int, minute: int = 0, second: int = 0) -> str:
    return datetime(2026, 12, day, hour, minute, second, tzinfo=timezone.utc).isoformat()


@dataclass
class RecordingNotifier:
    payloads: list[dict[str, Any]] = field(default_factory=list)
    fail: bool = False
    seen_keys: set[str] = field(default_factory=set)

    def notify(self, payload: dict[str, Any]) -> None:
        if self.fail:
            raise RuntimeError("offline")
        key = str(payload.get("idempotency_key") or "")
        if key and key in self.seen_keys:
            return
        self.payloads.append(dict(payload))
        if key:
            self.seen_keys.add(key)


@dataclass
class Clock:
    value: str = T0

    def __call__(self) -> str:
        return self.value

    def set(self, value: str) -> None:
        self.value = value


class AutoDeliverOpenLoopService(OpenLoopService):
    """测试适配：多数旧用例直接调 service，模拟运行层在提交后立即投递。"""

    def tick(self, **kwargs):
        decisions = super().tick(**kwargs)
        delivery_kwargs = {"now": kwargs["now"]} if "now" in kwargs else {}
        self.deliver_outbox(**delivery_kwargs)
        return decisions

    def approve_action(self, action_id, **kwargs):
        super().approve_action(action_id, **kwargs)
        delivery_kwargs = {"action_id": action_id}
        if "now" in kwargs:
            delivery_kwargs["now"] = kwargs["now"]
        self.deliver_outbox(**delivery_kwargs)
        action = self.get_action(action_id)
        if action is None:
            raise AssertionError("action disappeared after approval")
        return action


class World:
    def __init__(self, tmp_path, *, policy: PermissionPolicy | None = None) -> None:
        self.store = SqliteMemoryStore(tmp_path / "open_loops.db")
        self.notifier = RecordingNotifier()
        self.clock = Clock()
        self.recorder = EpisodeRecorder(self.store, scope="default", now=lambda: self.clock.value)
        self.policy = policy or PermissionPolicy.from_rules(default="allow")
        self.service = AutoDeliverOpenLoopService(
            self.store,
            scope="default",
            notifier=self.notifier,
            policy=self.policy,
            now=self.clock,
        )
        self.counter = 0

    def add_user(
        self,
        text: str,
        *,
        when: str = T0,
        sensitivity: str = "normal",
        role: str = "user",
    ):
        episode = self.recorder.ensure_open_episode("s1", started_at=when)
        self.counter += 1
        return self.recorder.append_message(
            episode.id,
            role,
            text,
            occurred_at=when,
            recorded_at=when,
            sensitivity=sensitivity,
        )

    def candidates(self, message_id: str, *, when: str | None = None, episode_id: str | None = None):
        now = when or self.clock.value
        # extraction 不要求我们的老 episode 仍 open；episode_id 为空时扫当前 scope 全部消息。
        all_candidates = self.service.extract_candidates(episode_id=episode_id, now=now)
        return [candidate for candidate in all_candidates if candidate.message_id == message_id]

    def loop(
        self,
        text: str,
        *,
        when: str = T0,
        due_at: str | None | object = ...,
        action_kind: str | None = None,
        episode_id: str | None = None,
    ):
        message = self.add_user(text, when=when)
        candidates = self.candidates(message.message_id, when=when, episode_id=episode_id)
        assert len(candidates) == 1, candidates
        overrides: dict[str, Any] = {}
        if due_at is not ...:
            overrides["due_at"] = due_at
        if action_kind is not None:
            overrides["action_kind"] = action_kind
        return self.service.confirm_candidate(candidates[0].id, now=when, **overrides)


@pytest.fixture
def tmp_path():
    """复用现有测试约定：临时库存 tests/_tmp，避免系统 Temp 的沙箱差异。"""
    base = Path(__file__).resolve().parent / "_tmp"
    base.mkdir(exist_ok=True)
    path = base / uuid.uuid4().hex
    path.mkdir()
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


@pytest.fixture
def world(tmp_path, monkeypatch) -> World:
    monkeypatch.setattr(CONFIG.memory, "open_loops", MemoryOpenLoopConfig())
    return World(tmp_path)


def decisions(service: OpenLoopService, loop_id: str):
    return service.list_decisions(loop_id=loop_id)


def actions(service: OpenLoopService, loop_id: str):
    return service.list_actions(loop_id=loop_id)


def outcomes(service: OpenLoopService, loop_id: str):
    return service.list_outcomes(loop_id=loop_id)


# ---------------------------------------------------------------------------
# 1. 从 Episode 抽取候选、确认 / 拒绝 / 改期 / 取消
# ---------------------------------------------------------------------------


def test_extract_candidates_keeps_message_quote_due_and_skips_non_candidates(world: World):
    first = world.add_user("明天下午3点前我会把周报发给老板。别忘了今晚8点给妈妈打电话。")
    other = world.add_user("今天天气不错", when=utc(24, 1, 2))
    private = world.add_user("提醒我明天下午3点交敏感材料", sensitivity="private")
    assistant = world.add_user("我明天会提醒你交周报", role="assistant")

    candidates = world.service.extract_candidates(episode_id=first.episode_id, now=T0)

    assert {c.message_id for c in candidates} == {first.message_id}
    assert all(c.quote in first.content for c in candidates)
    assert all(c.episode_id == first.episode_id and c.status == "candidate" for c in candidates)
    assert {c.due_at for c in candidates} == {
        # 明天（12-25）15:00 Asia/Shanghai
        "2026-12-25T07:00:00+00:00",
        # 今晚（12-24）20:00 Asia/Shanghai
        "2026-12-24T12:00:00+00:00",
    }
    assert all(c.due_basis for c in candidates)
    assert all(c.basis for c in candidates)
    assert any("明天" in c.due_basis and "下午3点" in c.due_basis for c in candidates)
    assert any("今晚" in c.due_basis and "8点" in c.due_basis for c in candidates)
    # 自身消息、其他角色和不允许的敏感级都不进入本次候选。
    assert other.message_id not in {c.message_id for c in candidates}
    assert private.message_id not in {c.message_id for c in candidates}
    assert assistant.message_id not in {c.message_id for c in candidates}

    # 重复抽取保持幂等，不因为用户后续补充了一句话就丢掉旧候选。
    again = world.service.extract_candidates(episode_id=first.episode_id, now="2026-12-24T05:00:00+00:00")
    assert len([c for c in again if c.message_id == first.message_id]) == len(candidates)


def test_confirm_reject_and_unknown_candidate(world: World):
    reminder = world.add_user("提醒我明天下午3点给客户回电话")
    optional = world.add_user("提醒我明天下午4点顺手整理桌面", when=utc(24, 1, 3))
    first = world.candidates(reminder.message_id)[0]
    second = world.candidates(optional.message_id)[0]

    loop = world.service.confirm_candidate(first.id, action_kind="question", now=T0)
    assert loop.candidate_id == first.id
    assert loop.message_id == reminder.message_id
    assert loop.quote == first.quote
    assert loop.status == "active"
    assert loop.action_kind == "question"
    assert loop.due_basis == first.due_basis

    # 幂等确认返回同一 loop，也不会悄悄覆盖已有约定。
    same = world.service.confirm_candidate(first.id, due_at=utc(28, 4), now=T0)
    assert same.id == loop.id and same.due_at == loop.due_at

    rejected = world.service.reject_candidate(second.id, reason="只是随口说说", now=T0)
    assert rejected.status == "rejected"
    assert rejected.loop_id is None
    assert world.service.reject_candidate(second.id, reason="again").status == "rejected"

    with pytest.raises(ValueError):
        world.service.confirm_candidate(second.id, now=T0)
    with pytest.raises(ValueError):
        world.service.confirm_candidate("cand_missing")


def test_confirm_can_override_due_and_track_explicit_undated_loop(world: World):
    message = world.add_user("我会把合同发给法务")
    candidate = world.candidates(message.message_id)[0]
    assert candidate.due_at is None

    undated = world.service.confirm_candidate(candidate.id, now=T0)
    assert undated.due_at is None and undated.status == "active"

    other = world.add_user("提醒我交房租", when=utc(24, 1, 2))
    candidate2 = world.candidates(other.message_id)[0]
    explicit = world.service.confirm_candidate(
        candidate2.id,
        due_at=utc(26, 3),
        title="月底前交房租",
        now=T0,
    )
    assert explicit.due_at == utc(26, 3)
    assert explicit.title == "月底前交房租"
    assert explicit.due_basis == "user_confirmed"


@pytest.mark.parametrize("bad", ["2026-12-23", "not-a-date", utc(20, 1)])
def test_confirm_rejects_invalid_or_past_due_dates(world: World, bad: str):
    message = world.add_user("提醒我交周报")
    candidate = world.candidates(message.message_id)[0]
    with pytest.raises(ValueError):
        world.service.confirm_candidate(candidate.id, due_at=bad, now=T0)


# ---------------------------------------------------------------------------
# 2. tick 判断 wait / act / record，及静默时段、上限、去重
# ---------------------------------------------------------------------------


def test_tick_waits_acts_does_not_complete_and_links_feedback(world: World):
    loop = world.loop("提醒我明天下午3点给客户回电话")
    # 9:00：尚未进入 15 分钟提前窗口
    first = world.service.tick(now=T0)
    assert [(d.loop_id, d.decision) for d in first] == [(loop.id, "wait")]
    assert first[0].reason == "before_due"
    assert first[0].next_check_at == "2026-12-25T06:45:00+00:00"
    assert world.notifier.payloads == []

    # 9:10 仍是同一个等待：不追加重复 decision
    still = world.service.tick(now=utc(24, 1, 10))
    assert still == []
    assert [(d.decision, d.reason) for d in decisions(world.service, loop.id)] == [
        ("wait", "before_due")
    ]

    # 14:50 进入窗口（提前 15 分钟），发送提醒；动作发出 ≠ 完成
    acted = world.service.tick(now=utc(25, 6, 50))
    assert [(d.loop_id, d.decision) for d in acted] == [(loop.id, "act")]
    assert acted[0].reason == "due_window"
    emitted_action_id = acted[0].action_id
    assert emitted_action_id is not None
    assert len(world.notifier.payloads) == 1
    payload = world.notifier.payloads[0]
    assert payload["type"] == "open_loop_action"
    assert payload["action_id"] == emitted_action_id
    assert payload["loop_id"] == loop.id and payload["kind"] == "reminder"
    assert "给客户回电话" in payload["content"]
    assert payload["due_at"] == loop.due_at
    assert world.service.get_loop(loop.id).status == "active"
    assert actions(world.service, loop.id)[0].status == "delivered"
    assert outcomes(world.service, loop.id) == []

    # 14:51 频率下限内不重复提醒（同一次 tick 的判断留痕）
    wait = world.service.tick(now=utc(25, 6, 51))
    assert wait[0].decision == "wait" and wait[0].reason == "min_interval"
    assert len(world.notifier.payloads) == 1

    # 用户反馈完成：outcome 关联到刚发出的 action，不只是 loop
    done = world.service.feedback(loop.id, "done", note="已经打过了", action_id=emitted_action_id, now=utc(25, 6, 52))
    assert done.kind == "completed"
    assert done.action_id == emitted_action_id
    assert done.status_after == "completed"
    assert world.service.get_loop(loop.id).status == "completed"
    assert world.service.get_loop(loop.id).status_reason == "user_completed"
    assert outcomes(world.service, loop.id)[0].id == done.id

    # 终态后不再自动行动；历史可回看完整判断、动作和结果
    assert world.service.tick(now=utc(26, 6)) == []
    records = decisions(world.service, loop.id)
    assert [d.decision for d in records] == ["wait", "act", "wait"]
    assert records[1].reason == "due_window" and records[1].action_id == emitted_action_id
    history = world.service.history(loop.id)
    assert [item.id for item in history["decisions"]] == [item.id for item in records]
    assert [item.id for item in history["actions"]] == [emitted_action_id]
    assert [item.id for item in history["outcomes"]] == [done.id]
    assert history["candidate"].loop_id == loop.id


def test_tick_waits_for_due_then_acts_for_undated_commitment(world: World):
    loop = world.loop("我会把合同发给法务", due_at=None)
    wait = world.service.tick(now=T0)
    assert [(d.decision, d.reason) for d in wait] == [("wait", "no_due_check_later")]
    assert wait[0].next_check_at == "2026-12-24T03:00:00+00:00"

    early = world.service.tick(now=utc(24, 2, 59))
    assert early == []
    assert [(d.decision, d.reason) for d in decisions(world.service, loop.id)] == [
        ("wait", "no_due_check_later")
    ]
    acted = world.service.tick(now=utc(24, 3))
    assert acted[0].decision == "act" and acted[0].reason == "no_due_check"
    assert len(world.notifier.payloads) == 1
    assert world.service.get_loop(loop.id).status == "active"

    # 重复忽略第一次：仍是 active，延长到次日相同时刻，不生成 procedure 草案
    ignored = world.service.feedback(loop.id, "ignored", now=utc(24, 3, 5))
    assert ignored.kind == "ignored" and ignored.status_after == "active"
    current = world.service.get_loop(loop.id)
    assert current.ignore_count == 1 and current.snooze_until == "2026-12-25T03:05:00+00:00"
    assert world.service.list_procedures(status="draft") == []
    snoozed = world.service.tick(now=utc(24, 4))
    assert snoozed[0].decision == "wait" and snoozed[0].reason == "snoozed"
    assert snoozed[0].next_check_at == "2026-12-25T03:05:00+00:00"


def test_quiet_hours_defer_action_until_local_morning(world: World):
    # 23:00 Asia/Shanghai == 15:00 UTC
    loop = world.loop("提醒我今晚11点前交作业")
    assert loop.due_at == utc(24, 15)
    # 23:05 已在 action window，但落在 22:00–08:00 静默时段。
    deferred = world.service.tick(now=utc(24, 15, 5))
    assert [(d.decision, d.reason) for d in deferred] == [("wait", "quiet_hours")]
    assert deferred[0].next_check_at == utc(25, 0)  # 次日 08:00 本地
    assert world.notifier.payloads == []
    assert world.service.get_loop(loop.id).last_action_at is None

    # 次日 08:01 本地允许行动
    acted = world.service.tick(now=utc(25, 0, 1))
    assert acted[0].decision == "act" and acted[0].reason == "due_window"
    assert len(world.notifier.payloads) == 1
    assert world.service.get_loop(loop.id).last_action_at == utc(25, 0, 1)
    assert world.service.get_loop(loop.id).status == "active"


def test_interval_daily_and_per_tick_limits_are_recorded(world: World):
    loops = [world.loop(f"提醒我明天下午3点完成第{i}项") for i in range(2)]
    try:
        CONFIG.memory.open_loops.max_actions_per_tick = 1
        one = world.service.tick(now=utc(25, 6, 50))
        assert [d.decision for d in one].count("act") == 1
        assert any(d.decision == "wait" and d.reason == "tick_action_limit" for d in one)
        assert len(world.notifier.payloads) == 1

        # 次日上限为 1，但首条已经消耗今天唯一的主动额度。
        CONFIG.memory.open_loops.max_actions_per_day = 1
        # 先把两条 loop 的 last_action_at 清掉以隔离日上限，不依赖 action UUID 顺序。
        for item in loops:
            service = world.service
            with service.store.transaction() as conn:
                conn.execute("UPDATE open_loops SET last_action_at = NULL, snooze_until = NULL WHERE id = ?", (item.id,))
        CONFIG.memory.open_loops.max_actions_per_tick = 3
        capped = world.service.tick(now=utc(25, 6, 55))
        assert [d.decision for d in capped].count("act") == 0
        assert all(d.reason == "daily_action_limit" for d in capped)
        assert len(world.notifier.payloads) == 1
        assert world.service.tick(now=utc(25, 6, 56)) == []

        # 新的一天重置日额度
        next_day = world.service.tick(now=utc(26, 6, 55))
        assert [d.decision for d in next_day].count("act") == 1
        assert len(world.notifier.payloads) == 2
    finally:
        CONFIG.memory.open_loops = MemoryOpenLoopConfig()


def test_per_loop_action_cap_uses_record_not_act(world: World):
    loop = world.loop("我会完成周报", due_at=None)
    world.service.tick(now=utc(24, 3))
    world.service.feedback(loop.id, "ignored", now=utc(24, 3, 5))  # snooze 到次日 03:05
    world.service.tick(now=utc(25, 3, 6))  # 第二次动作（ignore_count 仍为 1）
    assert len(world.notifier.payloads) == 2
    # 手工跳过 snooze，直接验证 max_actions_per_loop=3 的第三次记录。
    world.service.tick(now=utc(26, 4))  # 第三次动作
    assert len(world.notifier.payloads) == 3
    capped = world.service.tick(now=utc(27, 5))
    assert capped[0].decision == "record" and capped[0].reason == "loop_action_limit"
    assert len(world.notifier.payloads) == 3
    assert world.service.get_loop(loop.id).status == "active"


def test_notifier_failure_is_recorded_and_does_not_claim_delivery(world: World):
    loop = world.loop("提醒我明天下午3点交报告")
    world.notifier.fail = True
    decision = world.service.tick(now=utc(25, 6, 50))[0]
    assert decision.decision == "act"
    action = actions(world.service, loop.id)[0]
    assert action.status == "failed" and action.delivered_at is None
    assert "offline" in action.note
    current = world.service.get_loop(loop.id)
    assert current.status == "active" and current.reminder_count == 0
    # 动作失败不触发完成/成功结果；失败尝试仍受过频约束
    assert world.service.tick(now=utc(25, 6, 51))[0].reason == "min_interval"
    assert outcomes(world.service, loop.id) == []


def test_outbox_rollback_has_no_notification_and_retry_is_clean(world: World, monkeypatch):
    service = OpenLoopService(
        world.store, scope="default", notifier=world.notifier,
        policy=world.policy, now=world.clock,
    )
    loop = world.loop("提醒我明天下午3点交报告")
    original = service._enqueue_outbox

    def fail_before_commit(*args, **kwargs):
        original(*args, **kwargs)
        raise RuntimeError("crash before commit")

    monkeypatch.setattr(service, "_enqueue_outbox", fail_before_commit)
    with pytest.raises(RuntimeError, match="crash before commit"):
        service.tick(now=utc(25, 6, 50))
    assert service.list_actions() == []
    assert service.list_outbox() == []
    assert decisions(service, loop.id) == []
    assert world.notifier.payloads == []

    monkeypatch.setattr(service, "_enqueue_outbox", original)
    acted = service.tick(now=utc(25, 6, 50))
    action_id = acted[0].action_id
    assert action_id and len(service.list_actions()) == 1
    queued_action = service.get_action(action_id)
    assert queued_action is not None and queued_action.status == "sending"
    assert service.get_outbox(action_id).status == "pending"
    assert world.notifier.payloads == []

    delivered = service.deliver_outbox(now=utc(25, 6, 50))
    assert [item.id for item in delivered] == [action_id]
    assert delivered[0].status == "delivered"
    assert len(world.notifier.payloads) == 1
    # 正常重复 drain 不会重复投递。
    assert service.deliver_outbox(now=utc(25, 6, 51)) == []
    assert len(world.notifier.payloads) == 1


def test_outbox_failure_retry_and_crash_after_channel_accept_do_not_duplicate(
    world: World, monkeypatch
):
    service = OpenLoopService(
        world.store, scope="default", notifier=world.notifier,
        policy=world.policy, now=world.clock,
    )
    loop = world.loop("提醒我明天下午3点交报告")
    acted = service.tick(now=utc(25, 6, 50))
    action_id = acted[0].action_id
    assert action_id

    world.notifier.fail = True
    failed = service.deliver_outbox(now=utc(25, 6, 51))
    assert failed[0].status == "failed" and "offline" in failed[0].note
    assert service.get_outbox(action_id).attempts == 1
    assert service.get_loop(loop.id).reminder_count == 0
    assert world.notifier.payloads == []

    world.notifier.fail = False
    recovered = service.deliver_outbox(now=utc(25, 6, 52))
    assert recovered[0].status == "delivered"
    assert service.get_outbox(action_id).attempts == 2
    assert len(world.notifier.payloads) == 1
    service.feedback(
        loop.id, "done", note="第一条已送达并完成",
        action_id=action_id, now=utc(25, 6, 53),
    )

    # 第二个动作：通知出口已收下，但进程在写回 delivered 之前崩溃。
    loop2 = world.loop("提醒我明天下午3点交周报", when=utc(25, 6, 53))
    acted2 = service.tick(now=utc(26, 6, 50))
    action2 = next(item for item in acted2 if item.loop_id == loop2.id).action_id
    assert action2
    original_finish = service._finish_outbox_delivery

    def crash_before_settlement(**kwargs):
        raise RuntimeError("crash after channel accepted")

    monkeypatch.setattr(service, "_finish_outbox_delivery", crash_before_settlement)
    with pytest.raises(RuntimeError, match="after channel accepted"):
        service.deliver_outbox(now=utc(26, 6, 51))
    assert len(world.notifier.payloads) == 2
    assert service.get_outbox(action2).status == "delivering"
    monkeypatch.setattr(service, "_finish_outbox_delivery", original_finish)

    # 租约内不抢跑；租约过期后新实例可以接手结算。
    restarted = OpenLoopService(
        world.store, scope="default", notifier=world.notifier,
        policy=world.policy, now=world.clock,
    )
    assert restarted.deliver_outbox(now=utc(26, 6, 51, 30)) == []
    resumed = restarted.deliver_outbox(now=utc(26, 6, 53))
    assert resumed[0].id == action2 and resumed[0].status == "delivered"
    assert restarted.get_outbox(action2).attempts == 2
    # 通知出口按 idempotency_key 去重：重试结算不会再次打扰用户。
    assert len(world.notifier.payloads) == 2
    assert len({p["idempotency_key"] for p in world.notifier.payloads}) == 2


def test_outbox_does_not_hold_write_lock_during_notifier_io(world: World, tmp_path):
    loop = world.loop("提醒我明天下午3点交报告")
    other_store = SqliteMemoryStore(tmp_path / "open_loops.db")
    writes: list[str] = []

    class ProbeNotifier:
        def notify(self, payload):
            # 如果投递仍包在 BEGIN IMMEDIATE 内，这个独立写事务会等待并最终失败。
            with other_store.transaction(immediate=True) as conn:
                conn.execute(
                    "UPDATE open_loops SET updated_at = updated_at WHERE id = ?",
                    (loop.id,),
                )
            writes.append(payload["action_id"])

    service = OpenLoopService(
        world.store, scope="default", notifier=ProbeNotifier(),
        policy=world.policy, now=world.clock,
    )
    acted = service.tick(now=utc(25, 6, 50))
    assert service.deliver_outbox(now=utc(25, 6, 50))[0].status == "delivered"
    assert writes == [acted[0].action_id]
    assert service.get_action(acted[0].action_id).status == "delivered"


def test_file_notifier_is_durable_idempotent_by_key(tmp_path):
    path = tmp_path / "notifications.jsonl"
    payload = {
        "type": "open_loop_action",
        "action_id": "same-action",
        "idempotency_key": "same-action",
        "content": "只应出现一次",
    }
    FileNotifier(path).notify(payload)
    # 新实例模拟重启后的重试。
    FileNotifier(path).notify(payload)
    FileNotifier(path).notify({"content": "普通独立通知"})
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 2
    assert lines[0]["action_id"] == "same-action"
    assert lines[1]["content"] == "普通独立通知"


def test_cross_day_approval_uses_delivery_local_day_and_never_exceeds_limit(
    world: World, monkeypatch
):
    monkeypatch.setattr(CONFIG.memory.open_loops, "max_actions_per_day", 2)
    service = OpenLoopService(
        world.store, scope="default", notifier=world.notifier,
        policy=PermissionPolicy.from_rules(), now=world.clock,
    )
    loop_a = world.loop("提醒我明天下午3点完成A")
    loop_b = world.loop("提醒我明天下午4点完成B", when=utc(24, 1, 1))
    loop_c = world.loop("提醒我后天下午4点完成C", when=utc(24, 1, 2))

    day25 = service.tick(now=utc(25, 7, 45))
    pending_a = next(item.action_id for item in day25 if item.loop_id == loop_a.id)
    pending_b = next(item.action_id for item in day25 if item.loop_id == loop_b.id)
    assert pending_a and pending_b and len(service.list_outbox()) == 0

    # 次日的新动作先占用一个今日额度；昨日遗留的待审批仍不能越过今日剩余额度。
    day26 = service.tick(now=utc(26, 7, 45))
    pending_c = next(item.action_id for item in day26 if item.loop_id == loop_c.id)
    assert pending_c
    approved_c = service.approve_action(pending_c, now=utc(26, 7, 46))
    assert approved_c.status == "sending"
    assert service.deliver_outbox(action_id=pending_c, now=utc(26, 7, 46))[0].status == "delivered"
    assert len(world.notifier.payloads) == 1

    barrier = threading.Barrier(2)
    approved: list[Any] = []
    rejected: list[str] = []

    def approve_worker(action_id: str) -> None:
        barrier.wait()
        try:
            approved.append(
                service.approve_action(action_id, now=utc(26, 7, 47))
            )
        except ValueError as exc:
            rejected.append(str(exc))

    threads = [
        threading.Thread(target=approve_worker, args=(item,))
        for item in (pending_a, pending_b)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=15)
        assert not thread.is_alive()
    # 恰好只有一个旧动作抢到今日第二个额度；另一个仍保持 pending_approval。
    assert len(approved) == 1 and len(rejected) == 1
    assert "上限" in rejected[0]
    winner_id = approved[0].id
    loser_id = pending_b if winner_id == pending_a else pending_a
    assert service.get_action(winner_id).status == "sending"
    assert service.get_action(loser_id).status == "pending_approval"
    assert service.get_outbox(loser_id) is None
    assert len([o for o in service.list_outbox() if o.status == "pending"]) == 1

    # 并发 drain 也只发一条，不因重复执行再多发。
    deliver_barrier = threading.Barrier(2)
    delivered: list[Any] = []

    def deliver_worker() -> None:
        deliver_barrier.wait()
        delivered.extend(
            service.deliver_outbox(action_id=winner_id, now=utc(26, 7, 48))
        )

    drainers = [threading.Thread(target=deliver_worker) for _ in range(2)]
    for thread in drainers:
        thread.start()
    for thread in drainers:
        thread.join(timeout=15)
        assert not thread.is_alive()
    assert len(world.notifier.payloads) == 2
    assert service.get_action(winner_id).status == "delivered"
    # 再次幂等批准已送达的动作，不增加日额度或通知。
    assert service.approve_action(winner_id, now=utc(26, 7, 49)).status == "delivered"
    assert len(world.notifier.payloads) == 2

    # 次日额度重置后，昨天被拒的动作可以批准；送达日期是新的本地日。
    retried = service.approve_action(loser_id, now=utc(27, 1, 0))
    assert retried.status == "sending"
    final = service.deliver_outbox(action_id=loser_id, now=utc(27, 1, 0))[0]
    assert final.status == "delivered"
    assert service.get_outbox(loser_id).delivery_day == "2026-12-27"
    assert len(world.notifier.payloads) == 3


def test_tick_handles_multiple_loops_through_pending_approval_dedupe(world: World):
    message = world.add_user("提醒我明天下午3点给客户回电话。提醒我明天下午4点整理桌面。")
    candidates = world.candidates(message.message_id)
    assert len(candidates) == 2
    first = world.service.confirm_candidate(candidates[0].id, now=T0)
    second = world.service.confirm_candidate(candidates[1].id, now=T0)
    world.service = AutoDeliverOpenLoopService(
        world.store,
        notifier=world.notifier,
        policy=PermissionPolicy.from_rules(),  # 默认 ask
        now=world.clock,
    )
    pending = world.service.tick(now=utc(25, 7, 50))
    assert len(pending) == 2
    assert all(d.decision == "act" and d.reason == "approval_required" for d in pending)
    assert len(world.notifier.payloads) == 0
    actions_now = world.service.list_actions()
    assert len(actions_now) == 2 and all(a.status == "pending_approval" for a in actions_now)
    assert all(world.service.get_loop(item.id).status == "active" for item in (first, second))
    assert all(world.service.get_loop(item.id).reminder_count == 0 for item in (first, second))

    # 不批准，也不重复创建审批请求；首次补一条 pending_approval，后续 tick 合并。
    first_again = world.service.tick(now=utc(25, 7, 50, 1))
    assert [(d.decision, d.reason) for d in first_again] == [
        ("record", "pending_approval")
    ] * 2
    assert world.service.tick(now=utc(25, 7, 51)) == []
    for loop in (first, second):
        assert [(d.decision, d.reason) for d in decisions(world.service, loop.id)] == [
            ("act", "approval_required"),
            ("record", "pending_approval"),
        ]
    assert len(world.service.list_actions()) == 2
    assert world.notifier.payloads == []


def test_repeated_ticks_merge_same_wait_and_action_limit_record(
    world: World, tmp_path, monkeypatch
):
    loop = world.loop("提醒我明天下午3点给客户回电话")
    assert len(world.service.tick(now=T0)) == 1
    assert world.service.tick(now=utc(24, 1, 10)) == []
    assert world.service.tick(now=utc(24, 1, 20)) == []
    assert [(d.decision, d.reason) for d in decisions(world.service, loop.id)] == [
        ("wait", "before_due")
    ]

    world.service.tick(now=utc(25, 6, 50))
    interval_wait = world.service.tick(now=utc(25, 6, 51))
    assert interval_wait[0].reason == "min_interval"
    assert world.service.tick(now=utc(25, 6, 52)) == []
    assert [d.reason for d in decisions(world.service, loop.id)] == [
        "before_due",
        "due_window",
        "min_interval",
    ]

    # 单事项达到动作上限后，同一状态每 tick 只保留一条 record。
    monkeypatch.setattr(
        CONFIG.memory, "open_loops", MemoryOpenLoopConfig(max_actions_per_loop=1)
    )
    capped_dir = tmp_path / "capped"
    capped_dir.mkdir()
    capped = World(capped_dir)
    capped_loop = capped.loop("我会整理发票", due_at=None)
    assert capped.service.tick(now=utc(24, 3))[0].reason == "no_due_check"
    capped.service.feedback(capped_loop.id, "ignored", now=utc(24, 3, 5))
    limited = capped.service.tick(now=utc(25, 3, 6))
    assert [(d.decision, d.reason) for d in limited] == [
        ("record", "loop_action_limit")
    ]
    assert capped.service.tick(now=utc(25, 3, 7)) == []
    assert capped.service.tick(now=utc(25, 3, 8)) == []
    capped_records = decisions(capped.service, capped_loop.id)
    assert sum(d.reason == "loop_action_limit" for d in capped_records) == 1


def test_per_tick_limit_wait_is_merged_for_blocked_loop(world: World, monkeypatch):
    monkeypatch.setattr(
        CONFIG.memory,
        "open_loops",
        MemoryOpenLoopConfig(max_actions_per_tick=1, min_interval_minutes=240),
    )
    loops = [
        world.loop(f"提醒我明天下午{hour}点完成第{index}项", due_at=utc(25, hour - 8))
        for index, hour in enumerate((15, 16, 17))
    ]
    first = world.service.tick(now=utc(25, 10))
    assert sum(d.decision == "act" for d in first) == 1
    blocked = next(d for d in first if d.loop_id == loops[2].id)
    assert (blocked.decision, blocked.reason) == ("wait", "tick_action_limit")
    assert blocked.next_check_at is None

    second = world.service.tick(now=utc(25, 10, 1))
    assert [d for d in second if d.loop_id == loops[2].id] == []
    third = world.service.tick(now=utc(25, 10, 2))
    assert [(d.decision, d.reason) for d in third if d.loop_id == loops[2].id] == [
        ("act", "due_window")
    ]
    assert [
        d.reason
        for d in decisions(world.service, loops[2].id)
        if d.reason == "tick_action_limit"
    ] == ["tick_action_limit"]
    assert len(loops) == 3


# ---------------------------------------------------------------------------
# 3. 低风险动作通过权限 / 审批；deny 留痕
# ---------------------------------------------------------------------------


def test_ask_policy_requires_explicit_approval_before_any_delivery(world: World):
    policy = PermissionPolicy.from_rules()
    world.service = AutoDeliverOpenLoopService(world.store, notifier=world.notifier, policy=policy, now=world.clock)
    loop = world.loop("提醒我明天下午3点给客户回电话")
    pending_decision = world.service.tick(now=utc(25, 6, 45))[0]
    assert pending_decision.decision == "act" and pending_decision.reason == "approval_required"
    action = world.service.get_action(pending_decision.action_id or "")
    assert action.kind == "reminder" and action.status == "pending_approval"
    assert json_meta(action.meta)["policy_action"] == "ask"
    assert "ask" in json_meta(action.meta)["policy_reason"]
    assert world.notifier.payloads == []
    assert world.service.get_loop(loop.id).reminder_count == 0

    # tick 的重复触发不与审批竞态：仍是同一 pending action
    deduped = world.service.tick(now=utc(25, 6, 46))[0]
    assert deduped.decision == "record" and deduped.reason == "pending_approval"
    assert len(world.service.list_actions()) == 1

    approved = world.service.approve_action(action.id, approve=True, note="可以发", now=utc(25, 6, 47))
    assert approved.status == "delivered" and approved.delivered_at == utc(25, 6, 47)
    assert approved.decided_at == utc(25, 6, 47)
    assert len(world.notifier.payloads) == 1
    assert notifier_delivery_matches(world, action.id, loop.id)
    current = world.service.get_loop(loop.id)
    assert current.status == "active" and current.reminder_count == 1
    assert current.last_action_at == utc(25, 6, 47)
    # 重复审批是幂等的，不会重复发送
    assert world.service.approve_action(action.id, now=utc(25, 6, 48)).status == "delivered"
    assert len(world.notifier.payloads) == 1


def test_denied_action_never_notifies_and_respects_interval(world: World):
    policy = PermissionPolicy.from_rules()
    world.service = AutoDeliverOpenLoopService(world.store, notifier=world.notifier, policy=policy, now=world.clock)
    loop = world.loop("提醒我明天下午3点给客户回电话")
    decision = world.service.tick(now=utc(25, 6, 45))[0]
    action_id = decision.action_id or ""
    denied = world.service.approve_action(action_id, approve=False, note="现在别打扰", now=utc(25, 6, 46))
    assert denied.status == "denied" and denied.delivered_at is None
    assert denied.note == "现在别打扰"
    assert world.notifier.payloads == []
    current = world.service.get_loop(loop.id)
    assert current.status == "active" and current.reminder_count == 0
    assert current.last_action_at == utc(25, 6, 46)
    # 拒绝只影响这一个动作；余下 interval 内不会立刻再问一次
    again = world.service.tick(now=utc(25, 6, 47))[0]
    assert again.decision == "wait" and again.reason == "min_interval"
    assert len(world.service.list_actions()) == 1


def test_policy_deny_records_without_creating_action(world: World):
    world.service = AutoDeliverOpenLoopService(
        world.store,
        notifier=world.notifier,
        policy=PermissionPolicy.from_rules(deny=["open_loop_act"]),
        now=world.clock,
    )
    loop = world.loop("提醒我明天下午3点给客户回电话")
    decided = world.service.tick(now=utc(25, 6, 45))
    assert [(d.decision, d.reason, d.action_id) for d in decided] == [("record", "policy_denied", None)]
    assert world.service.list_actions() == []
    assert world.notifier.payloads == []
    assert world.service.get_loop(loop.id).status == "active"


def test_draft_risk_action_uses_question_text_and_stays_user_approved(world: World):
    loop = world.loop("提醒我明天下午3点给客户回电话")
    # 低风险 first version 支持 draft 动作：只生成草稿文本，不发送邮件/消息。
    # 直接通过 action_kind=draft 确认（仍走权限和用户反馈）。
    other = world.add_user("提醒我明天下午3点整理报价", when=utc(24, 1, 5))
    candidate = world.candidates(other.message_id, when=utc(24, 1, 5))[0]
    draft_loop = world.service.confirm_candidate(candidate.id, action_kind="draft", now=utc(24, 1, 5))
    acted = world.service.tick(now=utc(25, 6, 50))
    drafts = [d for d in acted if d.loop_id == draft_loop.id]
    assert drafts and drafts[0].decision == "act"
    payload = next(p for p in world.notifier.payloads if p["loop_id"] == draft_loop.id)
    assert payload["kind"] == "draft"
    assert "草稿" in payload["content"]
    assert world.service.get_loop(loop.id).status == "active"


def json_meta(raw: Any) -> dict[str, Any]:
    import json

    return json.loads(raw) if isinstance(raw, str) else dict(raw or {})


def notifier_delivery_matches(world: World, action_id: str, loop_id: str) -> bool:
    return any(p["action_id"] == action_id and p["loop_id"] == loop_id for p in world.notifier.payloads)


# ---------------------------------------------------------------------------
# 4. 反馈 outcome：完成 / 忽略 / 改期 / 不做 / 取消 / 纠错
# ---------------------------------------------------------------------------


def test_feedback_completed_ignored_rescheduled_dropped_and_cancelled(world: World):
    # 改期：先发出提醒，用户要求新时间；动作保留，loop 回到等待态。
    rescheduled = world.loop("提醒我明天下午3点给客户回电话")
    first = world.service.tick(now=utc(25, 6, 50))[0]
    original_action_id = first.action_id or ""
    changed = world.service.feedback(
        rescheduled.id,
        "rescheduled",
        note="客户改到后天上午10点",
        due_at=utc(26, 2),
        action_id=original_action_id,
        now=utc(25, 6, 55),
    )
    assert changed.kind == "rescheduled"
    assert changed.due_before == rescheduled.due_at
    assert changed.due_after == utc(26, 2)
    assert changed.status_after == "active" and changed.action_id == original_action_id
    current = world.service.get_loop(rescheduled.id)
    assert current.due_at == utc(26, 2) and current.status == "active"
    assert current.last_action_at is None  # 按用户给出的新时间行动
    # 原 action 不能被误标为已改期的执行结果
    assert world.service.get_action(original_action_id).status == "delivered"
    # 原定时间窗口不再触发，新时间前 15 分钟才再次行动。
    assert world.service.tick(now=utc(25, 7))[0].reason == "before_due"
    second = world.service.tick(now=utc(26, 1, 45))[0]
    assert second.decision == "act" and second.loop_id == rescheduled.id
    assert len(world.notifier.payloads) == 2
    assert world.notifier.payloads[-1]["due_at"] == utc(26, 2)

    # 取消：终态 + 原因 + 与最近 action 的关联
    cancelled_loop = world.loop("提醒我明天下午3点续费", when=utc(24, 1, 10))
    cancel_decision = next(d for d in world.service.tick(now=utc(25, 6, 58, 30)) if d.loop_id == cancelled_loop.id)
    cancel_action_id = cancel_decision.action_id or ""
    cancelled = world.service.feedback(
        cancelled_loop.id,
        "cancel",
        note="已经不用续费了",
        action_id=cancel_action_id,
        now=utc(25, 6, 59),
    )
    assert cancelled.kind == "cancelled" and cancelled.status_after == "cancelled"
    assert cancelled.action_id == cancel_action_id
    assert world.service.get_loop(cancelled_loop.id).status == "cancelled"

    # 不做 / 放弃：不是 completed，记录 dropped 和用户原话。
    dropped_loop = world.loop("提醒我后天上午9点交提案", when=utc(24, 1, 12))
    dropped = world.service.feedback(dropped_loop.id, "drop", note="这个项目不做了", now=utc(24, 1, 13))
    assert dropped.kind == "dropped" and dropped.status_after == "dropped"
    assert dropped.action_id is None and dropped.note == "这个项目不做了"
    assert world.service.get_loop(dropped_loop.id).status == "dropped"

    # 已终态 loop 不接受第二次相互矛盾的反馈。
    with pytest.raises(ValueError):
        world.service.feedback(cancelled_loop.id, "completed", now=utc(25, 7))
    # 拒绝无效改期时间，且事务不留下半截 outcome。
    with pytest.raises(ValueError):
        world.service.feedback(rescheduled.id, "rescheduled", due_at=utc(24, 1), now=utc(25, 7))
    assert len(outcomes(world.service, rescheduled.id)) == 1


def test_correct_loop_with_user_reply_writes_outcome_and_links_action(world: World):
    loop = world.loop("提醒我明天下午3点给客户回电话")
    acted = world.service.tick(now=utc(25, 6, 50))[0]
    action_id = acted.action_id or ""
    world.clock.set(utc(25, 6, 55))
    reply = world.add_user(
        "不对，不是明天下午，是后天下午4点提醒我交周报",
        when=utc(25, 6, 55),
    )
    corrected = world.service.apply_reply(loop.id, reply.message_id, action_id=action_id)
    assert corrected.kind == "corrected" and corrected.action_id == action_id
    assert corrected.status_after == "active"
    assert corrected.due_before == loop.due_at
    assert corrected.due_after == utc(27, 8)
    current = world.service.get_loop(loop.id)
    assert current.due_at == utc(27, 8)
    assert current.correction_count == 1
    assert current.status == "active"
    assert current.quote == loop.quote  # 原始承诺证据不被覆盖
    assert corrected.message_id == reply.message_id
    history = world.service.history(loop.id)
    assert any(item.kind == "corrected" and item.action_id == action_id for item in history["outcomes"])

    # 用户纠正后只产生待批准的 procedure 修订草案；当前提醒行为不变。
    drafts = world.service.list_procedures(status="draft")
    assert len(drafts) == 1
    draft = drafts[0]
    assert draft.status == "draft"
    assert draft.meta["kind"] == "open_loop_revision"
    assert draft.meta["old_action_kind"] == "reminder"
    assert draft.meta["policy"]["action_kind"] == "question"
    assert draft.meta["requires_user_approval"] is True
    assert current.pending_procedure_id == draft.id
    assert world.service.get_procedure(draft.id)["procedure"].status == "draft"

    # 未批准前下一次仍按原策略: reminder，而非草案的 question。
    before = world.service.tick(now=utc(27, 7, 45))
    action = next(d for d in before if d.loop_id == loop.id)
    assert action.decision == "act" and action.action_id
    old_action = world.service.get_action(action.action_id or "")
    assert old_action.kind == "reminder" and old_action.procedure_id is None
    assert old_action.procedure_use_id is None
    assert draft.id not in json_meta(old_action.meta).get("procedure_id", "")

    # 用户批准草案后才生效；先前使用记录保持 neutral / 不复用。
    active = world.service.approve_procedure(draft.id)
    assert active.status == "active"
    assert world.service.get_loop(loop.id).pending_procedure_id is None
    # 新策略下一次动作应为 question，并带有 procedure 与 use 关联。
    # 审批生效不绕过频率闸门；等距上一动作满一个默认最短间隔后再判断。
    next_decision = next(d for d in world.service.tick(now=utc(27, 12)) if d.loop_id == loop.id)
    assert next_decision.decision == "act"
    new_action = world.service.get_action(next_decision.action_id or "")
    assert new_action.kind == "question"
    assert new_action.procedure_id == active.id
    assert new_action.procedure_use_id
    assert next_decision.procedure_id == active.id
    use = world.service.get_procedure_use(new_action.procedure_use_id or "")
    assert use.reused == 0 and use.result == "pending"
    done = world.service.feedback(loop.id, "completed", action_id=new_action.id, now=utc(27, 12, 1))
    assert done.kind == "completed"
    assert world.service.get_procedure_use(use.id).result == "success"
    refreshed = world.service.get_procedure(active.id)["procedure"]
    assert refreshed.success_count == 1 and refreshed.failure_count == 0


def test_repeated_ignores_only_propose_revision_draft_and_requires_approval(world: World):
    loop = world.loop("我会完成合同审核", due_at=None)
    first = world.service.tick(now=utc(24, 3))[0]
    first_action = first.action_id or ""
    assert first.decision == "act"

    # 第一次忽略：outcome 关联原 action，延长 snooze，不产生草案。
    one = world.service.feedback(loop.id, "ignored", action_id=first_action, now=utc(24, 3, 5))
    assert one.kind == "ignored" and one.action_id == first_action
    assert one.status_after == "active" and one.due_after is None  # 忽略不改原期限
    current = world.service.get_loop(loop.id)
    assert current.ignore_count == 1 and current.snooze_until == "2026-12-25T03:05:00+00:00"
    assert world.service.list_procedures(status="draft") == []

    # 第二次忽略：达到阈值后 loop 变为 ignored，只生成 procedure 草案。
    second_decision = world.service.tick(now=utc(25, 3, 5))[0]
    second_action = second_decision.action_id or ""
    assert second_decision.decision == "act" and second_action != first_action
    two = world.service.feedback(loop.id, "ignored", note="还是先别催", action_id=second_action, now=utc(25, 3, 6))
    assert two.kind == "ignored" and two.action_id == second_action
    assert two.status_after == "ignored"
    current = world.service.get_loop(loop.id)
    assert current.status == "ignored" and current.status_reason == "repeated_ignored"
    assert current.ignore_count == 2

    drafts = world.service.list_procedures(status="draft")
    assert len(drafts) == 1
    draft = drafts[0]
    assert draft.status == "draft" and draft.meta["kind"] == "open_loop_revision"
    assert draft.meta["old_action_kind"] == "reminder"
    assert draft.meta["policy"]["action_kind"] == "question"
    assert 240 < draft.meta["policy"]["min_interval_minutes"] <= 1440
    assert current.pending_procedure_id == draft.id
    assert world.service.get_procedure(draft.id)["procedure"].status == "draft"

    # 忽略 arch loop 已是终态，不会继续提醒。
    assert world.service.tick(now=utc(26, 3)) == []

    # 草案未批准，新 loop 仍按默认策略 reminder 行为；需要用户批准才会影响未来。
    before_message = world.add_user("我会整理客户名单", when=utc(25, 4))
    before_candidate = world.candidates(before_message.message_id, when=utc(25, 4))[0]
    before_loop = world.service.confirm_candidate(before_candidate.id, due_at=utc(26, 4), now=utc(25, 4))
    before_decision = next(
        d for d in world.service.tick(now=utc(26, 3, 45)) if d.loop_id == before_loop.id
    )
    before_action = world.service.get_action(before_decision.action_id or "")
    assert before_action.kind == "reminder" and before_action.procedure_id is None
    world.service.feedback(before_loop.id, "completed", action_id=before_action.id, now=utc(26, 3, 46))

    # 用户批准后修订才生效。
    active = world.service.approve_procedure(draft.id)
    assert active.status == "active"
    assert world.service.list_procedures(status="draft") == []
    assert world.service.get_loop(loop.id).pending_procedure_id is None
    assert world.service.get_procedure(draft.id)["procedure"].status == "active"

    # 下一次使用: 新 loop 走新策略（question），记录 reused=0 并在完成后记 success。
    next_message = world.add_user("我会整理客户名单", when=utc(26, 4))
    next_candidate = world.candidates(next_message.message_id, when=utc(26, 4))[0]
    next_loop = world.service.confirm_candidate(next_candidate.id, due_at=utc(27, 4), now=utc(26, 4))
    # 新策略提前量缩小到 5 分钟；在旧策略的 15 分钟窗口内尚不应行动。
    assert next(d for d in world.service.tick(now=utc(27, 3, 45)) if d.loop_id == next_loop.id).reason == "before_due"
    ok_decision = next(d for d in world.service.tick(now=utc(27, 3, 56)) if d.loop_id == next_loop.id)
    assert ok_decision.decision == "act" and ok_decision.procedure_id == active.id
    ok_action = world.service.get_action(ok_decision.action_id or "")
    assert ok_action.kind == "question" and ok_action.procedure_id == active.id
    assert ok_action.procedure_use_id
    use_ok = world.service.get_procedure_use(ok_action.procedure_use_id or "")
    assert use_ok.reused == 0 and use_ok.result == "pending"
    world.service.feedback(next_loop.id, "completed", action_id=ok_action.id, now=utc(27, 3, 57))
    assert world.service.get_procedure_use(use_ok.id).result == "success"
    assert world.service.get_procedure(active.id)["procedure"].success_count == 1

    # 再下一次使用同一 active procedure: reused=1；用户放弃 -> failure 并回写 procedure 统计。
    fail_message = world.add_user("我会整理报价", when=utc(27, 4))
    fail_candidate = world.candidates(fail_message.message_id, when=utc(27, 4))[0]
    fail_loop = world.service.confirm_candidate(fail_candidate.id, due_at=utc(28, 4), now=utc(27, 4))
    fail_decision = next(d for d in world.service.tick(now=utc(28, 3, 56)) if d.loop_id == fail_loop.id)
    fail_action = world.service.get_action(fail_decision.action_id or "")
    assert fail_action.procedure_id == active.id and fail_action.procedure_use_id
    use_fail = world.service.get_procedure_use(fail_action.procedure_use_id or "")
    assert use_fail.reused == 1 and use_fail.result == "pending"
    world.service.feedback(fail_loop.id, "dropped", note="这次先不做", action_id=fail_action.id, now=utc(28, 3, 57))
    assert world.service.get_procedure_use(use_fail.id).result == "failure"
    refreshed = world.service.get_procedure(active.id)["procedure"]
    assert refreshed.success_count == 1 and refreshed.failure_count == 1


def test_reject_procedure_draft_leaves_loop_active_and_strategy_unchanged(world: World):
    loop = world.loop("我会整理发票", due_at=None)
    world.service.tick(now=utc(24, 3))
    world.service.feedback(loop.id, "ignored", now=utc(24, 3, 5))
    world.service.tick(now=utc(25, 3, 5))
    world.service.feedback(loop.id, "ignored", now=utc(25, 3, 6))
    draft = world.service.list_procedures(status="draft")[0]
    retired = world.service.reject_procedure(draft.id)
    assert retired.status == "retired"
    assert world.service.get_loop(loop.id).pending_procedure_id is None
    assert world.service.get_loop(loop.id).status == "ignored"  # 反馈结果不撤销
    # 没有 active 修订：可重新为新 loop 使用默认 reminder
    msg = world.add_user("我会整理快递", when=utc(25, 4))
    cand = world.candidates(msg.message_id, when=utc(25, 4))[0]
    fresh = world.service.confirm_candidate(cand.id, due_at=utc(26, 4), now=utc(25, 4))
    decision = next(d for d in world.service.tick(now=utc(26, 3, 45)) if d.loop_id == fresh.id)
    assert world.service.get_action(decision.action_id or "").kind == "reminder"


def test_approving_revised_draft_retires_previous_revision(world: World):
    first = world.loop("我会整理客户名单", due_at=None)
    world.service.tick(now=utc(24, 3))
    world.service.feedback(first.id, "ignored", now=utc(24, 3, 5))
    world.service.tick(now=utc(25, 3, 5))
    world.service.feedback(first.id, "ignored", now=utc(25, 3, 6))
    draft_one = world.service.list_procedures(status="draft")[0]
    active_one = world.service.approve_procedure(draft_one.id)
    assert active_one.status == "active"

    # 另一个 loop 经一次纠正生成第二个草案；批准时旧修订版退役，只保留一个 active。
    second = world.loop("提醒我明天下午3点给客户回电话", when=utc(25, 4))
    world.service.tick(now=utc(25, 6, 50))
    world.clock.set(utc(25, 6, 55))
    reply = world.add_user("不对，是后天下午4点提醒我回电话", when=utc(25, 6, 55))
    world.service.apply_reply(second.id, reply.message_id, now=utc(25, 6, 55))
    draft_two = next(p for p in world.service.list_procedures(status="draft") if p.id != draft_one.id)
    active_two = world.service.approve_procedure(draft_two.id)
    assert active_two.status == "active"
    assert world.service.get_procedure(active_one.id)["procedure"].status == "retired"
    assert [p.id for p in world.service.list_procedures(status="active")] == [active_two.id]


# ---------------------------------------------------------------------------
# 5. 入口边界与配置
# ---------------------------------------------------------------------------


def test_disabled_config_is_a_noop(world: World, monkeypatch):
    monkeypatch.setattr(CONFIG.memory, "open_loops", MemoryOpenLoopConfig(enabled=False))
    service = OpenLoopService(world.store, notifier=world.notifier, now=world.clock)
    msg = world.add_user("提醒我明天下午3点给客户回电话")
    assert service.extract_candidates(episode_id=msg.episode_id, now=T0) == []
    assert service.tick(now=T0) == []


def test_config_validates_quiet_hours_and_action_kinds():
    with pytest.raises(ValueError):
        MemoryOpenLoopConfig(quiet_start="25:00")
    with pytest.raises(ValueError):
        MemoryOpenLoopConfig(default_action_kind="email")
    with pytest.raises(ValueError):
        MemoryOpenLoopConfig(timezone="Not/A_Timezone")

    cfg = MemoryOpenLoopConfig()
    assert cfg.enabled is True and cfg.default_action_kind == "reminder"
    assert "reminder" in cfg.allowed_action_kinds and "draft" in cfg.allowed_action_kinds
    assert "normal" in cfg.allowed_sensitivities


def test_allowed_sensitivities_can_opt_in_private(world: World, monkeypatch):
    monkeypatch.setattr(
        CONFIG.memory,
        "open_loops",
        MemoryOpenLoopConfig(allowed_sensitivities=["normal", "private"]),
    )
    service = OpenLoopService(world.store, notifier=world.notifier, now=world.clock)
    msg = world.add_user("提醒我明天下午3点取体检报告", sensitivity="private")
    candidates = service.extract_candidates(episode_id=msg.episode_id, now=T0)
    assert len(candidates) == 1 and candidates[0].sensitivity == "private"


def test_feedback_rejects_unknown_kinds_and_action_from_another_loop(world: World):
    loop = world.loop("提醒我明天下午3点给客户回电话")
    message = world.add_user("我会整理客户名单", when=utc(24, 1, 2))
    other_candidate = world.candidates(message.message_id, when=utc(24, 1, 2))[0]
    other_loop = world.service.confirm_candidate(other_candidate.id, due_at=utc(25, 7), now=utc(24, 1, 2))
    world.service.tick(now=utc(25, 6, 50))
    other_action = actions(world.service, other_loop.id)[0]
    with pytest.raises(ValueError):
        world.service.feedback(loop.id, "completed", action_id=other_action.id, now=utc(25, 6, 51))
    with pytest.raises(ValueError):
        world.service.feedback(loop.id, "unknown", now=utc(25, 6, 51))
    with pytest.raises(ValueError):
        world.service.feedback(loop.id, "rescheduled", now=utc(25, 6, 51))  # 缺 due_at
    with pytest.raises(ValueError):
        world.service.feedback(loop.id, "rescheduled", due_at=utc(25, 6, 51), now=utc(25, 6, 51))  # 非未来


@pytest.mark.parametrize(
    "text",
    [
        "等完成了再说",
        "我没能搞定",
        "我还没完成",
        "他说搞定了",
        "听说已经完成了",
        "如果完成了再说",
        "做完了吗？",
        "完成了没",
        "好像完成了",
        "等做完再提醒我",
        "不是完成了",
        "尚未搞定",
        "我今天提交",
    ],
)
def test_feedback_inference_ignores_negated_conditional_reported_and_question(text: str):
    assert infer_feedback_kind(text) is None
    assert feedback_needs_confirmation(text) is True


@pytest.mark.parametrize("text", ["今天做", "今天发周报"])
def test_feedback_inference_does_not_treat_future_plan_as_completion(text: str):
    assert infer_feedback_kind(text) is None


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("完成了", "completed"),
        ("做完了", "completed"),
        ("已经完成了", "completed"),
        ("今天已经完成了", "completed"),
        ("都做完了", "completed"),
        ("确认完成了", "completed"),
        ("我搞定了", "completed"),
        ("先不管", "ignored"),
        ("先不管了", "ignored"),
        ("不用提醒了", "cancelled"),
        ("取消", "cancelled"),
        ("不做了", "dropped"),
        ("放弃吧", "dropped"),
        ("改到明天下午3点", "rescheduled"),
        ("不对，是后天下午4点提醒我回电话", "corrected"),
    ],
)
def test_feedback_inference_requires_direct_assertion(text: str, expected: str):
    assert infer_feedback_kind(text) == expected


@pytest.mark.parametrize(
    ("text", "expected_title"),
    [
        ("不对，不是交周报，应该是交月报", "交月报"),
        ("应该是给妈妈打电话", "给妈妈打电话"),
        ("其实是给妈妈打电话", "给妈妈打电话"),
        ("改成交月报", "交月报"),
        ("改成给妈妈打电话", "给妈妈打电话"),
        ("标题改成给王总回电话", "给王总回电话"),
    ],
)
def test_extract_title_correction_only_for_clear_replacements(text: str, expected_title: str):
    assert extract_title_correction(text) == expected_title
    assert infer_feedback_kind(text) == "corrected"


@pytest.mark.parametrize(
    "text",
    [
        "改到明天下午3点",
        "应该是明天下午3点",
        "应该是那个吧",
        "可能是交月报",
        "好像是要交月报",
        "其实是我忘了",
    ],
)
def test_extract_title_correction_refuses_time_only_and_ambiguous_text(text: str):
    assert extract_title_correction(text) is None


# ---------------------------------------------------------------------------
# 6. 运行层：Episode → 确认 → tick → 可见动作 → 回复/outcome → procedure
# ---------------------------------------------------------------------------


def runtime_for(world: World, *, policy: PermissionPolicy | None = None) -> OpenLoopRuntime:
    return OpenLoopRuntime(
        world.store,
        notifier=world.notifier,
        policy=policy or PermissionPolicy.from_rules(default="allow"),
        clock=world.clock,
    )


def test_runtime_episode_confirm_tick_reply_outcome_and_history(world: World):
    runtime = runtime_for(world)
    message = world.add_user("明天下午3点前我会把周报发给老板")

    suggested = runtime.observe_user_message(message)
    assert "待确认承诺" in suggested.text
    assert message.message_id in suggested.text
    assert "我会把周报发给老板" in suggested.text
    candidate = world.service.list_candidates(status="candidate")[0]
    # 尚未确认：tick 不会把它变成 action。
    assert runtime.tick().lines == ()
    assert world.service.list_loops() == []

    confirmed = runtime.handle_command(f"confirm {candidate.id[:10]} 作为 提醒 改到 明天下午3点")
    assert "已确认并持久化为 active open loop" in confirmed.text, confirmed.text
    loop = world.service.list_loops()[0]
    assert loop.status == "active" and loop.action_kind == "reminder"
    assert loop.message_id == message.message_id
    assert loop.due_at == "2026-12-25T07:00:00+00:00"
    assert loop.quote in message.content

    # 提前太多：wait，并记录理由，不打扰、不产生动作。
    before = runtime.tick()
    assert before.lines == ()
    assert decisions(world.service, loop.id)[-1].decision == "wait"
    assert decisions(world.service, loop.id)[-1].reason
    assert actions(world.service, loop.id) == []

    world.clock.set(utc(25, 6, 50))
    acted = runtime.tick()
    assert "已发出提醒" in acted.text
    assert loop.title in acted.text
    assert len(world.notifier.payloads) == 1
    sent = actions(world.service, loop.id)[0]
    assert sent.status == "delivered" and sent.kind == "reminder"
    # 发出不是完成：loop 仍 active，还没有 outcome。
    assert world.service.get_loop(loop.id).status == "active"
    assert outcomes(world.service, loop.id) == []

    world.clock.set(utc(25, 6, 55))
    reply = world.add_user("完成了", when=utc(25, 6, 55))
    recorded = runtime.observe_user_message(reply)
    assert "结果已写回" in recorded.text
    assert "已完成" in recorded.text
    outcome = outcomes(world.service, loop.id)[0]
    assert outcome.kind == "completed" and outcome.action_id == sent.id
    assert outcome.message_id == reply.message_id and outcome.loop_id == loop.id
    assert world.service.get_loop(loop.id).status == "completed"
    assert runtime.tick().lines == ()

    history = runtime.handle_command(f"history {loop.id[:10]}")
    assert "原话" in history.text and "决策依据" in history.text
    assert "已完成" in history.text and sent.id in history.text
    assert "Episode" in history.text and message.message_id in history.text


@pytest.mark.parametrize(
    ("reply", "expected_title"),
    [
        ("不对，不是交周报，应该是交月报", "交月报"),
        ("其实是给妈妈打电话", "给妈妈打电话"),
        ("改成交月报", "交月报"),
        ("标题改成给王总回电话", "给王总回电话"),
    ],
)
def test_runtime_natural_language_correction_updates_title_without_rewriting_quote(
    world: World, reply: str, expected_title: str
):
    loop = world.loop("提醒我明天下午3点交周报")
    runtime = runtime_for(world)
    world.clock.set(utc(25, 6, 55))
    message = world.add_user(reply, when=utc(25, 6, 55))

    result = runtime.observe_user_message(message)

    assert "结果已写回" in result.text and "已纠正" in result.text
    current = world.service.get_loop(loop.id)
    assert current.title == expected_title
    assert current.due_at == loop.due_at
    assert current.status == "active" and current.quote == loop.quote
    recorded = outcomes(world.service, loop.id)[-1]
    assert recorded.kind == "corrected" and recorded.message_id == message.message_id
    assert recorded.meta["title_before"] == "交周报"
    assert recorded.meta["title_after"] == expected_title


def test_runtime_time_only_reply_reschedules_without_changing_title(world: World):
    loop = world.loop("提醒我明天下午3点交周报")
    runtime = runtime_for(world)
    world.clock.set(utc(25, 6, 55))
    message = world.add_user("改到后天下午4点", when=utc(25, 6, 55))

    result = runtime.observe_user_message(message)

    assert "结果已写回" in result.text and "已改期" in result.text
    current = world.service.get_loop(loop.id)
    assert current.title == loop.title == "交周报"
    assert current.due_at == utc(27, 8)
    assert outcomes(world.service, loop.id)[-1].kind == "rescheduled"


@pytest.mark.parametrize("reply", ["应该是那个吧", "可能是交月报", "其实是我忘了"])
def test_runtime_ambiguous_title_correction_asks_without_writing_state(world: World, reply: str):
    loop = world.loop("提醒我明天下午3点交周报")
    runtime = runtime_for(world)
    world.clock.set(utc(25, 6, 55))
    message = world.add_user(reply, when=utc(25, 6, 55))

    result = runtime.observe_user_message(message)

    assert "需要确认" in result.text
    current = world.service.get_loop(loop.id)
    assert current.title == loop.title
    assert current.due_at == loop.due_at
    assert outcomes(world.service, loop.id) == []


def test_runtime_reject_reschedule_correct_cancel_drop_commands(world: World):
    runtime = runtime_for(world)
    rejected_message = world.add_user("我会整理书架")
    runtime.observe_user_message(rejected_message)
    rejected_candidate = world.service.list_candidates(status="candidate")[0]
    rejected = runtime.handle_command(f"reject {rejected_candidate.id} 只是随口说说")
    assert "已拒绝候选承诺" in rejected.text
    assert world.service.list_candidates(status="candidate") == []
    assert "操作失败" in runtime.handle_command(f"confirm {rejected_candidate.id}").text

    loop = world.loop("提醒我明天下午3点给客户回电话", when=utc(24, 1, 10))
    changed = runtime.handle_command(f"reschedule {loop.id[:10]} 2026-12-26 10:00")
    assert "已改期" in changed.text
    rescheduled = world.service.get_loop(loop.id)
    assert rescheduled.due_at == utc(26, 2)  # Asia/Shanghai 10:00
    assert outcomes(world.service, loop.id)[-1].kind == "rescheduled"

    corrected = runtime.handle_command(f"correct {loop.id} 给王总回电话")
    assert "已纠正" in corrected.text
    fixed = world.service.get_loop(loop.id)
    assert fixed.title == "给王总回电话" and fixed.quote == rescheduled.quote
    assert outcomes(world.service, loop.id)[-1].kind == "corrected"

    cancelled = runtime.handle_command(f"cancel {loop.id}")
    assert "已取消" in cancelled.text
    assert world.service.get_loop(loop.id).status == "cancelled"
    assert world.service.tick(now=utc(26, 2)) == []

    dropped_loop = world.loop("我会整理发票", when=utc(24, 1, 20))
    dropped = runtime.handle_command(f"drop {dropped_loop.id}")
    assert "不做了" in dropped.text
    assert world.service.get_loop(dropped_loop.id).status == "dropped"
    assert outcomes(world.service, dropped_loop.id)[-1].kind == "dropped"


def test_runtime_approval_gate_and_question_action_link_outcome(world: World):
    runtime = runtime_for(world, policy=PermissionPolicy.from_rules())  # 默认 ask
    message = world.add_user("提醒我明天下午3点给客户回电话")
    runtime.observe_user_message(message)
    candidate = world.service.list_candidates(status="candidate")[0]
    confirmed = runtime.handle_command(f"confirm {candidate.id} 作为 询问")
    assert "已确认" in confirmed.text
    loop = world.service.list_loops()[0]
    assert loop.action_kind == "question"

    world.clock.set(utc(25, 6, 50))
    pending = runtime.tick()
    assert "等待批准" in pending.text and "尚未发出" in pending.text
    assert world.notifier.payloads == []
    action = actions(world.service, loop.id)[0]
    assert action.status == "pending_approval" and action.kind == "question"

    # 同一待审批动作不重复刷屏，更不会偷偷发出。
    again = runtime.tick()
    assert "等待批准" not in again.text
    assert world.notifier.payloads == []
    assert len(actions(world.service, loop.id)) == 1

    world.clock.set(utc(25, 6, 51))
    approved = runtime.handle_command(f"approve {action.id[:12]}")
    assert "已批准动作" in approved.text and "已发出询问" in approved.text
    assert len(world.notifier.payloads) == 1
    delivered = world.service.get_action(action.id)
    assert delivered.status == "delivered" and delivered.kind == "question"
    assert outcomes(world.service, loop.id) == []

    world.clock.set(utc(25, 6, 55))
    reply = world.add_user("先不管", when=utc(25, 6, 55))
    recorded = runtime.observe_user_message(reply)
    assert "先忽略" in recorded.text
    outcome = outcomes(world.service, loop.id)[0]
    assert outcome.kind == "ignored" and outcome.action_id == action.id
    assert world.service.get_loop(loop.id).status == "active"


def test_runtime_draft_is_delivered_as_low_risk_action(world: World):
    runtime = runtime_for(world)
    message = world.add_user("明天下午3点前我会给老板发周报草稿")
    runtime.observe_user_message(message)
    candidate = world.service.list_candidates(status="candidate")[0]
    assert "已确认" in runtime.handle_command(f"confirm {candidate.id} 作为 草稿").text
    loop = world.service.list_loops()[0]
    assert loop.action_kind == "draft"
    world.clock.set(utc(25, 6, 50))
    result = runtime.tick()
    assert "已发出草稿" in result.text
    action = actions(world.service, loop.id)[0]
    assert action.kind == "draft" and action.status == "delivered"
    # 草稿只产生了一份供用户处理的文本，不代表发送或完成。
    assert world.service.get_loop(loop.id).status == "active"


def test_runtime_revision_only_after_approval_then_reuse_success_is_recorded(world: World):
    runtime = runtime_for(world)
    loop = world.loop("我会完成合同审核", due_at=None)

    world.clock.set(utc(24, 3))
    first = runtime.tick()
    assert "已发出提醒" in first.text
    first_action = actions(world.service, loop.id)[0]
    reply = world.add_user("先不管", when=utc(24, 3, 5))
    world.clock.set(utc(24, 3, 5))
    runtime.observe_user_message(reply)
    assert outcomes(world.service, loop.id)[-1].kind == "ignored"
    assert world.service.list_procedures(status="draft") == []

    world.clock.set(utc(25, 3, 5))
    second = runtime.tick()
    assert "已发出提醒" in second.text
    second_action = actions(world.service, loop.id)[-1]
    assert second_action.id != first_action.id
    world.clock.set(utc(25, 3, 6))
    reply2 = world.add_user("先不管", when=utc(25, 3, 6))
    after_second = runtime.observe_user_message(reply2)
    assert "待批准的 procedure 修订草案" in after_second.text
    assert "尚未生效" in after_second.text
    assert world.service.get_loop(loop.id).status == "ignored"
    assert world.service.list_procedures(status="active") == []
    draft = world.service.list_procedures(status="draft")[0]
    assert draft.meta["requires_user_approval"] is True
    # 草案没有生效：不存在 active 修订，也没有成功/失败使用。
    assert world.service.list_procedures(status="active") == []
    approved = runtime.handle_command(f"approve-procedure {draft.id[:10]}")
    assert "已批准 procedure 修订" in approved.text
    active = world.service.list_procedures(status="active")[0]
    assert active.id == draft.id

    def next_loop(title: str, when: str, due_text: str):
        world.clock.set(when)
        msg = world.add_user(title, when=when)
        suggestion = runtime.observe_user_message(msg)
        assert "待确认承诺" in suggestion.text
        candidate = next(c for c in world.service.list_candidates(status="candidate") if c.message_id == msg.message_id)
        result = runtime.handle_command(f"confirm {candidate.id} 改到 {due_text}")
        assert "已确认" in result.text
        return world.service.get_loop(next(l.id for l in world.service.list_loops() if l.candidate_id == candidate.id))

    renewed = next_loop("我会整理客户名单", utc(25, 4), "2026-12-26 12:00")
    world.clock.set(utc(26, 3, 56))
    acted = runtime.tick()
    assert "已发出询问" in acted.text
    reused_action = actions(world.service, renewed.id)[0]
    assert reused_action.kind == "question" and reused_action.procedure_id == active.id
    use = world.service.get_procedure_use(reused_action.procedure_use_id or "")
    assert use.reused == 0 and use.result == "pending"
    world.clock.set(utc(26, 3, 57))
    done = world.add_user("完成了", when=utc(26, 3, 57))
    runtime.observe_user_message(done)
    assert world.service.get_procedure_use(use.id).result == "success"
    assert world.service.get_procedure(active.id)["procedure"].success_count == 1

    again = next_loop("我会整理报价", utc(26, 4), "2026-12-27 12:00")
    world.clock.set(utc(27, 3, 56))
    acted_again = runtime.tick()
    assert "已发出询问" in acted_again.text
    next_action = actions(world.service, again.id)[0]
    assert next_action.kind == "question" and next_action.procedure_id == active.id
    second_use = world.service.get_procedure_use(next_action.procedure_use_id or "")
    assert second_use.reused == 1 and second_use.result == "pending"
    world.clock.set(utc(27, 3, 57))
    completion = world.add_user("完成了", when=utc(27, 3, 57))
    done2 = runtime.observe_user_message(completion)
    assert "结果已写回" in done2.text
    assert world.service.get_procedure_use(second_use.id).result == "success"
    history = runtime.handle_command(f"history {again.id}").text
    assert "reused=yes" in history and "result=success" in history


def test_runtime_early_completion_before_first_reminder(world: World):
    runtime = runtime_for(world)
    message = world.add_user("明天下午3点前我会把周报发给老板")
    runtime.observe_user_message(message)
    candidate = world.service.list_candidates(status="candidate")[0]
    assert "已确认" in runtime.handle_command(f"confirm {candidate.id}").text
    loop = world.service.get_loop(
        next(item.id for item in world.service.list_loops() if item.candidate_id == candidate.id)
    )
    assert actions(world.service, loop.id) == []

    world.clock.set(utc(24, 1, 5))
    reply = world.add_user("做完了", when=utc(24, 1, 5))
    done = runtime.observe_user_message(reply)
    assert "结果已写回" in done.text
    assert "尚无已发出动作" in done.text
    outcome = outcomes(world.service, loop.id)[0]
    assert outcome.kind == "completed" and outcome.action_id is None
    assert world.service.get_loop(loop.id).status == "completed"

    world.clock.set(utc(25, 6, 50))
    assert runtime.tick().lines == ()
    assert actions(world.service, loop.id) == []
    assert world.notifier.payloads == []


def test_runtime_ambiguous_feedback_asks_before_writing(world: World):
    runtime = runtime_for(world)
    loop = world.loop("提醒我明天下午3点给客户回电话")

    for minute, text in enumerate(("等完成了再说", "我没能搞定", "他说搞定了", "完成了没"), 1):
        when = utc(24, 1, minute)
        world.clock.set(when)
        reply = world.add_user(text, when=when)
        result = runtime.observe_user_message(reply)
        assert "需要确认" in result.text
        assert "/loops done" in result.text
        assert "没有写回" in result.text
        assert outcomes(world.service, loop.id) == []
        assert world.service.get_loop(loop.id).status == "active"

    # “确认完成了”才是明确断言，不能通过不确定性文本静默关单。
    world.clock.set(utc(24, 1, 10))
    reply = world.add_user("确认完成了", when=utc(24, 1, 10))
    result = runtime.observe_user_message(reply)
    assert "结果已写回" in result.text
    assert outcomes(world.service, loop.id)[-1].kind == "completed"
    assert world.service.get_loop(loop.id).status == "completed"
    assert actions(world.service, loop.id) == []


def test_runtime_feedback_with_multiple_active_loops_requires_explicit_target(world: World):
    runtime = runtime_for(world)
    first = world.loop("提醒我明天下午3点给客户回电话")
    second = world.loop("提醒我明天下午4点整理发票")
    # 模拟没有持久绑定的旧库 / 绑定丢失：多个 active 时不能猜目标。
    with world.store.transaction() as conn:
        conn.execute("DELETE FROM open_loop_feedback_bindings WHERE scope = ?", ("default",))

    world.clock.set(utc(24, 1, 5))
    reply = world.add_user("完成了", when=utc(24, 1, 5))
    result = runtime.observe_user_message(reply)
    assert "需要确认是哪件事" in result.text
    assert "没有写回任何状态" in result.text
    assert outcomes(world.service, first.id) == []
    assert outcomes(world.service, second.id) == []
    assert world.service.get_loop(first.id).status == "active"
    assert world.service.get_loop(second.id).status == "active"

    # /loops done 仍是指定到具体事项的兜底命令。
    assert "已完成" in runtime.handle_command(f"done {first.id[:12]}").text
    assert world.service.get_loop(first.id).status == "completed"
    assert world.service.get_loop(second.id).status == "active"


def test_runtime_latest_confirmed_loop_is_target_with_multiple_active(world: World):
    runtime = runtime_for(world)
    first = world.loop("提醒我明天下午3点给客户回电话")
    second = world.loop("提醒我明天下午4点整理发票")

    world.clock.set(utc(24, 1, 5))
    reply = world.add_user("完成了", when=utc(24, 1, 5))
    result = runtime.observe_user_message(reply)
    assert "结果已写回" in result.text
    assert outcomes(world.service, first.id) == []
    outcome = outcomes(world.service, second.id)[0]
    assert outcome.kind == "completed" and outcome.action_id is None
    assert world.service.get_loop(first.id).status == "active"
    assert world.service.get_loop(second.id).status == "completed"


def test_runtime_feedback_target_survives_restart_after_delivery(world: World):
    runtime = runtime_for(world)
    loop = world.loop("我会完成合同审核", due_at=None)
    world.clock.set(utc(24, 3))
    assert "已发出提醒" in runtime.tick().text
    action = actions(world.service, loop.id)[0]
    assert action.status == "delivered"

    restarted = runtime_for(world)
    world.clock.set(utc(24, 3, 5))
    reply = world.add_user("完成了", when=utc(24, 3, 5))
    result = restarted.observe_user_message(reply)
    assert "结果已写回" in result.text
    outcome = outcomes(world.service, loop.id)[0]
    assert outcome.kind == "completed" and outcome.action_id == action.id
    assert world.service.get_loop(loop.id).status == "completed"


def test_runtime_feedback_falls_back_to_recent_delivered_action_without_binding(world: World):
    runtime = runtime_for(world)
    loop = world.loop("我会整理发票", due_at=None)
    world.clock.set(utc(24, 3))
    runtime.tick()
    action = actions(world.service, loop.id)[0]
    # 模拟旧库或绑定表意外丢失：仍可从最近 delivered 动作恢复目标。
    with world.store.transaction() as conn:
        conn.execute("DELETE FROM open_loop_feedback_bindings WHERE scope = ?", ("default",))

    restarted = runtime_for(world)
    world.clock.set(utc(24, 3, 5))
    reply = world.add_user("完成了", when=utc(24, 3, 5))
    result = restarted.observe_user_message(reply)
    assert "结果已写回" in result.text
    outcome = outcomes(world.service, loop.id)[0]
    assert outcome.kind == "completed" and outcome.action_id == action.id


def test_runtime_natural_reply_cannot_approve_pending_action(world: World):
    runtime = runtime_for(world, policy=PermissionPolicy.from_rules(default="ask"))
    loop = world.loop("我会完成合同审核", due_at=None)
    world.clock.set(utc(24, 3))
    pending = runtime.tick()
    assert "等待批准" in pending.text and "尚未发出" in pending.text
    action = actions(world.service, loop.id)[0]
    assert action.status == "pending_approval"

    world.clock.set(utc(24, 3, 2))
    approve_reply = world.add_user("批准了", when=utc(24, 3, 2))
    runtime.observe_user_message(approve_reply)
    assert world.service.get_action(action.id).status == "pending_approval"
    assert outcomes(world.service, loop.id) == []
    assert world.notifier.payloads == []

    # 用户亲自报告完成后可以关单，但待审批动作只能作废，不能算作已发出。
    world.clock.set(utc(24, 3, 5))
    done_reply = world.add_user("完成了", when=utc(24, 3, 5))
    result = runtime.observe_user_message(done_reply)
    assert "结果已写回" in result.text
    assert outcomes(world.service, loop.id)[-1].kind == "completed"
    assert world.service.get_action(action.id).status == "dismissed"
    assert world.notifier.payloads == []
    assert world.service.get_loop(loop.id).status == "completed"


def test_runtime_default_notifier_keeps_existing_file_delivery(world: World, tmp_path, monkeypatch):
    sink = tmp_path / "notifications.jsonl"
    monkeypatch.setattr(CONFIG.proactive, "notify_path", str(sink))
    runtime = OpenLoopRuntime(
        world.store,
        policy=world.policy,
        clock=world.clock,
    )
    loop = world.loop("我会完成合同审核", due_at=None)
    world.clock.set(utc(24, 3))

    result = runtime.tick()

    assert "已发出提醒" in result.text
    assert actions(world.service, loop.id)[0].status == "delivered"
    payloads = [json.loads(line) for line in sink.read_text(encoding="utf-8").splitlines()]
    assert len(payloads) == 1
    assert payloads[0]["type"] == "open_loop_action"
    assert payloads[0]["loop_id"] == loop.id
