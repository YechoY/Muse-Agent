"""可注册的 Trigger 类型。

新增 ``cron`` / ``event`` / ``webhook`` 之类调度方式只需实现同样四个
类方法并 ``registry.register(...)``，引擎无需改动。内置 once/interval/
condition 的 spec 都是可 JSON 化字典，持久化在 tasks.trigger_json。
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from muse.proactive.models import parse_time


def _utc(moment: datetime) -> datetime:
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def _positive_seconds(spec: dict[str, Any], key: str, default: float | None = None) -> float:
    value = spec.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise ValueError(f"trigger.{key} 必须是正数，收到 {value!r}")
    return float(value)


def _optional_datetime(spec: dict[str, Any], key: str) -> datetime | None:
    if spec.get(key) in (None, ""):
        return None
    parsed = parse_time(spec[key]) if isinstance(spec[key], (str, datetime)) else None
    if parsed is None:
        raise ValueError(f"trigger.{key} 必须是 ISO 时间，收到 {spec[key]!r}")
    return parsed


def _reject_unknown(spec: dict[str, Any], allowed: set[str], kind: str) -> None:
    extra = set(spec) - allowed
    if extra:
        raise ValueError(f"{kind} trigger 有未知字段：{sorted(extra)}")


class OnceTrigger:
    kind = "once"

    @classmethod
    def validate(cls, spec: dict[str, Any]) -> None:
        _reject_unknown(spec, {"type", "at", "run_at"}, cls.kind)
        at = spec.get("at", spec.get("run_at"))
        if at not in (None, "") and _optional_datetime({"at": at}, "at") is None:
            raise ValueError("once.at 不是有效时间")

    @classmethod
    def initial_next_run(cls, spec: dict[str, Any], *, now: datetime) -> datetime | None:
        raw = spec.get("at", spec.get("run_at"))
        return parse_time(raw) if raw else now

    @classmethod
    def next_after(
        cls, spec: dict[str, Any], *, now: datetime, last_run_at: datetime | None = None
    ) -> datetime | None:
        return None


class IntervalTrigger:
    kind = "interval"

    @classmethod
    def validate(cls, spec: dict[str, Any]) -> None:
        _reject_unknown(spec, {"type", "every_seconds", "start_at"}, cls.kind)
        _positive_seconds(spec, "every_seconds")
        _optional_datetime(spec, "start_at")

    @classmethod
    def initial_next_run(cls, spec: dict[str, Any], *, now: datetime) -> datetime | None:
        start = _optional_datetime(spec, "start_at")
        return start if start is not None and start > now else now

    @classmethod
    def next_after(
        cls, spec: dict[str, Any], *, now: datetime, last_run_at: datetime | None = None
    ) -> datetime | None:
        every = _positive_seconds(spec, "every_seconds")
        # 从实际完成时间起算，错过的周期不补跑（不形成任务风暴）。
        return now + timedelta(seconds=every)


class ConditionTrigger:
    """按已注册的条件谓词轮询；谓词返回 True 才真正执行任务。"""

    kind = "condition"

    @classmethod
    def validate(cls, spec: dict[str, Any]) -> None:
        _reject_unknown(spec, {"type", "name", "poll_interval_seconds", "params"}, cls.kind)
        if not isinstance(spec.get("name"), str) or not spec["name"].strip():
            raise ValueError("condition trigger 需要非空 name")
        _positive_seconds(spec, "poll_interval_seconds", default=60)
        if "params" in spec and not isinstance(spec["params"], dict):
            raise ValueError("condition.params 必须是对象")

    @classmethod
    def initial_next_run(cls, spec: dict[str, Any], *, now: datetime) -> datetime | None:
        return now

    @classmethod
    def next_after(
        cls, spec: dict[str, Any], *, now: datetime, last_run_at: datetime | None = None
    ) -> datetime | None:
        return now + timedelta(seconds=_positive_seconds(spec, "poll_interval_seconds", default=60))


class TriggerRegistry:
    def __init__(self) -> None:
        self._triggers: dict[str, Any] = {}

    def register(self, trigger_cls: Any) -> None:
        kind = getattr(trigger_cls, "kind", None)
        if not isinstance(kind, str) or not kind:
            raise ValueError("Trigger 类必须有非空 kind")
        if kind in self._triggers:
            raise ValueError(f"Trigger 类型已注册：{kind}")
        self._triggers[kind] = trigger_cls

    def get(self, kind: str) -> Any:
        try:
            return self._triggers[kind]
        except KeyError as exc:
            choices = ", ".join(sorted(self._triggers))
            raise ValueError(f"未知 trigger 类型 {kind!r}（可用：{choices}）") from exc

    def validate(self, trigger: dict[str, Any]) -> None:
        if not isinstance(trigger, dict) or not isinstance(trigger.get("type"), str):
            raise ValueError("trigger 必须是以 type 为字符串的对象")
        self.get(trigger["type"]).validate(trigger)

    def initial_next_run(
        self, trigger: dict[str, Any], *, now: datetime | None = None
    ) -> datetime | None:
        self.validate(trigger)
        moment = _utc(now or datetime.now(timezone.utc))
        return self.get(trigger["type"]).initial_next_run(trigger, now=moment)

    def next_after(
        self,
        trigger: dict[str, Any],
        *,
        now: datetime,
        last_run_at: datetime | None = None,
    ) -> datetime | None:
        self.validate(trigger)
        return self.get(trigger["type"]).next_after(
            trigger, now=_utc(now), last_run_at=last_run_at
        )


def default_trigger_registry() -> TriggerRegistry:
    registry = TriggerRegistry()
    registry.register(OnceTrigger)
    registry.register(IntervalTrigger)
    registry.register(ConditionTrigger)
    return registry
