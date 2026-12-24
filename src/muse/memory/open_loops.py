"""个人承诺 / 未完成事项（open loop）的持续在线闭环。

这一层只感知时间、Episode、已确认的 open loop 和用户回复：不接入邮箱、
日历、微信或浏览器。主动行动仅是低风险提醒、询问和草稿，动作发出不等于
完成；结果必须由用户反馈写回。重复忽略 / 纠正只会产生 procedure 修订草案，
用户批准后才生效。
"""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, replace
from datetime import date, datetime, time, timedelta, timezone
from typing import Any, Callable, Iterable, Mapping
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from muse.config import CONFIG
from muse.core.policy import PermissionPolicy, PolicyAction, policy_from_config
from muse.memory.procedures import (
    PROCEDURE_ACTIVE,
    PROCEDURE_DRAFT,
    Procedure,
    ProcedureService,
)
from muse.proactive.notify import FileNotifier, Notifier

LOOP_CANDIDATE = "candidate"
LOOP_CANDIDATE_CONFIRMED = "confirmed"
LOOP_CANDIDATE_REJECTED = "rejected"

LOOP_ACTIVE = "active"
LOOP_COMPLETED = "completed"
LOOP_CANCELLED = "cancelled"
LOOP_IGNORED = "ignored"
LOOP_DROPPED = "dropped"
LOOP_TERMINAL = frozenset({LOOP_COMPLETED, LOOP_CANCELLED, LOOP_IGNORED, LOOP_DROPPED})

DECISION_WAIT = "wait"
DECISION_ACT = "act"
DECISION_RECORD = "record"

ACTION_KINDS = ("reminder", "question", "draft")
FEEDBACK_KINDS = (
    "completed",
    "ignored",
    "rescheduled",
    "dropped",
    "cancelled",
    "corrected",
)
_FEEDBACK_ALIASES = {
    "done": "completed",
    "complete": "completed",
    "ignore": "ignored",
    "reschedule": "rescheduled",
    "drop": "dropped",
    "cancel": "cancelled",
    "correct": "corrected",
}
POLICY_TOOL = "open_loop_act"
PROCEDURE_KIND = "open_loop_revision"
_UNSET = object()


@dataclass(frozen=True)
class OpenLoopCandidate:
    id: str
    scope: str
    episode_id: str
    message_id: str
    quote: str
    title: str
    due_at: str | None
    due_basis: str
    basis: str
    confidence: float
    status: str
    loop_id: str | None
    reason: str | None
    sensitivity: str
    created_at: str
    updated_at: str
    meta: dict[str, Any]


@dataclass(frozen=True)
class OpenLoop:
    id: str
    scope: str
    candidate_id: str
    episode_id: str
    message_id: str
    quote: str
    title: str
    due_at: str | None
    due_basis: str
    action_kind: str
    status: str
    status_reason: str | None
    ignore_count: int
    correction_count: int
    reminder_count: int
    snooze_until: str | None
    last_action_at: str | None
    last_decision_at: str | None
    pending_procedure_id: str | None
    completed_at: str | None
    created_at: str
    updated_at: str
    meta: dict[str, Any]


@dataclass(frozen=True)
class OpenLoopDecision:
    id: str
    scope: str
    loop_id: str
    decided_at: str
    decision: str
    reason: str
    detail: str
    next_check_at: str | None
    action_id: str | None
    procedure_id: str | None
    meta: dict[str, Any]


@dataclass(frozen=True)
class OpenLoopAction:
    id: str
    scope: str
    loop_id: str
    decision_id: str
    procedure_id: str | None
    kind: str
    content: str
    status: str
    dedupe_key: str
    note: str | None
    created_at: str
    updated_at: str
    delivered_at: str | None
    decided_at: str | None
    meta: dict[str, Any]
    procedure_use_id: str | None = None


@dataclass(frozen=True)
class OpenLoopOutcome:
    id: str
    scope: str
    loop_id: str
    action_id: str | None
    message_id: str | None
    kind: str
    note: str
    due_before: str | None
    due_after: str | None
    status_after: str
    created_at: str
    meta: dict[str, Any]


@dataclass(frozen=True)
class OpenLoopFeedbackTarget:
    """本次自然语言反馈可以指向的 active loop；多个候选时绝不猜。"""

    loop_id: str | None = None
    action_id: str | None = None
    ambiguous_loop_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class OpenLoopProcedureUse:
    id: str
    scope: str
    loop_id: str
    action_id: str
    procedure_id: str
    outcome_id: str | None
    reused: int
    result: str
    created_at: str
    updated_at: str
    meta: dict[str, Any]


@dataclass(frozen=True)
class OpenLoopOutbox:
    """一个已授权的主动动作的待投递记录；状态机与 audit action 分开。"""

    id: str
    scope: str
    action_id: str
    status: str
    delivery_day: str
    attempts: int
    lease_until: str | None
    claim_token: str | None
    last_error: str | None
    available_at: str | None
    delivered_at: str | None
    created_at: str
    updated_at: str
    meta: dict[str, Any]


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:20]}"


def _iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat(timespec="seconds")


def _json_load(raw: Any) -> dict[str, Any]:
    if isinstance(raw, Mapping):
        return dict(raw)
    try:
        value = json.loads(raw or "{}")
    except (TypeError, ValueError):
        return {}
    return dict(value) if isinstance(value, Mapping) else {}


def _parse_stored(value: str) -> datetime:
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _dataclass_from_row(cls: type[Any], row: Any) -> Any:
    values = dict(row)
    for key in ("meta",):
        if key in values:
            values[key] = _json_load(values[key])
    return cls(**values)


# ---------------------------------------------------------------------------
# Deterministic extraction and due-time parsing
# ---------------------------------------------------------------------------

_DAY_WORD = (
    r"(?:大后天|后天|明天|今天|明晚|今晚|"
    r"(?:下周|这周)?(?:周|星期|礼拜)[一二三四五六日天])"
)
_TIME_WORD = (
    r"(?:(?:凌晨|清晨|早上|早晨|上午|中午|下午|傍晚|晚上|夜里)\s*)?"
    r"(?:\d{1,2}[:：]\d{2}|\d{1,2}点(?:半|一刻|三刻|\d{1,2}分?)?|正午|午夜)"
)
_COMMIT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "reminder_request",
        re.compile(r"(?:记得|别忘了|提醒我|帮我记(?:一下|住)?|记一下|记着)"),
    ),
    ("explicit_todo", re.compile(r"(?:待办|todo|task)\s*[:：]", re.IGNORECASE)),
    (
        "i_will_do",
        re.compile(
            r"(?:我|我们)(?:会|要|得|需要|打算|准备|答应|保证|承诺|必须|争取)"
            r"[^。！？!?\n]{0,24}"
            r"(?:完成|做好|做完|提交|发给|发出|交|写|做|联系|预约|处理|买|去|来|"
            r"看|学|读|整理|修|改|发|带|拿|问|告诉|确认|提醒|还)"
        ),
    ),
    (
        "dated_commitment",
        re.compile(
            _DAY_WORD
            + r"[^。！？!?\n]{0,16}"
            + r"(?:我(?:会|要|得|需要|打算|准备|答应|保证|争取)|提醒我|记得|别忘了)"
        ),
    ),
)
_SENTENCE_RE = re.compile(r"[^。！？!?；;\n]+")
_CN_DIGITS = {
    "零": 0,
    "〇": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}
_WEEKDAYS = {"一": 0, "二": 1, "三": 2, "四": 3, "五": 4, "六": 5, "日": 6, "天": 6}
_DATE_WORD_RE = re.compile(r"(?P<word>大后天|后天|明天|今天|明晚|今晚)")
_CLOCK_RE = re.compile(
    r"(?P<period>凌晨|清晨|早上|早晨|上午|中午|下午|傍晚|晚上|夜里)?\s*"
    r"(?P<hour>\d{1,2}|[零〇一二两三四五六七八九十]{1,3})"
    r"(?:[:：](?P<colon_min>\d{2})|点(?P<point_min>半|一刻|三刻|\d{1,2}分?)?)"
)


def _cn_number(token: str) -> int | None:
    if token.isdigit():
        return int(token)
    if token in _CN_DIGITS:
        return _CN_DIGITS[token]
    if "十" in token:
        left, _, right = token.partition("十")
        tens = _CN_DIGITS.get(left, 1) if left else 1
        ones = _CN_DIGITS.get(right, 0) if right else 0
        return tens * 10 + ones
    return None


def parse_due_text(text: str, reference: datetime, tz: ZoneInfo) -> tuple[str | None, str]:
    """从中文原话解析绝对期限；返回 (UTC ISO, 作为依据的子串)。

    只是保守的规则解析，识别不了就返回 ``(None, "")``，不会让模型补全。
    """
    if not text or not text.strip():
        return None, ""
    ref_local = reference.astimezone(tz)
    chosen: date | None = None
    basis = ""
    default_hour = 18

    numeric_date = re.search(
        r"(?P<y>\d{4})[-/年](?P<m>\d{1,2})[-/月](?P<d>\d{1,2})日?", text
    )
    if numeric_date:
        try:
            chosen = date(
                int(numeric_date.group("y")),
                int(numeric_date.group("m")),
                int(numeric_date.group("d")),
            )
            basis = numeric_date.group(0)
        except ValueError:
            chosen = None
    if chosen is None:
        month_day = re.search(r"(?P<m>\d{1,2})月(?P<d>\d{1,2})[日号]", text)
        if month_day:
            try:
                candidate = date(
                    ref_local.year, int(month_day.group("m")), int(month_day.group("d"))
                )
                if candidate < ref_local.date():
                    candidate = candidate.replace(year=ref_local.year + 1)
                chosen = candidate
                basis = month_day.group(0)
            except ValueError:
                chosen = None
    if chosen is None:
        weekday = re.search(
            r"(?:(?P<modifier>下个?|本|这)?\s*(?:周|星期|礼拜))([一二三四五六日天])",
            text,
        )
        if weekday:
            modifier, char = weekday.group("modifier"), weekday.group(2)
            target_weekday = _WEEKDAYS[char]
            if modifier and modifier.startswith("下"):
                # “下周X”始终是下一个自然周，不是“最近一次 X”。
                next_monday = ref_local.date() - timedelta(days=ref_local.weekday()) + timedelta(days=7)
                chosen = next_monday + timedelta(days=target_weekday)
            elif modifier:
                candidate = ref_local.date() - timedelta(days=ref_local.weekday()) + timedelta(
                    days=target_weekday
                )
                if candidate < ref_local.date():
                    return None, ""
                chosen = candidate
            else:
                delta = (target_weekday - ref_local.weekday()) % 7
                chosen = ref_local.date() + timedelta(days=delta)
            basis = weekday.group(0)
    if chosen is None:
        day_match = _DATE_WORD_RE.search(text)
        if day_match:
            word = day_match.group("word")
            offsets = {"今天": 0, "今晚": 0, "明天": 1, "明晚": 1, "后天": 2, "大后天": 3}
            chosen = ref_local.date() + timedelta(days=offsets[word])
            basis = word
            if word in {"今晚", "明晚"}:
                default_hour = 20

    clock_match = _CLOCK_RE.search(text)
    chosen_time: time | None = None
    clock_basis = ""
    if clock_match:
        hour = _cn_number(clock_match.group("hour"))
        minute = 0
        if clock_match.group("colon_min"):
            minute = int(clock_match.group("colon_min"))
        elif clock_match.group("point_min"):
            raw_min = clock_match.group("point_min")
            if raw_min == "半":
                minute = 30
            elif raw_min == "一刻":
                minute = 15
            elif raw_min == "三刻":
                minute = 45
            else:
                minute = _cn_number(raw_min.rstrip("分")) or 0
        period = clock_match.group("period") or ""
        if hour is not None and 0 <= hour <= 23 and 0 <= minute <= 59:
            if period in {"下午", "傍晚", "晚上", "夜里"} and hour < 12:
                hour += 12
            elif not period and basis in {"今晚", "明晚"} and hour < 12:
                # “今晚8点”省略了“晚上”；不能按早上 8 点解析。
                hour += 12
            elif period == "中午" and 1 <= hour <= 5:
                hour += 12
            if period in {"晚上", "夜里"} and hour == 12:
                hour = 0
            try:
                chosen_time = time(hour, minute)
                clock_basis = clock_match.group(0).strip()
            except ValueError:
                chosen_time = None

    if chosen is None and chosen_time is None:
        return None, ""
    if chosen is None:
        chosen = ref_local.date()
        if chosen_time is not None:
            probe = datetime.combine(chosen, chosen_time, tzinfo=tz)
            if probe < ref_local:
                chosen = chosen + timedelta(days=1)
    if chosen_time is None:
        # “提醒我明天给妈妈打电话”：有日期无时刻时按傍晚，仍保留日期依据。
        chosen_time = time(default_hour, 0)
    local_due = datetime.combine(chosen, chosen_time, tzinfo=tz)
    due_text = " ".join(part for part in (basis, clock_basis) if part).strip()
    return _iso(local_due), due_text


def _clean_title(quote: str) -> str:
    title = quote.strip().rstrip("。！？!?；;，, ")
    title = re.sub(
        r"^(?:请|麻烦)?(?:你)?(?:记得|别忘了|提醒我|帮我记(?:一下|住)?|记一下|记着)\s*",
        "",
        title,
        flags=re.IGNORECASE,
    )
    title = re.sub(r"^(?:待办|todo|task)\s*[:：]\s*", "", title, flags=re.IGNORECASE)
    title = re.sub(
        r"^(?:我|我们)(?:会|要|得|需要|打算|准备|答应|保证|承诺|必须|争取)\s*",
        "",
        title,
    )
    title = re.sub(
        r"^(?:在|于)?"
        + _DAY_WORD
        + r"(?:上午|早上|早晨|中午|下午|傍晚|晚上|夜里)?\s*"
        + r"(?:(?:\d{1,2}[:：]\d{2}|\d{1,2}点(?:半|一刻|三刻|\d{1,2}分?)?)\s*)?"
        + r"(?:之前|以前|前)?\s*",
        "",
        title,
    )
    return (title.strip() or quote.strip())[:160]


def _normalize_feedback_kind(kind: str) -> str:
    key = str(kind or "").strip().lower()
    key = _FEEDBACK_ALIASES.get(key, key)
    if key not in FEEDBACK_KINDS:
        raise ValueError(f"不支持的 open loop 反馈：{kind}")
    return key


_FEEDBACK_SUBJECT = r"(?:(?:我|我们|我这边|这边)\s*)?"
# “今天做 / 今天提交”在中文里常表示尚未发生的安排，不能当作完成证据。
_FEEDBACK_ADVERB = (
    r"(?:(?:今天|都)\s*)?"
    r"(?P<adverb>(?:(?:已经|已|刚|刚刚|终于|总算)\s*)*)"
)
_FEEDBACK_BA_OBJECT = r"(?:把\s*[^，。！？!？,;；\s]{1,20}\s*)?"
_FEEDBACK_VERB = (
    r"(?:完成|做完|弄完|搞定|写完|处理完|办完|处理好|弄好|办好|做好|解决|"
    r"交完|交|发出去|发过去|发出|发送|发|提交|做)"
)
_FEEDBACK_PARTICLE = r"(?P<particle>(?:了|啦|咯|喽|完|好|掉|过去|出去|上去)*)"
_FEEDBACK_SOFT_TAIL = (
    r"(?:[，,\s]*(?:谢谢(?:你)?|辛苦(?:了)?|多谢(?:你)?))?"
)
_FEEDBACK_PUNCT = r"[。.!！~～\s]*"
_FEEDBACK_COMPLETED_RE = re.compile(
    r"^(?:(?:好的|好|嗯|哦|对了|确认(?:一下)?)[，,\s：:]*)*"
    + _FEEDBACK_SUBJECT
    + _FEEDBACK_ADVERB
    + _FEEDBACK_BA_OBJECT
    + _FEEDBACK_VERB
    + _FEEDBACK_PARTICLE
    + _FEEDBACK_SOFT_TAIL
    + _FEEDBACK_PUNCT
    + r"$"
)
_FEEDBACK_CORRECTION_RE = re.compile(
    r"^(?:(?:嗯|哦|对了)[，,\s]*)?"
    r"(?:"
    r"(?:不对|不是这个|不是这样|弄错了|记错了|纠正(?:一下)?|改一下)"
    r"[，,\s]*(?:不是|并非)?[^。！？!?；;\n]{0,40}?"
    r"(?:而是|应该是|其实是|正确的是|是)"
    r"|(?:不是|并非)[^。！？!?；;\n]{1,40}?"
    r"(?:而是|应该是|其实是|正确的是|是)"
    r"|(?:而是|应该是说|其实是说|应该说|应该是|其实是|正确的是|准确(?:地)?说)"
    r")"
    r"[^。！？!?；;\n]+[。.!！~～\s]*$"
)
_FEEDBACK_RESCHEDULED_RE = re.compile(
    r"^(?:(?:好的|好|嗯|哦|那|这个|这件事|我|我们|请|麻烦|想|要)[，,\s]*)*"
    r"(?:(?:把|将)\s*[^，。！？!?,\s]{1,10}\s*)?"
    r"(?:改到|改成|改为|改期到|推迟到|延期到|延后到|换到|换个时间(?:到|为)?)"
    r"\s*[^。！？!?；;\n]+[。.!！~～\s]*$"
)
_FEEDBACK_DROPPED_RE = re.compile(
    r"^(?:(?:那|这个|这件事|我|我们|就|还是|干脆|已经|先)[，,\s]*)*"
    r"(?:不做了|不想做了|不弄了|不做啦|放弃(?:了|吧|这个)?|不用做了|算了不做了)"
    r"[吧啦了。.!！~～\s]*$"
)
_FEEDBACK_CANCELLED_RE = re.compile(
    r"^(?:(?:那|这个|这件事|我|我们|就|还是|请|麻烦|先)[，,\s]*)*"
    r"(?:取消(?:掉|了|吧|这个|这件事|它)?|不用(?:再)?提醒(?:我)?了?|"
    r"别(?:再)?提醒(?:我)?了?|不要(?:再)?提醒(?:我)?了?|别催(?:我)?了?)"
    r"[吧啦了。.!！~～\s]*$"
)
_FEEDBACK_IGNORED_RE = re.compile(
    r"^(?:(?:那|这个|这件事|这次|我|我们|就|还是|先|暂时)[，,\s]*)*"
    r"(?:忽略(?:掉|了|吧)?|无视(?:掉|了|吧)?|先不管(?:了|吧)?|暂时不管(?:了|吧)?|"
    r"不管(?:了|吧)?)"
    r"[吧啦了。.!！~～\s]*$"
)
_FEEDBACK_CUE_RE = re.compile(
    r"(?:完成|做完|搞定|弄完|写完|交完|交了|交过|提交|发出去|发过去|发了|发过|处理完|办完|解决|"
    r"取消|不用提醒|别提醒|别催|忽略|不管|放弃|不做|改到|改成|改为|改期|"
    r"推迟|延期|延后|换个时间|不对|弄错|记错|纠正|应该是|其实是|应该说)"
)
_FEEDBACK_HEDGED_UPDATE_RE = re.compile(
    r"(?:好像|可能|也许|大概|似乎|听说|据说|不确定).{0,20}"
    r"(?:应该是|其实是|改成|改为|换成|改到|标题|事项|交|做|写|发)"
)
_FEEDBACK_QUESTION_RE = re.compile(
    r"(?:[？?]|(?:吗|么|呢|没|没有)\s*[。.!！~～\s]*$|"
    r"有没有|是否|能不能|可不可以|行不行|怎么样|如何)"
)
_FEEDBACK_NON_ASSERTIVE_RE = re.compile(
    r"(?:如果|假如|假设|要是|倘若|一旦|等到|到时候|再说|的话|"
    r"听说|据说|"
    r"(?:他|她|他们|她们|别人|同事|老板|对方|人家)(?:说|讲过|提到|表示)|"
    r"好像|似乎|可能|也许|大概|估计|说不定|未必|不一定)"
)
_FEEDBACK_QUOTE_RE = re.compile(r"""[“”"「」『』]""")


def _infer_feedback_kind(text: str) -> str | None:
    value = text.strip()
    if not value or len(value) > 80:
        return None
    if _FEEDBACK_QUESTION_RE.search(value) or _FEEDBACK_QUOTE_RE.search(value):
        return None
    if _FEEDBACK_NON_ASSERTIVE_RE.search(value):
        return None

    completed = _FEEDBACK_COMPLETED_RE.match(value)
    if completed is not None and (
        completed.group("particle") or completed.group("adverb")
    ):
        return "completed"
    if _FEEDBACK_CORRECTION_RE.match(value):
        return "corrected"
    if extract_title_correction(value) is not None:
        return "corrected"
    if _FEEDBACK_RESCHEDULED_RE.match(value):
        return "rescheduled"
    if _FEEDBACK_DROPPED_RE.match(value):
        return "dropped"
    if _FEEDBACK_CANCELLED_RE.match(value):
        return "cancelled"
    if _FEEDBACK_IGNORED_RE.match(value):
        return "ignored"
    return None


def feedback_needs_confirmation(text: str) -> bool:
    """含反馈线索却未通过保守分类时，运行层应回问而不是静默写回。"""

    value = text.strip()
    return (
        bool(value)
        and len(value) <= 80
        and _infer_feedback_kind(value) is None
        and (
            bool(_FEEDBACK_CUE_RE.search(value))
            or bool(_FEEDBACK_HEDGED_UPDATE_RE.search(value))
        )
    )


_TITLE_CORRECTION_PATTERNS: tuple[tuple[re.Pattern[str], bool], ...] = (
    # 有明确字段名时优先信任字段名，避免“标题：…，时间：…”被期限解析吞掉。
    (
        re.compile(
            r"^(?:(?:嗯|哦|对了|不对|那)[，,\s]*)*"
            r"(?:(?:请|麻烦)\s*)?(?:把|将)?\s*"
            r"(?:(?:这件事|这个|它)(?:的)?)?"
            r"(?P<field>标题|名字|名称|事项|任务|待办|内容)\s*"
            r"(?:不对|错了|有误)?[，,\s]*(?:其实)?\s*"
            r"(?:应该是说|其实是说|应该说|应该是|其实是|应为|应改为|是|改成|改为|换成)"
            r"\s*(?P<title>.+?)\s*[。.!！~～\s]*$"
        ),
        True,
    ),
    (
        re.compile(
            r"^(?:(?:嗯|哦|对了|那)[，,\s]*)*"
            r"(?:不对|不是这个|不是这样|弄错了|记错了|纠正(?:一下)?|改一下)"
            r"[，,\s]*(?:不是|并非)?[^。！？!?；;\n]{0,40}?"
            r"(?:而是|应该是说|其实是说|应该是|其实是|正确的是|改成|改为|换成|是)"
            r"\s*(?P<title>.+?)\s*[。.!！~～\s]*$"
        ),
        False,
    ),
    (
        re.compile(
            r"^(?:(?:嗯|哦|对了|那)[，,\s]*)*"
            r"(?:不是|并非)[^。！？!?；;\n]{1,40}?"
            r"(?:而是|应该是说|其实是说|应该是|其实是|正确的是|改成|改为|换成|是)"
            r"\s*(?P<title>.+?)\s*[。.!！~～\s]*$"
        ),
        False,
    ),
    (
        re.compile(
            r"^(?:(?:嗯|哦|对了|那)[，,\s]*)*"
            r"(?:(?:其实|应该)是(?:说)?|应该说|正确的是|准确(?:地)?说|其实)\s*"
            r"(?P<title>.+?)\s*[。.!！~～\s]*$"
        ),
        False,
    ),
    (
        re.compile(
            r"^(?:(?:嗯|哦|对了|不对|那)[，,\s]*)*"
            r"(?:(?:请|麻烦)\s*)?(?:把|将)?\s*"
            r"(?:(?:它|这个|这件事)(?:的)?)?\s*"
            r"(?:改成|改为|换成)\s*(?P<title>.+?)\s*[。.!！~～\s]*$"
        ),
        False,
    ),
)
_TITLE_CORRECTION_VAGUE_RE = re.compile(
    r"^(?:那个|这个|这些|那些|这样|那样|它|别的|其它的?|其他的?|另一个|一样|随便|都行|"
    r"不知道|不清楚|不确定|忘了|忘记了|忘记|不记得|记不清|没想好|还没想好|"
    r"好像|可能|也许|大概|似乎|听你的|你看着办|看情况)"
)
_TITLE_CORRECTION_QUESTION_RE = re.compile(
    r"[？?]|(?:吗|么|呢)\s*$|(?:或者|还是|以及|可能|也许|大概|好像|似乎)"
)


def _normalize_title_correction(raw: str) -> str | None:
    """只接受明确的新标题；模糊指代、问句或不确定表达一律返回 None。"""
    value = raw.strip().rstrip("。.!！~～；;，, ")
    if not value or len(value) > 80:
        return None
    # “交月报，不是交周报”：保留纠偏连接词前的肯定部分。
    value = re.split(
        r"[，,；;]\s*(?:不是|并非|不要|而不是|而非)|(?:不是|并非)(?!.*(?:是|做|交|写|发|完成|搞定))",
        value,
        maxsplit=1,
    )[0].strip()
    value = re.sub(r"\s*[，,；;]\s*$", "", value)
    if not value or len(value) > 80:
        return None
    if _TITLE_CORRECTION_VAGUE_RE.match(value):
        return None
    if _TITLE_CORRECTION_QUESTION_RE.search(value) or _FEEDBACK_QUOTE_RE.search(value):
        return None
    if re.search(r"[，,；;。！!？?\n]", value):
        return None
    if value.startswith(("没", "尚未", "没有", "别", "不要")):
        return None
    # 保留主谓短语作为标题，但去掉明显的转述助词。
    value = re.sub(
        r"^(?:我|我们)(?:现在|其实|本来)?(?:应该|该|要|需要|得|会|准备|打算)?\s*",
        "",
        value,
    )
    value = re.sub(r"^(?:应该|该|要|需要|得|会)\s*", "", value).strip()
    value = re.sub(r"(?:吧|呀|啊|哦|哈)$", "", value).strip()
    if not value or _TITLE_CORRECTION_VAGUE_RE.match(value):
        return None
    return value[:160]


def extract_title_correction(text: str) -> str | None:
    """从自然语言纠正里提取明确的新标题；只读、不写任何状态。

    单独的改期（“改到明天下午三点”）会得到 None，由期限解析路径处理。
    无法确定是否在改标题时返回 None，运行层据此回问确认。
    """
    value = text.strip()
    if not value or len(value) > 120:
        return None
    if _FEEDBACK_QUESTION_RE.search(value) or _FEEDBACK_QUOTE_RE.search(value):
        return None
    for pattern, explicit_field in _TITLE_CORRECTION_PATTERNS:
        match = pattern.match(value)
        if match is not None:
            candidate = _normalize_title_correction(match.group("title"))
            if candidate is None:
                return None
            if not explicit_field and _title_correction_is_time_only(text):
                return None
            return candidate
    return None


def _title_correction_is_time_only(text: str) -> bool:
    remainder = re.sub(
        r"^(?:(?:嗯|哦|对了|不对|那)[，,\s]*)*"
        r"(?:(?:请|麻烦)\s*)?(?:把|将)?\s*"
        r"(?:时间|期限|日期|截止(?:时间|日期)?)?\s*"
        r"(?:应该是说|其实是说|应该说|应该是|其实是|改为|改成|改到|换到|是)\s*",
        "",
        text.strip(),
    )
    return bool(
        re.match(
            r"^(?:在|于)?"
            + _DAY_WORD
            + r"|^\d{1,2}[:：]\d{2}|^\d{1,2}点|^周[一二三四五六日天]|^下?周|^这个?月|^月底",
            remainder,
        )
    )


def title_correction_needs_confirmation(text: str) -> bool:
    """像是在纠正标题但无法明确解析时，提示运行层回问而不写回。"""
    value = text.strip()
    if not value or len(value) > 120:
        return False
    if extract_title_correction(value) is not None:
        return False
    if _title_correction_is_time_only(value):
        return False
    return any(pattern.match(value) is not None for pattern, _ in _TITLE_CORRECTION_PATTERNS)


def infer_feedback_kind(text: str) -> str | None:
    """公开的确定性反馈分类入口，供运行层识别用户的自然回复。"""
    return _infer_feedback_kind(text)


class OpenLoopService:
    """持久化 open loop，并按时间推进 wait / act / record 决策。"""

    def __init__(
        self,
        store: Any,
        *,
        scope: str = "default",
        notifier: Notifier | None = None,
        policy: PermissionPolicy | None = None,
        now: Callable[[], Any] | str | datetime | None = None,
    ) -> None:
        self.store = store
        self.scope = scope
        self.notifier = notifier if notifier is not None else FileNotifier(CONFIG.proactive.notify_path)
        self.policy = policy if policy is not None else policy_from_config(CONFIG.proactive)
        if callable(now):
            self._now_source: Callable[[], Any] = now
        else:
            fixed_now = now
            self._now_source = lambda: fixed_now
        self.procedures = ProcedureService(
            store, scope=scope, now=lambda: self._clock()
        )

    # ------------------------------------------------------------------ setup

    @staticmethod
    def _cfg() -> Any:
        return CONFIG.memory.open_loops

    def _tz(self) -> ZoneInfo:
        name = self._cfg().timezone
        try:
            return ZoneInfo(name)
        except ZoneInfoNotFoundError as exc:
            raise ValueError(f"未知时区：{name}") from exc

    def _now_dt(self, value: Any = _UNSET) -> datetime:
        raw = self._now_source() if value is _UNSET else value
        if callable(raw):
            raw = raw()
        if isinstance(raw, datetime):
            parsed = raw
        elif isinstance(raw, date):
            parsed = datetime.combine(raw, time.min)
        else:
            text = str(raw).strip()
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=self._tz())
        return parsed.astimezone(timezone.utc)

    def _clock(self) -> str:
        return _iso(self._now_dt())

    def _normalize_due(self, value: Any) -> str | None:
        if value is None or value == "":
            return None
        if isinstance(value, datetime):
            parsed = value
        elif isinstance(value, date):
            parsed = datetime.combine(value, time(18, 0))
        else:
            text = str(value).strip()
            if not text:
                return None
            if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
                parsed = datetime.combine(date.fromisoformat(text), time(18, 0))
            else:
                parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=self._tz())
        return _iso(parsed.astimezone(timezone.utc))

    def _allowed_sensitivity(self, sensitivity: str) -> bool:
        return sensitivity in set(self._cfg().allowed_sensitivities)

    # ------------------------------------------------------------------ reads

    def get_candidate(self, candidate_id: str, *, scope: str | None = None) -> OpenLoopCandidate | None:
        scope = self.scope if scope is None else scope
        with self.store.transaction(immediate=True) as conn:
            row = conn.execute(
                "SELECT * FROM open_loop_candidates WHERE id = ? AND scope = ?",
                (candidate_id, scope),
            ).fetchone()
        return _dataclass_from_row(OpenLoopCandidate, row) if row is not None else None

    def list_candidates(
        self,
        *,
        episode_id: str | None = None,
        status: str | None = None,
        scope: str | None = None,
    ) -> list[OpenLoopCandidate]:
        scope = self.scope if scope is None else scope
        sql = "SELECT * FROM open_loop_candidates WHERE scope = ?"
        params: list[Any] = [scope]
        if episode_id is not None:
            sql += " AND episode_id = ?"
            params.append(episode_id)
        if status is not None:
            sql += " AND status = ?"
            params.append(status)
        sql += " ORDER BY created_at ASC, id ASC"
        with self.store.transaction() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [_dataclass_from_row(OpenLoopCandidate, row) for row in rows]

    def get_loop(self, loop_id: str, *, scope: str | None = None) -> OpenLoop | None:
        scope = self.scope if scope is None else scope
        with self.store.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM open_loops WHERE id = ? AND scope = ?", (loop_id, scope)
            ).fetchone()
        return _dataclass_from_row(OpenLoop, row) if row is not None else None

    @staticmethod
    def _bind_feedback(
        conn: Any,
        *,
        scope: str,
        loop_id: str,
        action_id: str | None,
        now_s: str,
    ) -> None:
        """持久化当前对话对象；最早可在第一次提醒发出前就绑定确认的 loop。"""

        conn.execute(
            """INSERT INTO open_loop_feedback_bindings
               (scope, loop_id, action_id, updated_at) VALUES (?, ?, ?, ?)
               ON CONFLICT(scope) DO UPDATE SET
                   loop_id = excluded.loop_id,
                   action_id = excluded.action_id,
                   updated_at = excluded.updated_at""",
            (scope, loop_id, action_id, now_s),
        )

    @staticmethod
    def _clear_feedback_binding(conn: Any, *, scope: str, loop_id: str) -> None:
        conn.execute(
            "DELETE FROM open_loop_feedback_bindings WHERE scope = ? AND loop_id = ?",
            (scope, loop_id),
        )

    def resolve_feedback_target(self, *, now: Any = _UNSET) -> OpenLoopFeedbackTarget:
        """恢复自然语言反馈目标：持久绑定优先，其次最近的 delivered 动作。

        最后一个可用目标也没有时：仅有一个 active loop 就选它（支持提醒前完成），
        多个 active loop 则返回候选列表让运行层回问，绝不静默猜一个关闭。
        """

        now_dt = self._now_dt(now)
        cutoff_s = _iso(
            now_dt - timedelta(hours=self._cfg().feedback_target_hours)
        )
        with self.store.transaction() as conn:
            active_rows = conn.execute(
                """SELECT id FROM open_loops
                   WHERE scope = ? AND status = 'active'
                   ORDER BY created_at ASC, id ASC""",
                (self.scope,),
            ).fetchall()
            active_ids = {row["id"] for row in active_rows}
            if not active_ids:
                return OpenLoopFeedbackTarget()

            binding = conn.execute(
                "SELECT * FROM open_loop_feedback_bindings WHERE scope = ?",
                (self.scope,),
            ).fetchone()
            if binding is not None and binding["loop_id"] in active_ids:
                bound_loop_id = binding["loop_id"]
                bound_action_id = binding["action_id"]
                if bound_action_id is None:
                    # 显式确认、改期或暂缓后，绑定指向用户最近正在讨论的事项。
                    # 即使同时存在其它 active loop，也不应退回到别的 loop 的旧动作。
                    return OpenLoopFeedbackTarget(loop_id=bound_loop_id)
                action = conn.execute(
                    """SELECT id FROM open_loop_actions
                       WHERE id = ? AND scope = ? AND loop_id = ?
                         AND status = 'delivered'
                         AND delivered_at IS NOT NULL AND delivered_at >= ?""",
                    (bound_action_id, self.scope, bound_loop_id, cutoff_s),
                ).fetchone()
                if action is not None:
                    return OpenLoopFeedbackTarget(
                        loop_id=bound_loop_id, action_id=action["id"]
                    )

            latest = conn.execute(
                """SELECT a.id AS action_id, a.loop_id AS loop_id
                   FROM open_loop_actions AS a
                   JOIN open_loops AS l ON l.id = a.loop_id
                   WHERE a.scope = ? AND a.status = 'delivered'
                     AND a.delivered_at IS NOT NULL AND a.delivered_at >= ?
                     AND l.scope = ? AND l.status = 'active'
                   ORDER BY a.delivered_at DESC, a.created_at DESC, a.rowid DESC
                   LIMIT 1""",
                (self.scope, cutoff_s, self.scope),
            ).fetchone()
            if latest is not None:
                return OpenLoopFeedbackTarget(
                    loop_id=latest["loop_id"], action_id=latest["action_id"]
                )

            if len(active_ids) == 1:
                return OpenLoopFeedbackTarget(loop_id=active_rows[0]["id"])
            return OpenLoopFeedbackTarget(
                ambiguous_loop_ids=tuple(row["id"] for row in active_rows)
            )

    def list_loops(
        self, *, status: str | None = None, scope: str | None = None
    ) -> list[OpenLoop]:
        scope = self.scope if scope is None else scope
        sql = "SELECT * FROM open_loops WHERE scope = ?"
        params: list[Any] = [scope]
        if status is not None:
            sql += " AND status = ?"
            params.append(status)
        sql += (
            " ORDER BY CASE WHEN due_at IS NULL THEN 1 ELSE 0 END, due_at ASC, "
            "created_at ASC, id ASC"
        )
        with self.store.transaction() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [_dataclass_from_row(OpenLoop, row) for row in rows]

    def _get_action(self, action_id: str, scope: str) -> OpenLoopAction | None:
        with self.store.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM open_loop_actions WHERE id = ? AND scope = ?",
                (action_id, scope),
            ).fetchone()
        return _dataclass_from_row(OpenLoopAction, row) if row is not None else None

    def get_action(self, action_id: str, *, scope: str | None = None) -> OpenLoopAction | None:
        """按 id 读取一次主动动作（含待审批、失败、拒绝等历史状态）。"""
        action = self._get_action(action_id, self.scope if scope is None else scope)
        return self._with_procedure_use(action) if action is not None else None

    def _with_procedure_use(self, action: OpenLoopAction) -> OpenLoopAction:
        with self.store.transaction() as conn:
            row = conn.execute(
                """SELECT id FROM open_loop_procedure_uses
                   WHERE action_id = ? ORDER BY created_at ASC, rowid ASC LIMIT 1""",
                (action.id,),
            ).fetchone()
        return replace(action, procedure_use_id=row["id"] if row is not None else None)

    def get_procedure_use(
        self, use_id: str, *, scope: str | None = None
    ) -> OpenLoopProcedureUse | None:
        """按 id 读取 procedure 的一次复用记录。"""
        scope = self.scope if scope is None else scope
        with self.store.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM open_loop_procedure_uses WHERE id = ? AND scope = ?",
                (use_id, scope),
            ).fetchone()
        return _dataclass_from_row(OpenLoopProcedureUse, row) if row is not None else None

    def _list_table(
        self,
        cls: type[Any],
        table: str,
        where: str,
        params: Iterable[Any],
        *,
        order: str = "created_at ASC, rowid ASC",
    ) -> list[Any]:
        with self.store.transaction() as conn:
            rows = conn.execute(
                f"SELECT * FROM {table} WHERE {where} ORDER BY {order}", tuple(params)
            ).fetchall()
        return [_dataclass_from_row(cls, row) for row in rows]

    def list_decisions(self, loop_id: str, *, scope: str | None = None) -> list[OpenLoopDecision]:
        scope = self.scope if scope is None else scope
        return self._list_table(
            OpenLoopDecision,
            "open_loop_decisions",
            "loop_id = ? AND scope = ?",
            (loop_id, scope),
            order="decided_at ASC, rowid ASC",
        )

    def list_actions(
        self, loop_id: str | None = None, *, scope: str | None = None
    ) -> list[OpenLoopAction]:
        """按 loop 查询动作；省略 loop_id 时返回当前 scope 的全部动作。"""
        scope = self.scope if scope is None else scope
        if loop_id is None:
            actions = self._list_table(
                OpenLoopAction,
                "open_loop_actions",
                "scope = ?",
                (scope,),
            )
        else:
            actions = self._list_table(
                OpenLoopAction,
                "open_loop_actions",
                "loop_id = ? AND scope = ?",
                (loop_id, scope),
            )
        return [self._with_procedure_use(action) for action in actions]

    def list_outcomes(self, loop_id: str, *, scope: str | None = None) -> list[OpenLoopOutcome]:
        scope = self.scope if scope is None else scope
        return self._list_table(
            OpenLoopOutcome,
            "open_loop_outcomes",
            "loop_id = ? AND scope = ?",
            (loop_id, scope),
        )

    def get_procedure_use_for_action(
        self, action_id: str, *, scope: str | None = None
    ) -> OpenLoopProcedureUse | None:
        scope = self.scope if scope is None else scope
        uses = self._list_table(
            OpenLoopProcedureUse,
            "open_loop_procedure_uses",
            "action_id = ? AND scope = ?",
            (action_id, scope),
        )
        return uses[0] if uses else None

    def list_procedure_uses(
        self, procedure_id: str | None = None, *, scope: str | None = None
    ) -> list[OpenLoopProcedureUse]:
        scope = self.scope if scope is None else scope
        if procedure_id is None:
            return self._list_table(
                OpenLoopProcedureUse,
                "open_loop_procedure_uses",
                "scope = ?",
                (scope,),
            )
        return self._list_table(
            OpenLoopProcedureUse,
            "open_loop_procedure_uses",
            "procedure_id = ? AND scope = ?",
            (procedure_id, scope),
        )

    def history(self, loop_id: str, *, scope: str | None = None) -> dict[str, Any]:
        """回看一个 loop 的每次判断依据、动作、反馈与 procedure 使用。"""
        loop = self.get_loop(loop_id, scope=scope)
        if loop is None:
            raise ValueError(f"open loop 不存在或不在当前 scope：{loop_id}")
        uses = self.list_procedure_uses(scope=scope)
        return {
            "loop": loop,
            "candidate": self.get_candidate(loop.candidate_id, scope=scope),
            "decisions": self.list_decisions(loop_id, scope=scope),
            "actions": self.list_actions(loop_id, scope=scope),
            "outcomes": self.list_outcomes(loop_id, scope=scope),
            "procedure_uses": [use for use in uses if use.loop_id == loop_id],
            "pending_procedure": (
                self._procedure(loop.pending_procedure_id, scope=scope)
                if loop.pending_procedure_id
                else None
            ),
        }

    # ------------------------------------------------------- candidate stage

    def extract_candidates(
        self, episode_id: str | None = None, *, now: Any = _UNSET
    ) -> list[OpenLoopCandidate]:
        """规则抽取候选承诺；不直接创建 loop，不发送任何消息。"""
        cfg = self._cfg()
        if not cfg.enabled:
            return []
        now_dt = self._now_dt(now)
        now_s = _iso(now_dt)
        tz = self._tz()
        sql = (
            "SELECT m.* FROM episode_messages m "
            "JOIN episodes e ON e.id = m.episode_id "
            "WHERE e.scope = ? AND m.role = 'user' "
        )
        params: list[Any] = [self.scope]
        if episode_id is not None:
            sql += "AND m.episode_id = ? "
            params.append(episode_id)
        sql += "ORDER BY m.occurred_at ASC, m.seq ASC"
        created: list[str] = []
        with self.store.transaction() as conn:
            messages = conn.execute(sql, params).fetchall()
            for message in messages:
                if not self._allowed_sensitivity(message["sensitivity"] or "normal"):
                    continue
                content = message["content"] or ""
                reference = _parse_stored(message["occurred_at"] or message["recorded_at"])
                for sentence_match in _SENTENCE_RE.finditer(content):
                    quote = sentence_match.group(0).strip()
                    if not quote:
                        continue
                    matched = [name for name, pattern in _COMMIT_PATTERNS if pattern.search(quote)]
                    if not matched:
                        continue
                    due_at, due_basis = parse_due_text(quote, reference, tz)
                    candidate_id = _new_id("olc")
                    cursor = conn.execute(
                        """INSERT OR IGNORE INTO open_loop_candidates
                           (id, scope, episode_id, message_id, quote, title, due_at,
                            due_basis, basis, confidence, status, sensitivity,
                            created_at, updated_at, meta)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'user_statement', ?, 'candidate',
                                   ?, ?, ?, ?)""",
                        (
                            candidate_id,
                            self.scope,
                            message["episode_id"],
                            message["message_id"],
                            quote,
                            _clean_title(quote),
                            due_at,
                            due_basis,
                            0.9 if matched != ["i_will_do"] else 0.75,
                            message["sensitivity"] or "normal",
                            now_s,
                            now_s,
                            json.dumps(
                                {
                                    "extractor": "rules_v1",
                                    "patterns": matched,
                                    "reference_at": _iso(reference),
                                },
                                ensure_ascii=False,
                            ),
                        ),
                    )
                    if cursor.rowcount:
                        created.append(candidate_id)
                    else:
                        existing = conn.execute(
                            """SELECT id FROM open_loop_candidates
                               WHERE message_id = ? AND quote = ?""",
                            (message["message_id"], quote),
                        ).fetchone()
                        if existing is not None:
                            created.append(existing["id"])
        seen: set[str] = set()
        result: list[OpenLoopCandidate] = []
        for candidate_id in created:
            if candidate_id in seen:
                continue
            seen.add(candidate_id)
            candidate = self.get_candidate(candidate_id)
            if candidate is not None:
                result.append(candidate)
        return result

    def reject_candidate(
        self, candidate_id: str, *, reason: str = "user_rejected", now: Any = _UNSET
    ) -> OpenLoopCandidate:
        now_s = _iso(self._now_dt(now))
        with self.store.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM open_loop_candidates WHERE id = ? AND scope = ?",
                (candidate_id, self.scope),
            ).fetchone()
            if row is None:
                raise ValueError(f"open loop 候选不存在或不在当前 scope：{candidate_id}")
            if row["status"] == LOOP_CANDIDATE_REJECTED:
                pass
            elif row["status"] == LOOP_CANDIDATE_CONFIRMED:
                raise ValueError("已确认的候选不能拒绝；请取消对应 open loop")
            else:
                conn.execute(
                    """UPDATE open_loop_candidates
                       SET status = 'rejected', reason = ?, updated_at = ? WHERE id = ?""",
                    (reason, now_s, candidate_id),
                )
        candidate = self.get_candidate(candidate_id)
        assert candidate is not None
        return candidate

    def confirm_candidate(
        self,
        candidate_id: str,
        *,
        due_at: Any = _UNSET,
        title: str | None = None,
        action_kind: str | None = None,
        now: Any = _UNSET,
    ) -> OpenLoop:
        """用户确认后，候选才成为持久化 active loop。"""
        now_s = _iso(self._now_dt(now))
        cfg = self._cfg()
        kind = action_kind or cfg.default_action_kind
        if kind not in ACTION_KINDS or kind not in cfg.allowed_action_kinds:
            raise ValueError(f"不支持的主动动作类型：{kind}")
        with self.store.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM open_loop_candidates WHERE id = ? AND scope = ?",
                (candidate_id, self.scope),
            ).fetchone()
            if row is None:
                raise ValueError(f"open loop 候选不存在或不在当前 scope：{candidate_id}")
            if row["status"] == LOOP_CANDIDATE_CONFIRMED and row["loop_id"]:
                existing_id = row["loop_id"]
            else:
                if row["status"] != LOOP_CANDIDATE:
                    raise ValueError("已拒绝的候选不能再确认")
                if not self._allowed_sensitivity(row["sensitivity"] or "normal"):
                    raise ValueError("该候选的敏感级不允许进入主动循环")
                resolved_due = (
                    row["due_at"]
                    if due_at is _UNSET
                    else self._normalize_due(due_at)
                )
                if resolved_due is not None and _parse_stored(resolved_due) <= self._now_dt(now):
                    raise ValueError("确认的 open loop 期限必须晚于当前时间；请显式改期")
                resolved_title = (title or row["title"]).strip()[:160]
                if not resolved_title:
                    raise ValueError("open loop 标题不能为空")
                existing_id = _new_id("loop")
                conn.execute(
                    """INSERT INTO open_loops
                       (id, scope, candidate_id, episode_id, message_id, quote, title,
                        due_at, due_basis, action_kind, status, status_reason,
                        created_at, updated_at, meta)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', NULL, ?, ?, ?)""",
                    (
                        existing_id,
                        self.scope,
                        candidate_id,
                        row["episode_id"],
                        row["message_id"],
                        row["quote"],
                        resolved_title,
                        resolved_due,
                        (
                            "user_confirmed"
                            if due_at is not _UNSET and resolved_due != row["due_at"]
                            else str(row["due_basis"] or "user_confirmed")
                        ),
                        kind,
                        now_s,
                        now_s,
                        json.dumps(
                            {
                                "sensitivity": row["sensitivity"] or "normal",
                                "source_basis": row["basis"],
                                "confirmed_at": now_s,
                                "due_overridden": (
                                    due_at is not _UNSET
                                    and self._normalize_due(due_at) != row["due_at"]
                                ),
                            },
                            ensure_ascii=False,
                        ),
                    ),
                )
                conn.execute(
                    """UPDATE open_loop_candidates
                       SET status = 'confirmed', loop_id = ?, reason = 'user_confirmed',
                           updated_at = ? WHERE id = ?""",
                    (existing_id, now_s, candidate_id),
                )
            active_loop = conn.execute(
                "SELECT id FROM open_loops WHERE id = ? AND scope = ? AND status = 'active'",
                (existing_id, self.scope),
            ).fetchone()
            if active_loop is not None:
                # 重复确认同一 active loop 也把它重新设为当前对话对象。
                self._bind_feedback(
                    conn,
                    scope=self.scope,
                    loop_id=existing_id,
                    action_id=None,
                    now_s=now_s,
                )
        loop = self.get_loop(existing_id)
        assert loop is not None
        return loop

    # ------------------------------------------------------- policy/strategy

    def _active_procedure(
        self, conn: Any
    ) -> tuple[Any | None, dict[str, Any], dict[str, Any]]:
        if not CONFIG.memory.procedures.enabled:
            return None, {}, {}
        rows = conn.execute(
            """SELECT * FROM procedures
               WHERE scope = ? AND status = ?
               ORDER BY updated_at DESC, id DESC""",
            (self.scope, PROCEDURE_ACTIVE),
        ).fetchall()
        for row in rows:
            meta = _json_load(row["meta"])
            if meta.get("kind") == PROCEDURE_KIND and isinstance(meta.get("policy"), Mapping):
                return row, dict(meta["policy"]), meta
        return None, {}, {}

    def _strategy(
        self, overrides: Mapping[str, Any], *, fallback_action_kind: str | None = None
    ) -> dict[str, Any]:
        cfg = self._cfg()
        fallback_kind = fallback_action_kind or cfg.default_action_kind
        if fallback_kind not in cfg.allowed_action_kinds:
            fallback_kind = cfg.default_action_kind

        def bounded_int(key: str, default: int, low: int, high: int) -> int:
            raw = overrides.get(key, default)
            try:
                value = int(raw)
            except (TypeError, ValueError):
                return default
            return max(low, min(high, value))

        kind = overrides.get("action_kind", fallback_kind)
        if kind not in ACTION_KINDS or kind not in cfg.allowed_action_kinds:
            kind = fallback_kind
        return {
            "action_kind": kind,
            "lead_minutes": bounded_int("lead_minutes", cfg.lead_minutes, 0, 1440),
            "no_due_check_minutes": bounded_int(
                "no_due_check_minutes", cfg.no_due_check_minutes, 1, 1440
            ),
            "min_interval_minutes": bounded_int(
                "min_interval_minutes", cfg.min_interval_minutes, 15, 1440
            ),
            "ignore_backoff_hours": bounded_int(
                "ignore_backoff_hours", cfg.ignore_backoff_hours, 1, 168
            ),
            "max_actions_per_loop": bounded_int(
                "max_actions_per_loop", cfg.max_actions_per_loop, 1, cfg.max_actions_per_loop
            ),
        }

    def _quiet_until(self, now_dt: datetime, cfg: Any) -> str | None:
        tz = self._tz()
        local = now_dt.astimezone(tz)
        start_h, start_m = (int(x) for x in cfg.quiet_start.split(":"))
        end_h, end_m = (int(x) for x in cfg.quiet_end.split(":"))
        start_time = time(start_h, start_m)
        end_time = time(end_h, end_m)
        if start_time == end_time:
            return None
        start_dt = datetime.combine(local.date(), start_time, tzinfo=tz)
        end_dt = datetime.combine(local.date(), end_time, tzinfo=tz)
        if start_time < end_time:
            if start_dt <= local < end_dt:
                return _iso(end_dt)
            return None
        if local >= start_dt:
            return _iso(datetime.combine(local.date() + timedelta(days=1), end_time, tzinfo=tz))
        if local < end_dt:
            return _iso(end_dt)
        return None

    @staticmethod
    def _next_local_midnight(now_dt: datetime, tz: ZoneInfo) -> str:
        local = now_dt.astimezone(tz)
        next_day = local.date() + timedelta(days=1)
        return _iso(datetime.combine(next_day, time.min, tzinfo=tz))

    def _content(self, loop_row: Any, kind: str) -> str:
        title = str(loop_row["title"])
        due_suffix = ""
        if loop_row["due_at"]:
            local_due = _parse_stored(loop_row["due_at"]).astimezone(self._tz())
            due_suffix = local_due.strftime("（约定 %Y-%m-%d %H:%M）")
        if kind == "reminder":
            return f"提醒：{title}{due_suffix}。完成后回我一声；需要改期也可以直接说。"
        if kind == "question":
            return f"想轻轻问一下：「{title}」现在进展怎么样？{due_suffix}需要改期或先放下也可以。"
        return (
            f"【跟进草稿 · 待你确认】关于「{title}」{due_suffix}，"
            "可以这样回复：我先确认一下目前进度和下一步安排，有变化及时同步。"
            "这只是草稿，是否发送由你决定；发出也不代表事情已完成。"
        )

    @staticmethod
    def _insert_decision(
        conn: Any,
        *,
        scope: str,
        loop_id: str,
        now_s: str,
        decision: str,
        reason: str,
        detail: str = "",
        next_check_at: str | None = None,
        action_id: str | None = None,
        procedure_id: str | None = None,
        meta: Mapping[str, Any] | None = None,
    ) -> str:
        decision_id = _new_id("old")
        conn.execute(
            """INSERT INTO open_loop_decisions
               (id, scope, loop_id, decided_at, decision, reason, detail,
                next_check_at, action_id, procedure_id, meta)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                decision_id,
                scope,
                loop_id,
                now_s,
                decision,
                reason,
                detail,
                next_check_at,
                action_id,
                procedure_id,
                json.dumps(dict(meta or {}), ensure_ascii=False),
            ),
        )
        conn.execute(
            "UPDATE open_loops SET last_decision_at = ?, updated_at = ? WHERE id = ?",
            (now_s, now_s, loop_id),
        )
        return decision_id

    # ------------------------------------------------------------------ tick

    def tick(self, *, now: Any = _UNSET) -> list[OpenLoopDecision]:
        """推进一步：对每个 active loop 记录 wait / act / record 及理由。"""
        cfg = self._cfg()
        if not cfg.enabled:
            return []
        now_dt = self._now_dt(now)
        now_s = _iso(now_dt)
        tz = self._tz()
        local_today = now_dt.astimezone(tz).date()
        decision_ids: list[str] = []
        with self.store.transaction() as conn:
            proc_row, overrides, _ = self._active_procedure(conn)
            proc_id = proc_row["id"] if proc_row is not None else None
            strategy = self._strategy(overrides)
            loops = conn.execute(
                """SELECT * FROM open_loops WHERE scope = ? AND status = 'active'
                   ORDER BY CASE WHEN due_at IS NULL THEN 1 ELSE 0 END,
                            due_at ASC, created_at ASC, id ASC""",
                (self.scope,),
            ).fetchall()
            daily_count = self._daily_action_count(conn, self.scope, tz, local_today)
            actions_this_tick = 0
            for loop in loops:
                loop_id = loop["id"]
                default_meta = {
                    "procedure_id": proc_id,
                    "action_kind": strategy["action_kind"],
                }

                def add(
                    decision: str,
                    reason: str,
                    detail: str = "",
                    next_check_at: str | None = None,
                    meta: Mapping[str, Any] | None = None,
                    action_id: str | None = None,
                ) -> str | None:
                    merged = dict(default_meta)
                    if meta:
                        merged.update(meta)
                    if decision != DECISION_ACT:
                        previous = conn.execute(
                            """SELECT decision, reason, next_check_at, action_id, procedure_id
                               FROM open_loop_decisions
                               WHERE loop_id = ? AND scope = ?
                               ORDER BY decided_at DESC, rowid DESC LIMIT 1""",
                            (loop_id, self.scope),
                        ).fetchone()
                        if previous is not None and (
                            previous["decision"],
                            previous["reason"],
                            previous["next_check_at"],
                            previous["action_id"],
                            previous["procedure_id"],
                        ) == (
                            decision,
                            reason,
                            next_check_at,
                            action_id,
                            proc_id,
                        ):
                            # 每 30 秒 tick 不应堆叠相同的等待/记录；只有状态、
                            # 原因、下次检查时间、目标动作或生效 procedure 变了才记。
                            return None
                    did = self._insert_decision(
                        conn,
                        scope=self.scope,
                        loop_id=loop_id,
                        now_s=now_s,
                        decision=decision,
                        reason=reason,
                        detail=detail,
                        next_check_at=next_check_at,
                        action_id=action_id,
                        procedure_id=proc_id,
                        meta=merged,
                    )
                    decision_ids.append(did)
                    return did

                loop_kind = loop["action_kind"] or cfg.default_action_kind
                loop_strategy = self._strategy(
                    overrides if proc_id else {}, fallback_action_kind=loop_kind
                )
                # 待审批动作本身就是去重屏障，不重复生成。
                pending = conn.execute(
                    """SELECT id FROM open_loop_actions
                       WHERE loop_id = ? AND status = 'pending_approval'
                       ORDER BY created_at DESC LIMIT 1""",
                    (loop_id,),
                ).fetchone()
                if pending is not None:
                    add(
                        DECISION_RECORD,
                        "pending_approval",
                        "已有等待用户审批的动作；不重复生成，也不视为已发出。",
                        meta={"pending_action_id": pending["id"]},
                        action_id=pending["id"],
                    )
                    continue

                if loop["snooze_until"]:
                    snooze_until = _parse_stored(loop["snooze_until"])
                    if snooze_until > now_dt:
                        add(
                            DECISION_WAIT,
                            "snoozed",
                            "用户刚反馈过忽略或暂缓，尊重退避窗口。",
                            _iso(snooze_until),
                        )
                        continue

                action_count = int(
                    conn.execute(
                        "SELECT COUNT(*) AS n FROM open_loop_actions WHERE loop_id = ?",
                        (loop_id,),
                    ).fetchone()["n"]
                )
                if action_count >= loop_strategy["max_actions_per_loop"]:
                    add(
                        DECISION_RECORD,
                        "loop_action_limit",
                        f"该事项已尝试 {action_count} 次动作，达到单事项上限；转为记录，不继续催促。",
                    )
                    continue

                if loop["last_action_at"]:
                    last_action = _parse_stored(loop["last_action_at"])
                    interval = timedelta(minutes=loop_strategy["min_interval_minutes"])
                    if now_dt - last_action < interval:
                        add(
                            DECISION_WAIT,
                            "min_interval",
                            "距上次动作不足最小间隔，避免短时间重复打扰。",
                            _iso(last_action + interval),
                        )
                        continue

                in_flight = conn.execute(
                    """SELECT a.id AS action_id
                       FROM open_loop_outbox o
                       JOIN open_loop_actions a ON a.id = o.action_id
                       WHERE a.loop_id = ? AND a.scope = ?
                         AND o.status IN ('pending', 'delivering')
                       ORDER BY o.created_at ASC LIMIT 1""",
                    (loop_id, self.scope),
                ).fetchone()
                if in_flight is not None:
                    add(
                        DECISION_RECORD,
                        "delivery_pending",
                        "已有动作在待投递队列中；不重复生成，也不视为已送达。",
                        action_id=in_flight["action_id"],
                    )
                    continue

                if loop["due_at"]:
                    due_dt = _parse_stored(loop["due_at"])
                    action_at = due_dt - timedelta(minutes=loop_strategy["lead_minutes"])
                    if now_dt < action_at:
                        minutes = max(1, int((action_at - now_dt).total_seconds() // 60))
                        add(
                            DECISION_WAIT,
                            "before_due",
                            f"尚未进入行动窗口；距期限依据为「{loop['due_basis'] or 'user_confirmed'}」，"
                            f"提前 {loop_strategy['lead_minutes']} 分钟，约 {minutes} 分钟后可行动。",
                            _iso(action_at),
                        )
                        continue
                    timing_reason = "due_window"
                    timing_detail = (
                        f"到达期限/提前量窗口（期限 {_iso(due_dt)}，提前 "
                        f"{loop_strategy['lead_minutes']} 分钟）。"
                    )
                else:
                    check_at = _parse_stored(loop["created_at"]) + timedelta(
                        minutes=loop_strategy["no_due_check_minutes"]
                    )
                    if now_dt < check_at:
                        add(
                            DECISION_WAIT,
                            "no_due_check_later",
                            f"无明确期限；确认后等待 {loop_strategy['no_due_check_minutes']} 分钟再询问进展。",
                            _iso(check_at),
                        )
                        continue
                    timing_reason = "no_due_check"
                    timing_detail = (
                        f"无明确期限，已过确认后的 {loop_strategy['no_due_check_minutes']} 分钟观察窗。"
                    )

                quiet_until = self._quiet_until(now_dt, cfg)
                if quiet_until is not None:
                    add(
                        DECISION_WAIT,
                        "quiet_hours",
                        f"当前处于静默时段 {cfg.quiet_start}–{cfg.quiet_end}；顺延到静默结束。",
                        quiet_until,
                    )
                    continue

                if actions_this_tick >= cfg.max_actions_per_tick:
                    add(
                        DECISION_WAIT,
                        "tick_action_limit",
                        f"本轮主动动作已达上限 {cfg.max_actions_per_tick}；留待下一轮判断。",
                    )
                    continue
                if daily_count >= cfg.max_actions_per_day:
                    add(
                        DECISION_WAIT,
                        "daily_action_limit",
                        f"今日主动动作已达上限 {cfg.max_actions_per_day}；次日再判断。",
                        self._next_local_midnight(now_dt, tz),
                    )
                    continue

                kind = loop_strategy["action_kind"]
                content = self._content(loop, kind)
                auth = self.policy.decide(
                    POLICY_TOOL,
                    {
                        "loop_id": loop_id,
                        "kind": kind,
                        "content": content,
                        "scope": self.scope,
                    },
                )
                if auth.action == PolicyAction.DENY:
                    add(
                        DECISION_RECORD,
                        "policy_denied",
                        f"{timing_detail} 权限策略拒绝主动动作：{auth.reason}",
                        meta={"timing_reason": timing_reason, "policy": "deny"},
                    )
                    continue

                action_id = _new_id("ola")
                if auth.action == PolicyAction.ASK:
                    did = add(
                        DECISION_ACT,
                        "approval_required",
                        f"{timing_detail} 权限策略要求先审批：{auth.reason}",
                        meta={"timing_reason": timing_reason, "policy": "ask"},
                        action_id=action_id,
                    )
                    assert did is not None
                    conn.execute(
                        """INSERT INTO open_loop_actions
                           (id, scope, loop_id, decision_id, procedure_id, kind, content,
                            status, dedupe_key, created_at, updated_at, meta)
                           VALUES (?, ?, ?, ?, ?, ?, ?, 'pending_approval', ?, ?, ?, ?)""",
                        (
                            action_id,
                            self.scope,
                            loop_id,
                            did,
                            proc_id,
                            kind,
                            content,
                            f"{loop_id}:{kind}:{now_s}:{action_id}",
                            now_s,
                            now_s,
                            json.dumps(
                                {
                                    "policy_action": auth.action.value,
                                    "policy_reason": auth.reason,
                                    "authorization_reason": auth.reason,
                                    "timing_detail": timing_detail,
                                    "approval_required": True,
                                },
                                ensure_ascii=False,
                            ),
                        ),
                    )
                    self._insert_procedure_use(conn, loop_id, action_id, proc_id, now_s)
                    actions_this_tick += 1
                    daily_count += 1
                    continue

                # ALLOW：事务内只记录动作和 outbox；通知由运行层提交后投递。
                did = add(
                    DECISION_ACT,
                    timing_reason,
                    timing_detail,
                    meta={"timing_reason": timing_reason, "policy": "allow"},
                    action_id=action_id,
                )
                assert did is not None
                conn.execute(
                    """INSERT INTO open_loop_actions
                       (id, scope, loop_id, decision_id, procedure_id, kind, content,
                        status, dedupe_key, created_at, updated_at, meta)
                       VALUES (?, ?, ?, ?, ?, ?, ?, 'sending', ?, ?, ?, ?)""",
                    (
                        action_id,
                        self.scope,
                        loop_id,
                        did,
                        proc_id,
                        kind,
                        content,
                        f"{loop_id}:{kind}:{now_s}:{action_id}",
                        now_s,
                        now_s,
                        json.dumps(
                                {
                                    "policy_action": auth.action.value,
                                    "policy_reason": auth.reason,
                                    "authorization_reason": auth.reason,
                                    "timing_detail": timing_detail,
                                    "approval_required": False,
                                },
                            ensure_ascii=False,
                        ),
                    ),
                )
                self._enqueue_outbox(
                    conn,
                    action_id=action_id,
                    scope=self.scope,
                    delivery_day=local_today.isoformat(),
                    now_s=now_s,
                )
                conn.execute(
                    "UPDATE open_loop_decisions SET detail = ? WHERE id = ?",
                    (f"{timing_detail} 已进入待投递队列；动作发出不等于完成。", did),
                )
                self._insert_procedure_use(conn, loop_id, action_id, proc_id, now_s)
                actions_this_tick += 1
                daily_count += 1
        return [decision for decision in (self.get_decision(did) for did in decision_ids) if decision]

    def get_decision(self, decision_id: str) -> OpenLoopDecision | None:
        with self.store.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM open_loop_decisions WHERE id = ? AND scope = ?",
                (decision_id, self.scope),
            ).fetchone()
        return _dataclass_from_row(OpenLoopDecision, row) if row is not None else None

    def _insert_procedure_use(
        self, conn: Any, loop_id: str, action_id: str, procedure_id: str | None, now_s: str
    ) -> None:
        if not procedure_id:
            return
        prior = int(
            conn.execute(
                "SELECT COUNT(*) AS n FROM open_loop_procedure_uses WHERE procedure_id = ?",
                (procedure_id,),
            ).fetchone()["n"]
        )
        conn.execute(
            """INSERT INTO open_loop_procedure_uses
               (id, scope, loop_id, action_id, procedure_id, reused, result,
                created_at, updated_at, meta)
               VALUES (?, ?, ?, ?, ?, ?, 'pending', ?, ?, ?)""",
            (
                _new_id("olu"),
                self.scope,
                loop_id,
                action_id,
                procedure_id,
                1 if prior else 0,
                now_s,
                now_s,
                json.dumps({"use_index": prior + 1}, ensure_ascii=False),
            ),
        )

    # ------------------------------------------------------------- delivery

    @staticmethod
    def _outbox_for_action(conn: Any, action_id: str) -> Any:
        return conn.execute(
            "SELECT * FROM open_loop_outbox WHERE action_id = ?", (action_id,)
        ).fetchone()

    @staticmethod
    def _enqueue_outbox(
        conn: Any,
        *,
        action_id: str,
        scope: str,
        delivery_day: str,
        now_s: str,
    ) -> None:
        """只写数据库记录；绝不在此处调用 notifier。"""

        conn.execute(
            """INSERT INTO open_loop_outbox
               (id, scope, action_id, status, delivery_day, attempts,
                created_at, updated_at, available_at)
               VALUES (?, ?, ?, 'pending', ?, 0, ?, ?, ?)
               ON CONFLICT(action_id) DO NOTHING""",
            (
                _new_id("olq"),
                scope,
                action_id,
                delivery_day,
                now_s,
                now_s,
                now_s,
            ),
        )

    @staticmethod
    def _daily_action_count(conn: Any, scope: str, tz: ZoneInfo, today: date) -> int:
        """按本地实际送达日期计数；尚未送达的动作只算当天的预留额度。"""

        rows = conn.execute(
            """SELECT a.status AS action_status, a.delivered_at AS delivered_at,
                      o.status AS outbox_status, o.delivery_day AS delivery_day
               FROM open_loop_actions a
               LEFT JOIN open_loop_outbox o ON o.action_id = a.id
               WHERE a.scope = ? AND a.status IN
                     ('delivered', 'sending', 'failed')""",
            (scope,),
        ).fetchall()
        used = 0
        for row in rows:
            if row["delivered_at"]:
                if _parse_stored(row["delivered_at"]).astimezone(tz).date() == today:
                    used += 1
            elif row["outbox_status"] in {"pending", "delivering"} and row["delivery_day"] == today.isoformat():
                used += 1
        return used

    @staticmethod
    def _cancel_outbox(conn: Any, action_id: str, now_s: str, note: str) -> None:
        row = conn.execute(
            """SELECT id, meta FROM open_loop_outbox
               WHERE action_id = ? AND status IN ('pending', 'delivering')""",
            (action_id,),
        ).fetchone()
        if row is None:
            return
        meta = _json_load(row["meta"])
        meta["cancel_reason"] = note
        conn.execute(
            """UPDATE open_loop_outbox
               SET status = 'cancelled', lease_until = NULL, claim_token = NULL,
                   last_error = ?, updated_at = ?, meta = ?
               WHERE id = ? AND status IN ('pending', 'delivering')""",
            (note, now_s, json.dumps(meta, ensure_ascii=False), row["id"]),
        )

    def get_outbox(self, action_id: str) -> OpenLoopOutbox | None:
        with self.store.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM open_loop_outbox WHERE action_id = ? AND scope = ?",
                (action_id, self.scope),
            ).fetchone()
        return _dataclass_from_row(OpenLoopOutbox, row) if row is not None else None

    def list_outbox(self, *, status: str | None = None) -> list[OpenLoopOutbox]:
        with self.store.transaction() as conn:
            if status is None:
                rows = conn.execute(
                    "SELECT * FROM open_loop_outbox WHERE scope = ? ORDER BY created_at, rowid",
                    (self.scope,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """SELECT * FROM open_loop_outbox
                       WHERE scope = ? AND status = ? ORDER BY created_at, rowid""",
                    (self.scope, status),
                ).fetchall()
        return [_dataclass_from_row(OpenLoopOutbox, row) for row in rows]

    def _outbox_payload(self, conn: Any, outbox_row: Any, action_row: Any) -> dict[str, Any]:
        loop = conn.execute(
            "SELECT * FROM open_loops WHERE id = ? AND scope = ?",
            (action_row["loop_id"], self.scope),
        ).fetchone()
        meta = _json_load(action_row["meta"])
        return {
            "type": "open_loop_action",
            "action_id": action_row["id"],
            "loop_id": action_row["loop_id"],
            "kind": action_row["kind"],
            "content": action_row["content"],
            "title": loop["title"] if loop is not None else "",
            "due_at": loop["due_at"] if loop is not None else None,
            "scope": self.scope,
            "approved": bool(meta.get("approval_required")),
            "idempotency_key": action_row["id"],
            "outbox_id": outbox_row["id"],
            "attempt": int(outbox_row["attempts"] or 0) + 1,
        }

    def _finish_outbox_delivery(
        self,
        *,
        outbox_id: str,
        action_id: str,
        claim_token: str,
        now_dt: datetime,
        now_s: str,
        failure: str | None,
    ) -> None:
        """通知在数据库事务外完成；这里只用短事务结算 outbox/action。"""

        tz = self._tz()
        with self.store.transaction(immediate=True) as conn:
            outbox = conn.execute(
                "SELECT * FROM open_loop_outbox WHERE id = ?", (outbox_id,)
            ).fetchone()
            if outbox is None or outbox["claim_token"] != claim_token:
                return
            if outbox["status"] != "delivering":
                return
            action = conn.execute(
                "SELECT * FROM open_loop_actions WHERE id = ?", (action_id,)
            ).fetchone()
            if action is None:
                conn.execute(
                    """UPDATE open_loop_outbox
                       SET status = 'cancelled', lease_until = NULL, claim_token = NULL,
                           last_error = 'action_missing', updated_at = ? WHERE id = ?""",
                    (now_s, outbox_id),
                )
                return
            meta = _json_load(action["meta"])
            timing_detail = str(meta.get("timing_detail") or "")
            if failure is None:
                conn.execute(
                    """UPDATE open_loop_outbox
                       SET status = 'delivered', delivered_at = ?, lease_until = NULL,
                           claim_token = NULL, last_error = NULL, updated_at = ?
                       WHERE id = ?""",
                    (now_s, now_s, outbox_id),
                )
                if meta.get("approval_required"):
                    conn.execute(
                        """UPDATE open_loop_actions
                           SET status = 'delivered', delivered_at = ?, updated_at = ?,
                               decided_at = COALESCE(decided_at, ?) WHERE id = ?""",
                        (now_s, now_s, now_s, action_id),
                    )
                else:
                    conn.execute(
                        """UPDATE open_loop_actions
                           SET status = 'delivered', delivered_at = ?, updated_at = ?
                           WHERE id = ?""",
                        (now_s, now_s, action_id),
                    )
                conn.execute(
                    """UPDATE open_loops
                       SET reminder_count = reminder_count + 1, last_action_at = ?,
                           updated_at = ? WHERE id = ?""",
                    (now_s, now_s, action["loop_id"]),
                )
                if timing_detail:
                    conn.execute(
                        "UPDATE open_loop_decisions SET detail = ? WHERE id = ?",
                        (
                            f"{timing_detail} 已通过本地通知出口发出 {action['kind']}；动作发出不等于完成。",
                            action["decision_id"],
                        ),
                    )
                loop_status = conn.execute(
                    "SELECT status FROM open_loops WHERE id = ? AND scope = ?",
                    (action["loop_id"], self.scope),
                ).fetchone()
                if loop_status is not None and loop_status["status"] == LOOP_ACTIVE:
                    self._bind_feedback(
                        conn,
                        scope=self.scope,
                        loop_id=action["loop_id"],
                        action_id=action_id,
                        now_s=now_s,
                    )
            else:
                conn.execute(
                    """UPDATE open_loop_outbox
                       SET status = 'pending', last_error = ?, lease_until = NULL,
                           claim_token = NULL, available_at = ?, updated_at = ?
                       WHERE id = ?""",
                    (failure, now_s, now_s, outbox_id),
                )
                conn.execute(
                    """UPDATE open_loop_actions
                       SET status = 'failed', note = ?, decided_at = ?, updated_at = ?
                       WHERE id = ?""",
                    (failure, now_s, now_s, action_id),
                )
                conn.execute(
                    "UPDATE open_loops SET last_action_at = ?, updated_at = ? WHERE id = ?",
                    (now_s, now_s, action["loop_id"]),
                )
                if timing_detail:
                    conn.execute(
                        "UPDATE open_loop_decisions SET detail = ? WHERE id = ?",
                        (f"{timing_detail} 通知出口失败：{failure}", action["decision_id"]),
                    )

    def deliver_outbox(
        self, *, action_id: str | None = None, now: Any = _UNSET
    ) -> list[OpenLoopAction]:
        """领取并投递待发动作；IO 在事务外，一个动作可由后续运行安全重试。"""

        cfg = self._cfg()
        now_dt = self._now_dt(now)
        now_s = _iso(now_dt)
        tz = self._tz()
        today_s = now_dt.astimezone(tz).date().isoformat()
        attempted: list[str] = []
        tried: set[str] = set()

        while True:
            claim: dict[str, Any] | None = None
            payload: dict[str, Any] | None = None
            with self.store.transaction(immediate=True) as conn:
                sql = """SELECT o.*, a.status AS action_status, a.loop_id AS loop_id
                         FROM open_loop_outbox o
                         JOIN open_loop_actions a ON a.id = o.action_id
                         WHERE o.scope = ?
                           AND (o.status = 'pending'
                                OR (o.status = 'delivering' AND o.lease_until IS NOT NULL
                                    AND o.lease_until <= ?))"""
                params: list[Any] = [self.scope, now_s]
                if action_id is not None:
                    sql += " AND o.action_id = ?"
                    params.append(action_id)
                if tried:
                    sql += " AND o.action_id NOT IN (" + ",".join("?" for _ in tried) + ")"
                    params.extend(sorted(tried))
                sql += " ORDER BY o.created_at, o.rowid LIMIT 1"
                row = conn.execute(sql, tuple(params)).fetchone()
                if row is None:
                    break
                action = conn.execute(
                    "SELECT * FROM open_loop_actions WHERE id = ?", (row["action_id"],)
                ).fetchone()
                loop = conn.execute(
                    "SELECT * FROM open_loops WHERE id = ?", (action["loop_id"],)
                ).fetchone()
                if (
                    action["status"] not in {"sending", "failed"}
                    or loop is None
                    or loop["status"] != LOOP_ACTIVE
                ):
                    self._cancel_outbox(conn, row["action_id"], now_s, "action_or_loop_not_active")
                    if action["status"] in {"sending", "failed"}:
                        conn.execute(
                            """UPDATE open_loop_actions
                               SET status = 'dismissed', note = 'loop_not_active',
                                   decided_at = ?, updated_at = ? WHERE id = ?""",
                            (now_s, now_s, row["action_id"]),
                        )
                        self._neutralize_usage(conn, row["action_id"], now_s, "loop_not_active")
                    continue

                # 跨日重试时，送达日期必须消耗“今天”的额度。先原子重新预留；
                # 今天已满则留待下一日，不占用其他动作的额度，也不发通知。
                if row["delivery_day"] != today_s:
                    used = self._daily_action_count(conn, self.scope, tz, now_dt.astimezone(tz).date())
                    if used >= cfg.max_actions_per_day:
                        break
                claim_token = uuid.uuid4().hex
                lease_until = now_dt + timedelta(seconds=cfg.outbox_lease_seconds)
                updated = conn.execute(
                    """UPDATE open_loop_outbox
                       SET status = 'delivering', delivery_day = ?, claim_token = ?,
                           lease_until = ?, attempts = attempts + 1, updated_at = ?
                       WHERE id = ? AND (status = 'pending'
                           OR (status = 'delivering' AND lease_until IS NOT NULL
                               AND lease_until <= ?))""",
                    (today_s, claim_token, _iso(lease_until), now_s, row["id"], now_s),
                )
                if updated.rowcount != 1:
                    continue
                fresh_outbox = conn.execute(
                    "SELECT * FROM open_loop_outbox WHERE id = ?", (row["id"],)
                ).fetchone()
                payload = self._outbox_payload(conn, fresh_outbox, action)
                claim = {
                    "outbox_id": row["id"],
                    "action_id": row["action_id"],
                    "claim_token": claim_token,
                }
                tried.add(row["action_id"])
            if claim is None or payload is None:
                break
            failure: str | None = None
            try:
                self.notifier.notify(payload)
            except Exception as exc:  # noqa: BLE001 - 通知失败只记录并保留重试
                failure = f"{type(exc).__name__}: {exc}"
            self._finish_outbox_delivery(
                outbox_id=claim["outbox_id"],
                action_id=claim["action_id"],
                claim_token=claim["claim_token"],
                now_dt=now_dt,
                now_s=now_s,
                failure=failure,
            )
            attempted.append(claim["action_id"])
            if action_id is not None:
                break

        result: list[OpenLoopAction] = []
        for item_id in dict.fromkeys(attempted):
            action = self.get_action(item_id)
            if action is not None:
                result.append(action)
        return result

    # ------------------------------------------------------ action approval

    def approve_action(
        self,
        action_id: str,
        *,
        approve: bool = True,
        note: str = "",
        now: Any = _UNSET,
    ) -> OpenLoopAction:
        """审批并原子预留当天额度；事务内只入 outbox，通知由运行层投递。"""

        cfg = self._cfg()
        now_dt = self._now_dt(now)
        now_s = _iso(now_dt)
        tz = self._tz()
        local_today = now_dt.astimezone(tz).date()
        with self.store.transaction(immediate=True) as conn:
            row = conn.execute(
                "SELECT * FROM open_loop_actions WHERE id = ? AND scope = ?",
                (action_id, self.scope),
            ).fetchone()
            if row is None:
                raise ValueError(f"主动动作不存在或不在当前 scope：{action_id}")
            status = row["status"]
            if approve and status in {"delivered", "sending", "failed"}:
                if self._outbox_for_action(conn, action_id) is None:
                    raise ValueError(f"动作状态为 {status}，不能再审批")
                result_row = row
            elif not approve and status == "denied":
                result_row = row
            elif status != "pending_approval":
                raise ValueError(f"动作状态为 {status}，不能再审批")
            else:
                loop = conn.execute(
                    "SELECT * FROM open_loops WHERE id = ?", (row["loop_id"],)
                ).fetchone()
                if loop is None:
                    raise ValueError("动作关联的 open loop 不存在")
                if approve:
                    if loop["status"] != LOOP_ACTIVE:
                        conn.execute(
                            """UPDATE open_loop_actions
                               SET status = 'dismissed', note = 'loop_not_active',
                                   decided_at = ?, updated_at = ? WHERE id = ?""",
                            (now_s, now_s, action_id),
                        )
                        self._neutralize_usage(conn, action_id, now_s, "loop_not_active")
                        self._cancel_outbox(conn, action_id, now_s, "loop_not_active")
                    else:
                        auth = self.policy.decide(
                            POLICY_TOOL,
                            {
                                "loop_id": row["loop_id"],
                                "kind": row["kind"],
                                "content": row["content"],
                                "scope": self.scope,
                            },
                        )
                        if auth.action == PolicyAction.DENY:
                            raise ValueError(f"权限策略拒绝该动作：{auth.reason}")
                        used = self._daily_action_count(
                            conn, self.scope, tz, local_today
                        )
                        if used >= cfg.max_actions_per_day:
                            raise ValueError(
                                f"今日主动动作已达上限 {cfg.max_actions_per_day}；"
                                "该动作保留为待审批，明日仍可再批准。"
                            )
                        stored_meta = _json_load(row["meta"])
                        stored_meta["approved_policy_reason"] = auth.reason
                        stored_meta["approval_required"] = True
                        updated = conn.execute(
                            """UPDATE open_loop_actions
                               SET status = 'sending', decided_at = ?,
                                   note = ?, updated_at = ?, meta = ?
                               WHERE id = ? AND status = 'pending_approval'""",
                            (
                                now_s,
                                note or "user_approved",
                                now_s,
                                json.dumps(stored_meta, ensure_ascii=False),
                                action_id,
                            ),
                        )
                        if updated.rowcount != 1:
                            raise ValueError("动作状态已变化，请刷新后重试")
                        self._enqueue_outbox(
                            conn,
                            action_id=action_id,
                            scope=self.scope,
                            delivery_day=local_today.isoformat(),
                            now_s=now_s,
                        )
                else:
                    conn.execute(
                        """UPDATE open_loop_actions
                           SET status = 'denied', decided_at = ?, note = ?, updated_at = ?
                           WHERE id = ?""",
                        (now_s, note or "user_denied", now_s, action_id),
                    )
                    conn.execute(
                        "UPDATE open_loops SET last_action_at = ?, updated_at = ? WHERE id = ?",
                        (now_s, now_s, row["loop_id"]),
                    )
                    self._neutralize_usage(conn, action_id, now_s, note or "user_denied")
            result = conn.execute(
                "SELECT * FROM open_loop_actions WHERE id = ?", (action_id,)
            ).fetchone()
            if result["status"] == "delivered":
                loop_status = conn.execute(
                    "SELECT status FROM open_loops WHERE id = ? AND scope = ?",
                    (result["loop_id"], self.scope),
                ).fetchone()
                if loop_status is not None and loop_status["status"] == LOOP_ACTIVE:
                    # 幂等重复批准、首次批准成功都让这个动作成为当前反馈目标。
                    self._bind_feedback(
                        conn,
                        scope=self.scope,
                        loop_id=result["loop_id"],
                        action_id=action_id,
                        now_s=now_s,
                    )
        action = _dataclass_from_row(OpenLoopAction, result)
        return action

    def approve_pending_action(
        self, action_id: str, *, note: str = "", now: Any = _UNSET
    ) -> OpenLoopAction:
        return self.approve_action(action_id, approve=True, note=note, now=now)

    def deny_action(
        self, action_id: str, *, note: str = "", now: Any = _UNSET
    ) -> OpenLoopAction:
        return self.approve_action(action_id, approve=False, note=note, now=now)

    def _neutralize_usage(self, conn: Any, action_id: str, now_s: str, note: str) -> None:
        rows = conn.execute(
            """SELECT id, meta FROM open_loop_procedure_uses
               WHERE action_id = ? AND result = 'pending'""",
            (action_id,),
        ).fetchall()
        for use in rows:
            meta = _json_load(use["meta"])
            meta["resolution_note"] = note
            conn.execute(
                """UPDATE open_loop_procedure_uses
                   SET result = 'neutral', updated_at = ?, meta = ? WHERE id = ?""",
                (now_s, json.dumps(meta, ensure_ascii=False), use["id"]),
            )

    # ------------------------------------------------------------- feedback

    def feedback(
        self,
        loop_id: str,
        kind: str,
        *,
        note: str = "",
        due_at: Any = _UNSET,
        title: str | None = None,
        action_id: str | None = None,
        message_id: str | None = None,
        now: Any = _UNSET,
    ) -> OpenLoopOutcome:
        """把用户完成/忽略/改期/不做/纠正写成 outcome，并更新 loop 状态。"""
        cfg = self._cfg()
        feedback_kind = _normalize_feedback_kind(kind)
        now_dt = self._now_dt(now)
        now_s = _iso(now_dt)
        proposal_reason: str | None = None
        outcome_id = _new_id("olo")
        with self.store.transaction() as conn:
            loop = conn.execute(
                "SELECT * FROM open_loops WHERE id = ? AND scope = ?",
                (loop_id, self.scope),
            ).fetchone()
            if loop is None:
                raise ValueError(f"open loop 不存在或不在当前 scope：{loop_id}")
            if loop["status"] != LOOP_ACTIVE:
                raise ValueError(f"open loop 已结束（{loop['status']}），不能再写反馈")

            reply: Any = None
            if message_id is not None:
                reply = conn.execute(
                    """SELECT m.* FROM episode_messages m
                       JOIN episodes e ON e.id = m.episode_id
                       WHERE m.message_id = ? AND e.scope = ?""",
                    (message_id, self.scope),
                ).fetchone()
                if reply is None:
                    raise ValueError(f"反馈消息不存在或不在当前 scope：{message_id}")
                if reply["role"] != "user":
                    raise ValueError("只有用户消息可以作为 open loop 反馈")
                if not self._allowed_sensitivity(reply["sensitivity"] or "normal"):
                    raise ValueError("反馈消息的敏感级不允许进入主动循环")

            if action_id is not None:
                action_row = conn.execute(
                    "SELECT * FROM open_loop_actions WHERE id = ? AND loop_id = ? AND scope = ?",
                    (action_id, loop_id, self.scope),
                ).fetchone()
                if action_row is None:
                    raise ValueError("action_id 不存在或不属于该 open loop")
            else:
                action_row = conn.execute(
                    """SELECT * FROM open_loop_actions
                       WHERE loop_id = ? AND scope = ?
                       ORDER BY CASE status
                                    WHEN 'delivered' THEN 0
                                    WHEN 'pending_approval' THEN 1
                                    ELSE 2
                                END,
                                created_at DESC, rowid DESC LIMIT 1""",
                    (loop_id, self.scope),
                ).fetchone()
            resolved_action_id = action_row["id"] if action_row is not None else None

            outcome_note = (note or (reply["content"] if reply is not None else "")).strip()
            old_status = loop["status"]
            old_due = loop["due_at"]
            old_title = loop["title"]
            old_kind = loop["action_kind"]
            new_due = old_due
            new_title = old_title
            new_status = LOOP_ACTIVE
            status_reason = feedback_kind
            ignore_count = int(loop["ignore_count"] or 0)
            correction_count = int(loop["correction_count"] or 0)
            snooze_until = loop["snooze_until"]
            completed_at = loop["completed_at"]
            updates: dict[str, Any] = {"updated_at": now_s}

            if feedback_kind == "completed":
                new_status = LOOP_COMPLETED
                status_reason = "user_completed"
                ignore_count = 0
                snooze_until = None
                completed_at = now_s
            elif feedback_kind == "ignored":
                ignore_count += 1
                if ignore_count >= cfg.proposal_after_ignores:
                    new_status = LOOP_IGNORED
                    status_reason = "repeated_ignored"
                    snooze_until = None
                else:
                    status_reason = "user_ignored"
                    # 只读取已批准、当前 active 的策略；草案绝不能影响行为。
                    active_row, active_overrides, _ = self._active_procedure(conn)
                    if active_row is not None:
                        backoff_hours = self._strategy(active_overrides)["ignore_backoff_hours"]
                    else:
                        backoff_hours = cfg.ignore_backoff_hours
                    backoff = timedelta(hours=backoff_hours)
                    snooze_until = _iso(now_dt + backoff)
                if ignore_count >= cfg.proposal_after_ignores:
                    proposal_reason = "repeated_ignore"
            elif feedback_kind == "rescheduled":
                new_due = self._normalize_due(None if due_at is _UNSET else due_at)
                if new_due is None:
                    raise ValueError("改期需要提供新的 due_at")
                if _parse_stored(new_due) <= now_dt:
                    raise ValueError("改期后的期限必须晚于当前时间")
                status_reason = "user_rescheduled"
                ignore_count = 0
                snooze_until = None
            elif feedback_kind == "dropped":
                new_status = LOOP_DROPPED
                status_reason = "user_dropped"
                ignore_count = 0
                snooze_until = None
            elif feedback_kind == "cancelled":
                new_status = LOOP_CANCELLED
                status_reason = "user_cancelled"
                ignore_count = 0
                snooze_until = None
            elif feedback_kind == "corrected":
                correction_count += 1
                ignore_count = 0
                snooze_until = None
                status_reason = "user_corrected"
                new_title = (title or old_title).strip()[:160]
                if not new_title:
                    raise ValueError("纠正后的标题不能为空")
                if due_at is not _UNSET:
                    new_due = self._normalize_due(due_at)
                if correction_count >= cfg.proposal_after_corrections:
                    proposal_reason = "user_correction"

            # 旧内容 / 旧期限下的待审批动作全部作废，避免批准过期提醒。
            pending_rows = conn.execute(
                """SELECT id FROM open_loop_actions
                   WHERE loop_id = ? AND status = 'pending_approval'""",
                (loop_id,),
            ).fetchall()
            for pending_row in pending_rows:
                conn.execute(
                    """UPDATE open_loop_actions
                       SET status = 'dismissed', note = 'superseded_by_feedback',
                           decided_at = ?, updated_at = ? WHERE id = ?""",
                    (now_s, now_s, pending_row["id"]),
                )
                self._neutralize_usage(conn, pending_row["id"], now_s, "superseded_by_feedback")
                self._cancel_outbox(conn, pending_row["id"], now_s, "superseded_by_feedback")

            inflight_rows = conn.execute(
                """SELECT a.id FROM open_loop_actions a
                   JOIN open_loop_outbox o ON o.action_id = a.id
                   WHERE a.loop_id = ? AND a.status IN ('sending', 'failed')
                     AND o.status IN ('pending', 'delivering')""",
                (loop_id,),
            ).fetchall()
            for inflight_row in inflight_rows:
                conn.execute(
                    """UPDATE open_loop_actions
                       SET status = 'dismissed', note = 'superseded_by_feedback',
                           decided_at = ?, updated_at = ? WHERE id = ?""",
                    (now_s, now_s, inflight_row["id"]),
                )
                self._neutralize_usage(
                    conn, inflight_row["id"], now_s, "superseded_by_feedback"
                )
                self._cancel_outbox(
                    conn, inflight_row["id"], now_s, "superseded_by_feedback"
                )

            updates.update(
                {
                    "title": new_title,
                    "due_at": new_due,
                    "status": new_status,
                    "status_reason": status_reason,
                    "ignore_count": ignore_count,
                    "correction_count": correction_count,
                    "snooze_until": snooze_until,
                    "completed_at": completed_at,
                }
            )
            if feedback_kind in {"rescheduled", "corrected"}:
                # 用户给了新时间/新事实后，按新窗口行动；历史动作仍保留供审计。
                updates["last_action_at"] = None
            assignments = ", ".join(f"{column} = ?" for column in updates)
            conn.execute(
                f"UPDATE open_loops SET {assignments} WHERE id = ?",
                (*updates.values(), loop_id),
            )
            conn.execute(
                """INSERT INTO open_loop_outcomes
                   (id, scope, loop_id, action_id, message_id, kind, note,
                    due_before, due_after, status_after, created_at, meta)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    outcome_id,
                    self.scope,
                    loop_id,
                    resolved_action_id,
                    message_id,
                    feedback_kind,
                    outcome_note[:4000],
                    old_due,
                    new_due,
                    new_status,
                    now_s,
                    json.dumps(
                        {
                            "status_before": old_status,
                            "title_before": old_title,
                            "title_after": new_title,
                            "action_kind": old_kind,
                            "reply_inferred": bool(message_id and not note),
                        },
                        ensure_ascii=False,
                    ),
                ),
            )
            # 只有真正被用户反馈命中的那次动作才计入 procedure 复用结果。
            if resolved_action_id:
                use_rows = conn.execute(
                    """SELECT * FROM open_loop_procedure_uses
                       WHERE action_id = ? AND result = 'pending'""",
                    (resolved_action_id,),
                ).fetchall()
                normalized = {
                    "completed": "success",
                    "rescheduled": "success",
                    "corrected": "success",
                    "ignored": "failure",
                    "dropped": "failure",
                    "cancelled": "neutral",
                }[feedback_kind]
                for use in use_rows:
                    conn.execute(
                        """UPDATE open_loop_procedure_uses
                           SET result = ?, outcome_id = ?, updated_at = ? WHERE id = ?""",
                        (normalized, outcome_id, now_s, use["id"]),
                    )
                    if normalized in {"success", "failure"}:
                        try:
                            self.procedures.record_outcome(
                                use["procedure_id"], success=(normalized == "success")
                            )
                        except ValueError:
                            # 若旧程序已被退役，只保留这次使用的真实结果，不复活它。
                            pass
            if new_status == LOOP_ACTIVE:
                # 改期/忽略后保留“正在讨论的 loop”作为反馈目标，但等下一次
                # delivered 动作再更新 action_id；不把已反馈的旧动作继续当目标。
                self._bind_feedback(
                    conn,
                    scope=self.scope,
                    loop_id=loop_id,
                    action_id=None,
                    now_s=now_s,
                )
            else:
                self._clear_feedback_binding(conn, scope=self.scope, loop_id=loop_id)
            # 反馈后的自动提案发生在事务提交之后，由 _maybe_propose 完成。

        if proposal_reason is not None:
            try:
                self._maybe_propose_revision(
                    loop_id,
                    reason=proposal_reason,
                    message_id=message_id,
                    now_dt=now_dt,
                )
            except Exception as exc:  # noqa: BLE001 - 不因草案失败回滚用户反馈
                self._record_proposal_error(loop_id, str(exc), now_dt)
        with self.store.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM open_loop_outcomes WHERE id = ?", (outcome_id,)
            ).fetchone()
        return _dataclass_from_row(OpenLoopOutcome, row)

    def apply_reply(
        self,
        loop_id: str,
        message_id: str,
        *,
        action_id: str | None = None,
        kind: str | None = None,
        note: str = "",
        due_at: Any = _UNSET,
        title: str | None = None,
        now: Any = _UNSET,
    ) -> OpenLoopOutcome:
        """从真实的用户 Episode 回复中推断反馈并写回 outcome。

        对“标题改成…/应该是…”只更新能明确解析的标题；只说改期时保留标题。
        解析不确定时抛出 ValueError，由调用方回问，不写半截状态。
        """
        with self.store.transaction() as conn:
            row = conn.execute(
                """SELECT m.* FROM episode_messages m
                   JOIN episodes e ON e.id = m.episode_id
                   WHERE m.message_id = ? AND e.scope = ?""",
                (message_id, self.scope),
            ).fetchone()
        if row is None:
            raise ValueError(f"反馈消息不存在或不在当前 scope：{message_id}")
        content = row["content"] or ""
        resolved_kind = kind or _infer_feedback_kind(content)
        if resolved_kind is None:
            raise ValueError("无法从回复推断反馈类型，请显式传入 kind")
        resolved_kind = _normalize_feedback_kind(resolved_kind)
        resolved_due: Any = due_at
        resolved_title = title.strip()[:160] if isinstance(title, str) and title.strip() else None
        title_candidate = (
            extract_title_correction(content)
            if resolved_kind in {"corrected", "rescheduled"}
            else None
        )
        due_source = content
        if resolved_kind == "corrected":
            # “不是明天下午，是后天下午4点”里前半句是被否定的旧信息，
            # 优先解析纠偏连接词后的新期限，避免把否定句当作新承诺。
            clauses = re.split(r"(?:而是|应该是|其实是|(?:[,，;；]\s*)是)", content)
            if len(clauses) > 1 and clauses[-1].strip():
                due_source = clauses[-1]
        elif resolved_kind == "rescheduled":
            markers = list(
                re.finditer(r"(?:改到|改成|改为|改期到|推迟到|延期到|延后到)", content)
            )
            if markers:
                due_source = content[markers[-1].end() :]
        if resolved_kind == "rescheduled" and resolved_due is _UNSET:
            reference = _parse_stored(row["occurred_at"] or row["recorded_at"])
            parsed, _ = parse_due_text(due_source, reference, self._tz())
            if parsed is None:
                # “改成给妈妈打电话”没有新期限，是明确的标题纠正而不是改期。
                if resolved_title is None and title_candidate is not None:
                    resolved_kind = "corrected"
                    resolved_title = title_candidate
                    resolved_due = _UNSET
                    title_candidate = None
                else:
                    raise ValueError("无法从回复解析改期后的期限，请显式传入 due_at")
            now_dt = self._now_dt(now)
            if parsed is not None and _parse_stored(parsed) <= now_dt:
                # 回复“明天下午三点”是在后来才处理的，相对回复时间重新解析。
                parsed, _ = parse_due_text(due_source, now_dt, self._tz())
            if parsed is None and resolved_kind == "rescheduled":
                raise ValueError("无法从回复解析改期后的期限，请显式传入 due_at")
            if parsed is not None and resolved_kind == "rescheduled":
                resolved_due = parsed
        elif resolved_kind == "corrected" and resolved_due is _UNSET:
            parsed, _ = parse_due_text(due_source, self._now_dt(now), self._tz())
            if parsed is not None:
                resolved_due = parsed
            elif resolved_title is None:
                if title_candidate is not None:
                    resolved_title = title_candidate
                else:
                    raise ValueError(
                        "无法确定纠正后的标题或期限，未写回任何状态；"
                        "请明确说“标题改成…”或提供新的期限"
                    )
        return self.feedback(
            loop_id,
            resolved_kind,
            note=note or content,
            due_at=resolved_due,
            title=resolved_title,
            message_id=message_id,
            action_id=action_id,
            now=now,
        )

    # ---------------------------------------------------- procedure learning

    def _procedure(
        self, procedure_id: str, *, scope: str | None = None
    ) -> dict[str, Any] | None:
        scope = self.scope if scope is None else scope
        return self.procedures.get_procedure(procedure_id, scope=scope)

    def get_procedure(
        self, procedure_id: str, *, scope: str | None = None
    ) -> dict[str, Any] | None:
        """读取 procedure 正文、证据与版本历史，不改变其状态。"""
        return self._procedure(procedure_id, scope=self.scope if scope is None else scope)

    def list_procedures(
        self, *, status: str | None = None, scope: str | None = None
    ) -> list[Procedure]:
        scope = self.scope if scope is None else scope
        rows = self.procedures.list_procedures(status=status, scope=scope, limit=200)
        return [row for row in rows if row.meta.get("kind") == PROCEDURE_KIND]

    def _record_proposal_error(self, loop_id: str, error: str, now_dt: datetime) -> None:
        now_s = _iso(now_dt)
        with self.store.transaction() as conn:
            row = conn.execute("SELECT meta FROM open_loops WHERE id = ?", (loop_id,)).fetchone()
            if row is None:
                return
            meta = _json_load(row["meta"])
            meta["proposal_error"] = error[:500]
            conn.execute(
                "UPDATE open_loops SET meta = ?, updated_at = ? WHERE id = ?",
                (json.dumps(meta, ensure_ascii=False), now_s, loop_id),
            )

    def _maybe_propose_revision(
        self,
        loop_id: str,
        *,
        reason: str,
        message_id: str | None,
        now_dt: datetime,
    ) -> Procedure | None:
        """只创建 draft；不修改当前生效策略，不绕过审批。"""
        if not CONFIG.memory.procedures.enabled:
            return None
        cfg = self._cfg()
        loop = self.get_loop(loop_id)
        if loop is None:
            return None
        if loop.pending_procedure_id:
            existing = self.procedures.get_procedure(loop.pending_procedure_id, scope=self.scope)
            if existing is not None and existing["procedure"].status == PROCEDURE_DRAFT:
                return existing["procedure"]
        with self.store.transaction() as conn:
            proc_row, overrides, _ = self._active_procedure(conn)
            active_meta = _json_load(proc_row["meta"]) if proc_row is not None else {}
        base = self._strategy(overrides or dict(active_meta.get("policy") or {}))
        old_kind = loop.action_kind if loop.action_kind in ACTION_KINDS else cfg.default_action_kind
        if reason == "repeated_ignore":
            kind = "draft" if old_kind in {"question", "draft"} else "question"
            policy = {
                "action_kind": kind,
                "lead_minutes": min(base["lead_minutes"], 5),
                "no_due_check_minutes": min(1440, max(base["no_due_check_minutes"], 360)),
                "min_interval_minutes": min(1440, max(120, base["min_interval_minutes"] * 2)),
                "ignore_backoff_hours": min(168, max(24, base["ignore_backoff_hours"] * 2)),
                "max_actions_per_loop": max(1, base["max_actions_per_loop"] - 1),
            }
            title_name = "未完成事项：降低打扰并先确认"
            change_lines = [
                "- 触发：用户连续忽略主动跟进。",
                f"- 动作类型从 `{old_kind}` 调整为 `{kind}`，压力和打扰更低。",
                f"- 提前量 {base['lead_minutes']} → {policy['lead_minutes']} 分钟；"
                f"无期限观察窗 {base['no_due_check_minutes']} → {policy['no_due_check_minutes']} 分钟。",
                f"- 最短间隔 {base['min_interval_minutes']} → {policy['min_interval_minutes']} 分钟；"
                f"忽略退避 {base['ignore_backoff_hours']} → {policy['ignore_backoff_hours']} 小时；"
                f"单事项动作上限 {base['max_actions_per_loop']} → {policy['max_actions_per_loop']}。",
            ]
        else:
            kind = "draft" if old_kind in {"question", "draft"} else "question"
            policy = {
                "action_kind": kind,
                "lead_minutes": min(base["lead_minutes"], 10),
                "no_due_check_minutes": max(base["no_due_check_minutes"], 120),
                "min_interval_minutes": max(base["min_interval_minutes"], 120),
                "ignore_backoff_hours": max(base["ignore_backoff_hours"], 24),
                "max_actions_per_loop": base["max_actions_per_loop"],
            }
            title_name = "未完成事项：先核对再跟进"
            change_lines = [
                "- 触发：用户纠正了事项或期限。",
                f"- 动作类型从 `{old_kind}` 调整为 `{kind}`；先询问确认，不直接假定原信息正确。",
                f"- 有期限时提前 {policy['lead_minutes']} 分钟；无期限时确认后至少等待 "
                f"{policy['no_due_check_minutes']} 分钟。",
                f"- 最短间隔 {policy['min_interval_minutes']} 分钟；忽略后退避 "
                f"{policy['ignore_backoff_hours']} 小时。",
            ]
        body = "\n".join(
            [
                "## 什么时候用",
                "用户已确认的个人承诺 / 未完成事项进入跟进窗口，准备生成低风险主动动作之前。",
                "",
                "## 修订依据",
                *change_lines,
                "",
                "## 生效后的做法",
                "1. 先读用户确认的原话、期限依据和最近反馈；有冲突时以最新纠正为准。",
                f"2. 按 `{policy['action_kind']}` 生成提醒/询问/草稿，并记录本次判断理由。",
                "3. 仍遵守静默时段、频率硬上限、去重和待审批屏障。",
                "4. 动作发出不等于完成；完成后仍等用户反馈，再写 outcome 与使用结果。",
                "",
                "## 边界",
                "本草案在用户批准前不生效；不得接触邮箱、日历、微信或浏览器。",
            ]
        )
        proc_meta: dict[str, Any] = {
            "kind": PROCEDURE_KIND,
            "loop_id": loop_id,
            "reason": reason,
            "policy": policy,
            "base_policy": base,
            "old_action_kind": old_kind,
            "proposed_at": _iso(now_dt),
            "requires_user_approval": True,
        }
        if proc_row is not None:
            proc_meta["supersedes_procedure_id"] = proc_row["id"]
        evidence_message_id = message_id or loop.message_id
        evidence_quote = loop.quote
        if message_id:
            with self.store.transaction() as conn:
                row = conn.execute(
                    "SELECT content FROM episode_messages WHERE message_id = ?",
                    (message_id,),
                ).fetchone()
            if row is not None and row["content"]:
                evidence_quote = row["content"]
        procedure = self.procedures.propose_procedure(
            title_name,
            "当用户确认的未完成事项（open loop）进入跟进窗口，准备发送低风险主动动作之前。",
            body,
            evidence_message_id=evidence_message_id,
            evidence_quote=evidence_quote,
            sensitivity="normal",
            scope=self.scope,
            meta=proc_meta,
            source="open_loop_revision",
        )
        with self.store.transaction() as conn:
            conn.execute(
                "UPDATE open_loops SET pending_procedure_id = ?, updated_at = ? WHERE id = ?",
                (procedure.id, _iso(now_dt), loop_id),
            )
        return procedure

    def approve_procedure(
        self, procedure_id: str, *, now: Any = _UNSET
    ) -> Procedure:
        """批准草案后下一 tick 才使用；批准新版本时让上一修订版退役。"""
        now_s = _iso(self._now_dt(now))
        with self.store.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM procedures WHERE id = ? AND scope = ?",
                (procedure_id, self.scope),
            ).fetchone()
            if row is None:
                raise ValueError(f"procedure 不存在或不在当前 scope：{procedure_id}")
            meta = _json_load(row["meta"])
            if meta.get("kind") != PROCEDURE_KIND:
                raise ValueError("这不是 open loop procedure 修订草案")
            if row["status"] == PROCEDURE_ACTIVE:
                conn.execute(
                    "UPDATE open_loops SET pending_procedure_id = NULL, updated_at = ? "
                    "WHERE pending_procedure_id = ?",
                    (now_s, procedure_id),
                )
                return self.procedures.get_procedure(procedure_id, scope=self.scope)["procedure"]
            if row["status"] != PROCEDURE_DRAFT:
                raise ValueError("已退役/已拒绝的草案不能批准")
            previous_active = conn.execute(
                """SELECT * FROM procedures
                   WHERE scope = ? AND status = ? AND id != ?
                   ORDER BY updated_at DESC, id DESC""",
                (self.scope, PROCEDURE_ACTIVE, procedure_id),
            ).fetchall()
            for old in previous_active:
                if _json_load(old["meta"]).get("kind") == PROCEDURE_KIND:
                    self.procedures.retire_procedure(
                        old["id"], reason="superseded_by_open_loop_revision", scope=self.scope
                    )
            self.procedures.approve_procedure(procedure_id, scope=self.scope)
            conn.execute(
                "UPDATE open_loops SET pending_procedure_id = NULL, updated_at = ? "
                "WHERE pending_procedure_id = ?",
                (now_s, procedure_id),
            )
        result = self.procedures.get_procedure(procedure_id, scope=self.scope)
        assert result is not None
        return result["procedure"]

    def reject_procedure(
        self, procedure_id: str, *, reason: str = "draft_rejected", now: Any = _UNSET
    ) -> Procedure:
        now_s = _iso(self._now_dt(now))
        with self.store.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM procedures WHERE id = ? AND scope = ?",
                (procedure_id, self.scope),
            ).fetchone()
            if row is None:
                raise ValueError(f"procedure 不存在或不在当前 scope：{procedure_id}")
            meta = _json_load(row["meta"])
            if meta.get("kind") != PROCEDURE_KIND:
                raise ValueError("这不是 open loop procedure 修订草案")
            if row["status"] == PROCEDURE_ACTIVE:
                raise ValueError("已生效的 procedure 不能按草案拒绝；请走退役")
            if row["status"] == PROCEDURE_DRAFT:
                self.procedures.retire_procedure(procedure_id, reason=reason, scope=self.scope)
            conn.execute(
                "UPDATE open_loops SET pending_procedure_id = NULL, updated_at = ? "
                "WHERE pending_procedure_id = ?",
                (now_s, procedure_id),
            )
        result = self.procedures.get_procedure(procedure_id, scope=self.scope)
        assert result is not None
        return result["procedure"]

    # convenience alias used by callers that treat outcomes as feedback history.
    def submit_feedback(self, loop_id: str, kind: str, **kwargs: Any) -> OpenLoopOutcome:
        return self.feedback(loop_id, kind, **kwargs)
