"""open loop 的确定性文本 / 日期 / 反馈解析。

这里只有纯函数与正则，不依赖 open loop 服务、存储、策略或通知器；
OpenLoopService 与外部调用方继续从 ``muse.memory.open_loops`` 使用这些入口。
"""

from __future__ import annotations

import re
from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo


def _iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat(timespec="seconds")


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
