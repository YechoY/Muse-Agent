"""由 LLM 驱动的记忆候选抽取。

抽取器只提出结构化候选，从不直接写语义记忆：每条候选都必须带可核对的
原文证据（message_id + quote），再由 worker 送进 ``MemoryService``，
经过正常校验和冲突处理后才能生效。
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from muse import config as muse_config
from muse.memory.contracts.entities import normalize_entity_key
from muse.memory.ingest.episodes import Episode, EpisodeMessage
from muse.memory.contracts.kinds import MEMORY_KINDS

EXTRACTABLE_KINDS = ("identity", "preference", "fact")
PROMPT_VERSION = "memory-extract-prompt.v2"
SCHEMA_VERSION = "memory-candidate.v1"
EXTRACTOR_VERSION = "muse.memory.extractor.llm.v2"


class ExtractionError(RuntimeError):
    """模型调用失败，或顶层 JSON 结构不可用。"""


@dataclass(frozen=True)
class EvidenceCandidate:
    message_id: str
    quote: str


@dataclass(frozen=True)
class ExtractionCandidate:
    kind: str
    content: str
    evidence: tuple[EvidenceCandidate, ...]
    subject_key: str | None = None
    importance: int = 3
    confidence: float = 0.8
    entity_key: str | None = None


@dataclass
class ExtractionBatch:
    """通过结构校验的候选，以及被结构检查拒绝的候选。"""

    candidates: list[ExtractionCandidate] = field(default_factory=list)
    rejected: list[dict[str, Any]] = field(default_factory=list)
    model: str = ""
    usage: dict[str, int] = field(default_factory=dict)
    prompt_version: str = PROMPT_VERSION
    schema_version: str = SCHEMA_VERSION
    extractor_version: str = EXTRACTOR_VERSION


EXTRACTION_SYSTEM_PROMPT = """\
你是 Muse-Agent 的长期记忆候选抽取器，只提出候选，不直接写记忆。

从提供的 user 原始消息里提取未来对话仍有用的长期信息，返回 JSON。
允许的 kind：
- identity：用户身份或稳定属性（例如常住城市、职业、称呼）
- preference：明确的偏好、习惯、厌恶或稳定的交流偏好
- fact：用户明确陈述、可核对的个人事实或稳定背景

规则：
1. 只依据 user 消息，不根据 assistant/tool 的话推断，不补写常识。
2. 每条候选必须至少带一条 evidence；message_id 必须是输入中的 id，
   quote 必须是该条 user 消息里的连续原文片段（可跨空白，但不要改字）。
3. content 用第三人称“用户……”表达，不得比原文更绝对；原文含糊就不抽取。
4. 不记录一次性任务、临时安排、闲聊、密码/密钥/银行卡等秘密，也不记录第三方隐私。
5. subject_key 只给同一 kind 下天然单值的槽位，用稳定小写英文，例如
   location.city、occupation.role、identity.preferred_name；
   多值偏好不要设 subject_key。
6. 可选 entity_key：只在内容明确关于原文中命名的某个人物、宠物、项目或
   组织时填写，用稳定小写键表示，如 person:小王、pet:团子、project:muse；
   不要猜昵称、不要推断未明说的关系、不要记录第三方隐私。关于用户本人
   或没有明确对象的记忆留空。只有明确陈述 Muse/助手自身时才用 self:muse。
7. importance 为 1..5 的整数，confidence 为 0..1 的数。只输出候选，
   不返回解释、Markdown 或思考过程。

输出格式：
{"candidates":[{"kind":"identity","content":"用户常住在成都",
  "subject_key":"location.city","importance":4,"confidence":0.9,
  "evidence":[{"message_id":"msg_xxx","quote":"我常住在成都"}]}]}
没有候选时输出 {"candidates": []}。
"""


def _ws(value: Any) -> str:
    return " ".join(str(value or "").split())


def _load_json_object(raw: str) -> Any:
    text = (raw or "").strip()
    if not text:
        raise ExtractionError("抽取模型返回空内容")
    # 模型有时会用 Markdown 代码围栏包住 JSON。不要尝试修复任意损坏的
    # JSON：让任务按重试处理，比猜测修复更安全。
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        try:
            return json.loads(text[start : end + 1])
        except (TypeError, ValueError):
            pass
    raise ExtractionError("抽取模型返回的不是合法 JSON")


def _normalize_subject_key(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("subject_key 必须是字符串或 null")
    key = _ws(value).lower()
    if not key:
        return None
    if len(key) > 100:
        raise ValueError("subject_key 超过 100 字符")
    # 槽位标识符不是自然语言。空格会在不同运行之间悄悄制造不同的冲突域，
    # 因此统一归一化为下划线。
    return re.sub(r"\s+", "_", key)


def _number_in(value: Any, *, default: Any, name: str, lo: float, hi: float) -> Any:
    if value is None:
        return default
    if isinstance(value, bool):
        raise ValueError(f"{name} 不合法")
    if isinstance(value, (int, float)):
        number = value
    else:
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} 不合法") from exc
    if not lo <= number <= hi:
        raise ValueError(f"{name} 必须在 {lo}..{hi} 之间")
    return number


def _validate_candidate(item: Any, messages_by_id: Mapping[str, EpisodeMessage]) -> ExtractionCandidate:
    if not isinstance(item, Mapping):
        raise ValueError("候选必须是 JSON 对象")
    kind = str(item.get("kind") or "").strip().lower()
    if kind not in EXTRACTABLE_KINDS or kind not in MEMORY_KINDS:
        raise ValueError(f"不支持的抽取 kind：{kind or '(空)'}")
    content = _ws(item.get("content"))
    if not content:
        raise ValueError("content 不能为空")
    max_content_chars = muse_config.CONFIG.memory.extractor.max_content_chars
    if len(content) > max_content_chars:
        raise ValueError(f"content 超过 {max_content_chars} 字符")
    subject_key = _normalize_subject_key(item.get("subject_key"))
    raw_entity_key = item.get("entity_key")
    entity_key = None
    if raw_entity_key not in (None, ""):
        try:
            entity_key = normalize_entity_key(raw_entity_key)
        except ValueError as exc:
            raise ValueError(f"entity_key 不合法：{exc}") from exc

    raw_importance = _number_in(
        item.get("importance"), default=3, name="importance", lo=1, hi=5
    )
    if int(raw_importance) != raw_importance:
        raise ValueError("importance 必须是整数")
    importance = int(raw_importance)
    confidence = float(
        _number_in(
            item.get("confidence"), default=0.8, name="confidence", lo=0.0, hi=1.0
        )
    )

    raw_evidence = item.get("evidence")
    if isinstance(raw_evidence, Mapping):
        raw_evidence = [raw_evidence]
    if not isinstance(raw_evidence, Sequence) or isinstance(raw_evidence, (str, bytes)):
        raise ValueError("evidence 必须是非空数组")
    evidence: list[EvidenceCandidate] = []
    seen_evidence: set[tuple[str, str]] = set()
    for raw_ref in raw_evidence:
        if not isinstance(raw_ref, Mapping):
            raise ValueError("evidence 元素必须是对象")
        message_id = str(raw_ref.get("message_id") or "").strip()
        original = messages_by_id.get(message_id)
        if original is None:
            raise ValueError(f"证据 message_id 不在本次抽取的 user 消息中：{message_id or '(空)'}")
        quote = _ws(raw_ref.get("quote"))
        if not quote:
            raise ValueError("证据 quote 不能为空")
        if quote not in _ws(original.content):
            raise ValueError("证据 quote 不是原消息中的可核对原文片段")
        evidence_key = (message_id, quote)
        if evidence_key in seen_evidence:
            continue
        seen_evidence.add(evidence_key)
        evidence.append(EvidenceCandidate(message_id=message_id, quote=quote))
    if not evidence:
        raise ValueError("至少需要一条证据")
    return ExtractionCandidate(
        kind=kind,
        content=content,
        subject_key=subject_key,
        entity_key=entity_key,
        importance=importance,
        confidence=confidence,
        evidence=tuple(evidence),
    )


def parse_extraction_response(
    raw: str,
    messages_by_id: Mapping[str, EpisodeMessage],
    *,
    model: str = "",
) -> ExtractionBatch:
    """解析模型 JSON 为候选；有问题的条目只记录，不写入记忆。"""
    data = _load_json_object(raw)
    if isinstance(data, list):
        raw_candidates = data
    elif isinstance(data, Mapping) and "candidates" in data:
        raw_candidates = data["candidates"]
    else:
        raise ExtractionError("抽取结果缺少 candidates 数组")
    if not isinstance(raw_candidates, list):
        raise ExtractionError("抽取结果的 candidates 必须是数组")

    batch = ExtractionBatch(model=model)
    seen: set[tuple[str, str, str | None, str | None]] = set()
    for index, item in enumerate(raw_candidates):
        try:
            candidate = _validate_candidate(item, messages_by_id)
        except ValueError as exc:
            batch.rejected.append({"index": index, "reason": str(exc)})
            continue
        key = (
            candidate.kind,
            candidate.content,
            candidate.subject_key,
            candidate.entity_key,
        )
        if key in seen:
            batch.rejected.append({"index": index, "reason": "同一次抽取中的重复候选"})
            continue
        seen.add(key)
        batch.candidates.append(candidate)
    return batch


def _eligible_user_messages(messages: Sequence[EpisodeMessage]) -> list[EpisodeMessage]:
    # local_only 消息绝不能通过 LLM 调用离开本机。已封存的情节可能混合
    # 不同敏感级别的消息；只发送可用的消息，并且只允许引用这些消息。
    return [
        message
        for message in messages
        if message.role == "user"
        and message.sensitivity != "local_only"
        and _ws(message.content)
    ]


def _prompt_payload(episode: Episode, messages: Sequence[EpisodeMessage]) -> dict[str, Any]:
    """为一次模型调用选择有大小上限、按时间有序的用户消息尾部。"""
    extractor_cfg = muse_config.CONFIG.memory.extractor
    selected: list[dict[str, str]] = []
    total = 0
    for message in reversed(messages):
        content = message.content[: extractor_cfg.max_message_chars]
        entry = {
            "message_id": message.message_id,
            "occurred_at": message.effective_time,
            "content": content,
        }
        size = len(json.dumps(entry, ensure_ascii=False))
        if selected and total + size > extractor_cfg.max_prompt_chars:
            break
        selected.append(entry)
        total += size
    selected.reverse()
    return {"episode_id": episode.id, "messages": selected}


def build_extraction_messages(
    episode: Episode, messages: Sequence[EpisodeMessage]
) -> list[dict[str, str]]:
    payload = _prompt_payload(episode, _eligible_user_messages(messages))
    return [
        {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": "请从下面的原始用户消息中抽取记忆候选：\n"
            + json.dumps(payload, ensure_ascii=False),
        },
    ]


class MemoryExtractor:
    """默认的 LLM 抽取器；任何提供 ``extract`` 方法的对象都能替换它。

    注入点：``client`` 可接受 OpenAI 兼容客户端（测试沿用 Agent loop 的
    FakeClient 约定）；``model`` 可单独指定更便宜的抽取模型。对象是惰性
    构造的，在第一次抽取前不会读取配置或访问网络。
    """

    def __init__(
        self,
        client: Any | None = None,
        *,
        model: str | None = None,
        prompt_version: str = PROMPT_VERSION,
        schema_version: str = SCHEMA_VERSION,
        extractor_version: str = EXTRACTOR_VERSION,
    ) -> None:
        self._client = client
        self._model = model
        self.prompt_version = prompt_version
        self.schema_version = schema_version
        self.extractor_version = extractor_version

    @property
    def client(self) -> Any:
        if self._client is None:
            from muse.llm import client as default_client

            self._client = default_client
        return self._client

    @property
    def model(self) -> str:
        if self._model is None:
            self._model = (
                muse_config.CONFIG.memory.extractor.model.strip()
                or muse_config.CONFIG.llm.model
            )
        return self._model

    def extract(
        self, episode: Episode, messages: Sequence[EpisodeMessage]
    ) -> ExtractionBatch:
        """调用模型并返回通过校验的候选（从不写入记忆）。"""
        visible = _eligible_user_messages(messages)
        if not visible:
            return ExtractionBatch(
                model=self.model,
                prompt_version=self.prompt_version,
                schema_version=self.schema_version,
                extractor_version=self.extractor_version,
            )
        prompt_messages = build_extraction_messages(episode, visible)
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=prompt_messages,
                temperature=0,
            )
            raw = response.choices[0].message.content
        except ExtractionError:
            raise
        except Exception as exc:
            raise ExtractionError(f"抽取模型调用失败：{exc}") from exc
        if not isinstance(raw, str) or not raw.strip():
            raise ExtractionError("抽取模型返回空内容")
        batch = parse_extraction_response(raw, {m.message_id: m for m in visible}, model=self.model)
        usage = getattr(response, "usage", None)
        if usage is not None:
            for field_name in ("prompt_tokens", "completion_tokens", "total_tokens"):
                value = getattr(usage, field_name, None)
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    batch.usage[field_name] = int(value)
        batch.prompt_version = self.prompt_version
        batch.schema_version = self.schema_version
        batch.extractor_version = self.extractor_version
        return batch


def describe_extractor(extractor: Any) -> dict[str, str]:
    """尽力收集抽取器版本信息，供任务结果和审计日志记录。"""
    return {
        "class": type(extractor).__name__,
        "model": str(getattr(extractor, "model", "") or ""),
        "prompt_version": str(getattr(extractor, "prompt_version", PROMPT_VERSION)),
        "schema_version": str(getattr(extractor, "schema_version", SCHEMA_VERSION)),
        "extractor_version": str(getattr(extractor, "extractor_version", EXTRACTOR_VERSION)),
    }
