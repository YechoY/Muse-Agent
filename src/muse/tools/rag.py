"""把 RAG 检索层暴露成 Agent 工具：模型只拿到检索片段，自己组织回答"""

from threading import Lock
from typing import Any

from muse.core.capabilities import Capability
from muse.core.errors import FatalToolError, RetryableToolError
from muse.core.tool import tool
from muse.rag import retrieve as rag_retrieve
from muse.rag.db import list_collections

# 工具在 ThreadPoolExecutor 的 worker 线程里执行，主循环拿不到它的返回值；
# 这里用进程级缓冲把最近一次检索的诊断留给主循环写 trace（一次工具调用取一次）。
_diag_lock = Lock()
_pending_diagnostics: list[dict[str, Any]] = []


def _hit_brief(hit: dict[str, Any]) -> dict[str, Any]:
    return {
        "score": round(float(hit.get("score", 0.0)), 4),
        "text": (hit.get("text") or "")[:200],
        "source": hit.get("source", ""),
        "section": hit.get("section", ""),
        "chunk_index": hit.get("chunk_index"),
        "char_start": hit.get("char_start"),
    }


def build_retrieval_diagnostics(result: dict[str, Any]) -> dict[str, Any]:
    """从 retrieve() 的返回值里提炼可落 trace 的诊断字段：
    候选数、精排全量打分、过阈值保留/丢弃数、降级原因。
    老版本返回没有这些字段时全部给安全默认值（测试里的 fake retrieve 也走这里）。
    """
    hits = result.get("hits") or []
    reranked = result.get("reranked") or []
    return {
        "query": result.get("query", ""),
        "collection": result.get("collection", ""),
        "channels": result.get("channels") or [],
        "degraded": result.get("degraded") or [],
        "answerable": bool(result.get("answerable")),
        "reason": result.get("reason", ""),
        "min_score": result.get("min_score"),
        "threshold_applied": bool(result.get("threshold_applied", False)),
        "candidate_counts": result.get("candidate_counts") or {},
        "kept": result.get("kept", len(hits)),
        "dropped_by_threshold": result.get("dropped_by_threshold", 0),
        "hits": [_hit_brief(h) for h in hits],
        # 完整片段正文，供离线 LLM judge 判断上下文相关度/覆盖率（不进给模型的主链路）
        "contexts": [h.get("text") or "" for h in hits],
        "reranked": [
            {"rank": h.get("rank"), **_hit_brief(h)} for h in reranked
        ],
    }


def record_retrieval_diagnostics(result: dict[str, Any]) -> None:
    with _diag_lock:
        _pending_diagnostics.append(build_retrieval_diagnostics(result))


def take_retrieval_diagnostics() -> list[dict[str, Any]]:
    """取出自上次调用以来记录的所有诊断并清空缓冲"""
    with _diag_lock:
        items = list(_pending_diagnostics)
        _pending_diagnostics.clear()
    return items

def _format(result: dict[str, Any]) -> str:
    """把检索结果格式化成给模型看的文本块。

    注意：这里是纯格式化，不调用模型；拒答与否由 answerable/hits 决定，
    模型看到“无相关资料”的提示后应如实说明知识库中没有，而不是硬答。
    """
    lines = [f"问题：{result['query']}"]
    if result.get("collection"):
        lines.append(f"知识库：{result['collection']}")
    hits = result.get("hits") or []
    if not hits:
        threshold = result.get("min_score") or 0
        if threshold:
            lines.append(
                f"知识库中没有找到与该问题相关的内容（没有相关性分数 ≥ {threshold:.2f} 的片段）。"
                "请直接告诉用户知识库中没有相关资料，不要凭记忆编造答案。"
            )
        else:
            lines.append("没有检索到相关内容。请如实告诉用户知识库中没有相关资料，不要编造答案。")
        return "\n".join(lines)
    for i, hit in enumerate(hits, start=1):
        source = hit.get("source") or ""
        section = hit.get("section") or ""
        label = " / ".join(x for x in (source, section) if x)
        cite = f"（来源：{label}）" if label else ""
        lines.append(f"[片段{i}] score={hit['score']:.4f}{cite}\n{hit['text']}")
    lines.append(
        "以上片段按相关性从高到低排列。回答时请用 [片段N] 标注依据，"
        "只引用上面实际出现的编号；片段不足以回答时直接说明，不要补编。"
    )
    if result.get("degraded"):
        lines.append("（降级信息：" + "；".join(result["degraded"]) + "）")
    return "\n\n".join(lines)


@tool(retry_safe=True, capabilities=(Capability.READ,))
def rag_search(query: str, top_n: int = 3, collection: str = "") -> str:
    """检索本地知识库中的相关片段，用于回答基于知识库的问题。query 是要检索的问题或关键词；top_n 是返回片段数（1-10，默认 3）；collection 是知识库名，留空使用默认知识库（不确定有哪些可先调用 rag_list_collections）。返回片段带 [片段N] 编号，回答时用该编号标注引用；若返回“没有找到与该问题相关的内容”则说明知识库中没有相关资料，应如实告知用户。"""
    query = (query or "").strip()
    if not query:
        raise FatalToolError("query 不能为空")
    if not 1 <= top_n <= 10:
        raise FatalToolError(f"top_n 必须在 1 到 10 之间，当前是 {top_n}")
    collection = (collection or "").strip() or None
    try:
        result = rag_retrieve.retrieve(query, top_n=top_n, collection=collection)
    except Exception as exc:
        # 网络/云端错误值得重试；配置缺失或索引为空则重试也没用
        if isinstance(exc, (TimeoutError, ConnectionError)):
            raise RetryableToolError(f"知识库检索暂时不可用：{exc}") from exc
        if type(exc).__name__ == "NotFoundError":
            raise FatalToolError(f"知识库 {collection or '(默认)'} 不存在，可用 rag_list_collections 查看") from exc
        raise FatalToolError(f"知识库检索失败：{type(exc).__name__}: {exc}") from exc
    try:
        record_retrieval_diagnostics(result)
    except Exception:
        # 诊断只是观测，不能因为它写坏了就影响工具结果
        pass
    return _format(result)


@tool(capabilities=(Capability.READ,))
def rag_list_collections() -> str:
    """列出本地已有的知识库（名称 + 片段数），用于确认 rag_search 的 collection 参数"""
    rows = list_collections()
    if not rows:
        return "当前还没有任何知识库。"
    return "\n".join(f"{row['name']}\t{row['count']} chunks" for row in rows)
