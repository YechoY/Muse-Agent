"""缪斯的人格配置：只描述'她是谁'，不写任何逻辑。

人格正文放在 prompts/SYSTEM_PROMPT.md，改提示词不用改代码。
这里只负责读文件，并在末尾追加长期记忆。
"""

from pathlib import Path

from muse.core.memory import build_memory_prompt

PROJECT_ROOT = Path(__file__).resolve().parents[3]
PROMPT_FILE = PROJECT_ROOT / "prompts" / "SYSTEM_PROMPT.md"

# 严格知识库模式：rag.strict_knowledge_only=true 时追加到系统提示词末尾。
# 目的是让“知识库没收录”的问题只拒答，不用模型自己的常识补充答案。
STRICT_KNOWLEDGE_PROMPT = """

【严格知识库模式（本次对话生效，优先级高于以上通用规则）】
- 用户询问具体知识或事实（人物、情节、概念、作品、历史、公司制度、产品资料等）时，必须先调用 rag_search 检索，不要直接凭记忆作答；不确定是否属于知识库范围时，也先检索一次再决定。
- 只能依据检索到的片段作答，并用 [片段N] 标注依据；片段不足以支撑结论时，直接说明知识库中没有相关资料。
- 检索不到相关内容、或片段与问题无关时，只说明知识库没有收录该内容、无法回答。不要补充任何库外的答案、猜测、替代说法或“仅供参考/据我所知”的相关内容，也不要根据问题涉及的知名作品自行展开解释。
- 本模式只约束知识类问答：时间、天气、文件、记忆等有对应工具可直接处理的请求，以及闲聊、个人信息、操作类请求，照常回答，不受此限。
"""


def load_system_prompt(path: Path | None = None) -> str:
    """读取 prompts/SYSTEM_PROMPT.md 的正文（去掉首尾空白）。"""
    target = path or PROMPT_FILE
    if not target.is_file():
        raise FileNotFoundError(
            f"找不到系统提示词文件：{target}。请在 prompts/SYSTEM_PROMPT.md 创建人格提示词"
        )
    text = target.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"系统提示词文件是空的：{target}")
    return text


def _memory_embedder():
    """配置开启向量检索时返回 embedding 客户端；关闭或配置缺失返回 None（纯 FTS 召回）"""
    try:
        import muse.config as cfg

        if not getattr(cfg, "MEMORY_USE_VECTORS", False):
            return None
        from muse.memory.vectors import current_embedder

        return current_embedder()
    except Exception:
        return None


def build_system_prompt(query: str = "", strict: bool | None = None) -> str:
    """返回完整的 system prompt：常驻画像 + （严格模式规则）+ 与 query 相关的长期记忆"""
    prompt = load_system_prompt()
    if strict is None:
        import muse.config as cfg

        strict = bool(getattr(cfg, "RAG_STRICT_KNOWLEDGE_ONLY", False))
    if strict:
        prompt = prompt + STRICT_KNOWLEDGE_PROMPT
    memory = build_memory_prompt(query, embedder=_memory_embedder())
    if not memory:
        return prompt
    return prompt + "\n\n" + memory
