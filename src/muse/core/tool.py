import inspect
from concurrent.futures.thread import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
from typing import Any, Callable, Iterable, get_type_hints
from muse.core.capabilities import CAPABILITY_ATTR, Capability, normalize_capabilities
from pydantic import BaseModel, ValidationError, create_model

from muse.config import TOOL_TIMEOUT
from muse.core.errors import InvalidArgumentError, RetryableToolError, FatalToolError

_TYPE_MAP = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object"
}

ToolFunc = Callable[..., Any]

# 工具名 -> (给模型看的说明schema, 真正要执行的函数)
_tools: dict[str, tuple[dict[str, Any], ToolFunc]] = {}
# 工具名 -> Pydantic 模型类
_models: dict[str, type[BaseModel]] = {}

_retry_safe: dict[str, bool] = {}

_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="tool")

def _build_model(func: ToolFunc) -> type[BaseModel]:
    """从函数签名造一个 Pydantic 模型，用于运行时校验入参"""
    hints = get_type_hints(func)
    fields: dict[str, Any] = {}
    for name, param in inspect.signature(func).parameters.items():
        anno = hints.get(name, str)
        if param.default is inspect.Parameter.empty:
            fields[name] = (anno, ...)
        else:
            fields[name] = (anno, param.default)
    return create_model(f"{func.__name__.title()}Args",**fields)


def build_spec(func: ToolFunc, name: str | None = None) -> dict[str, Any]:
    """从函数签名、类型注解和 docstring 生成 tool schema"""
    hints = get_type_hints(func)
    doc = inspect.getdoc(func) or ""
    title = doc.split("\n",1)[0].strip()

    properties: dict[str, Any] = {}
    required: list[str] = []
    for param_name, param in inspect.signature(func).parameters.items():
        py_type = hints.get(param_name, str)
        properties[param_name] = {"type": _TYPE_MAP.get(py_type, "string")}
        if param.default is inspect.Parameter.empty:
            required.append(param_name)

    return {
        "type": "function",
        "function": {
            "name": name or func.__name__,
            "description": title,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required
            }
        }
    }


def tool(
    func: ToolFunc | None = None,
    *,
    retry_safe: bool = True,
    capabilities: Iterable[Capability | str] | Capability | str | None = None,
):
    """注册工具。retry_safe=False 表示有副作用；capabilities 是策略判断用的能力标签。"""
    def register(fn: ToolFunc) -> ToolFunc:
        _tools[fn.__name__] = (build_spec(fn), fn)
        _models[fn.__name__] = _build_model(fn)
        _retry_safe[fn.__name__] = retry_safe
        if capabilities is not None:
            setattr(fn, CAPABILITY_ATTR, normalize_capabilities(capabilities))
        return fn

    if func is None:
        return register
    return register(func)


def register_tool(
    func: ToolFunc,
    *,
    name: str | None = None,
    retry_safe: bool = True,
    capabilities: Iterable[Capability | str] | Capability | str | None = None,
) -> ToolFunc:
    """严格注册一个工具：名字已存在就抛 ValueError，不静默覆盖。

    插件加载器走这条路径（内置 @tool 装饰器保持覆盖语义，兼容测试里重复定义）。
    """
    tool_name = name or func.__name__
    if tool_name in _tools:
        raise ValueError(f"工具已存在：{tool_name}")
    _tools[tool_name] = (build_spec(func, name=tool_name), func)
    _models[tool_name] = _build_model(func)
    _retry_safe[tool_name] = retry_safe
    if capabilities is not None:
        setattr(func, CAPABILITY_ATTR, normalize_capabilities(capabilities))
    return func


def register_external_tool(
    spec: dict[str, Any],
    func: ToolFunc,
    model: type[BaseModel],
    *,
    retry_safe: bool = False,
    capabilities: Iterable[Capability | str] | Capability | str | None = None,
) -> None:
    """注册 schema 由外部提供的工具（如 MCP server），不走函数签名反射。

    名字已存在就抛 ValueError，不静默覆盖；插件加载器会把这类工具一起回滚。
    """
    tool_name = spec["function"]["name"]
    if tool_name in _tools:
        raise ValueError(f"工具已存在：{tool_name}")
    _tools[tool_name] = (spec, func)
    _models[tool_name] = model
    _retry_safe[tool_name] = retry_safe
    if capabilities is not None:
        setattr(func, CAPABILITY_ATTR, normalize_capabilities(capabilities))


def has_tool(name: str) -> bool:
    """工具名是否已经被注册（内置或插件）"""
    return name in _tools


def unregister_tool(name: str) -> None:
    """移除一个已注册工具；不存在时什么都不做（插件回滚与测试清理用）"""
    _tools.pop(name, None)
    _models.pop(name, None)
    _retry_safe.pop(name, None)


"""    
旧版，仅作复习参考
def tool(func: ToolFunc) -> ToolFunc:
    '把一个函数注册成工具，schema 从签名和 docstring 自动生成'
    _tools[func.__name__] = (build_spec(func), func)
    _models[func.__name__] = _build_model(func)
    return func

def tool(spec: dict[str, Any]) -> Callable[[ToolFunc], ToolFunc]:
    '把一个函数注册成工具'
    def decorator(func: ToolFunc) -> ToolFunc:
        # 模型tool_calls示例：[ChatCompletionMessageFunctionToolCall(id='call_98ed03df5a064a6c99af59aa', function=Function(arguments='{}', name='get_time'), type='function', index=0)]
        name = spec["function"]["name"]
        _tools[name] = (spec, func)
        return func

    return decorator
对应
@tool({
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "读取 workspace 内某个文本文件的内容",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "相对路径，例如 'notes/todo.md"
                }
            },
            "required": ["path"]
        }
    }
})
"""


def get_specs() -> list[dict[str, Any]]:
    """所有工具的说明书，直接传给API的tools参数"""
    return [spec for spec, _ in _tools.values()]

def get_func(name: str) -> ToolFunc:
    """按名字取出要执行的函数。裸接口，不校验参数，只给测试和调试用"""
    return _tools[name][1]


def run_tool(name: str, arguments: dict[str, Any], timeout: float | None = None) -> Any:
    """校验入参后执行工具；参数不合法时抛 InvalidArgumentError，超时按副作用区分

    timeout 默认用 TOOL_TIMEOUT；任务级超时可以让调用方传入更小的剩余时间。
    注意：超时只是不再等待结果，已经在线程里运行的函数无法被 Python 强行中止。
    """
    if name not in _tools:
        raise InvalidArgumentError(f"未知工具：{name}（可用工具：{', '.join(sorted(_tools))}）")
    _, func = _tools[name]
    model = _models.get(name)
    if model is None:
        raise FatalToolError(f"工具 {name} 没有注册入参模型")
    limit = TOOL_TIMEOUT if timeout is None else min(timeout, TOOL_TIMEOUT)
    try:
        parsed = model(**arguments)
    except ValidationError as exc:
        detail = ";".join(
            f"{'.'.join(str(x) for x in e['loc'])} : {e['msg']}"
            for e in exc.errors()
        )
        raise InvalidArgumentError(f"参数不合法（{detail}）") from exc

    # exclude_unset：只把调用方真正给出的参数交给工具函数，
    # 其余交给函数自己的默认值（对 MCP 工具也意味着不往 server 发 null）
    kwargs = parsed.model_dump(exclude_unset=True)
    future = _executor.submit(func, **kwargs)
    try:
        return future.result(timeout=limit)
    except FuturesTimeout as exc:
        future.cancel()
        if _retry_safe.get(name, True):
            raise RetryableToolError(
                f"{name} 超过 {limit:.1f} 秒没有返回，可以换个办法再试"
            ) from exc
        raise FatalToolError(
            f"{name} 超过 {limit:.1f} 秒没有返回，而且它有副作用"
            "当前状态未知。不要重试，先确认它到底改成了什么样"
        ) from exc
