"""插件协议：一个目录 = 一个插件。

目录结构（约定优于配置）::

    plugins/
      weather/
        plugin.yaml     # 元数据：id / name / version / description / tools / settings 默认值
        tools.py        # 用 @tool 注册工具（模块导入即注册），或
        plugin.py       # 定义 register(ctx)，用 ctx.register 编程式注册（可读配置）

一个目录里有 plugin.yaml 才会被当作插件；tools.py 与 plugin.py 至少有一个。
插件只通过宿主给的 PluginContext 注册工具、读自己的配置，不直接触碰注册表。

隔离约定：
- 加载失败（清单不合法、导入报错、工具重名/覆盖内置工具、声明了没注册）只记录在该插件的
  error 上，不影响其他插件与 Agent 启动；
- 失败时回滚该插件已经注册的工具，不留半成品；
- 工具在插件加载完成后才进入 Agent 的 tools 列表（loop 调 get_specs() 时已加载）。
"""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from muse.core.tool import ToolFunc, register_external_tool, register_tool, unregister_tool


class _ManifestModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    name: str = ""
    version: str = "0.1.0"
    description: str = ""
    enabled: bool = True
    requires: list[str] = Field(default_factory=list)
    tools: list[str] = Field(default_factory=list)
    allow_empty_tools: bool = False
    settings: dict[str, Any] = Field(default_factory=dict)


@dataclass
class PluginManifest:
    """plugin.yaml 的解析结果"""

    id: str
    name: str
    version: str
    description: str
    enabled: bool
    requires: list[str]
    tools: list[str]
    allow_empty_tools: bool
    settings: dict[str, Any]
    directory: Path

    @classmethod
    def load(cls, path: Path) -> "PluginManifest":
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        try:
            model = _ManifestModel.model_validate(raw)
        except ValidationError as exc:
            raise ValueError(f"{path}：插件清单校验失败\n{exc}") from exc
        return cls(
            id=model.id,
            name=model.name or model.id,
            version=model.version,
            description=model.description,
            enabled=model.enabled,
            requires=list(model.requires),
            tools=list(model.tools),
            allow_empty_tools=model.allow_empty_tools,
            settings=dict(model.settings),
            directory=path.parent,
        )


@dataclass
class PluginContext:
    """插件注册时能拿到的宿主能力（刻意保持最小）。

    插件通过它注册/注销工具、读自己的配置、找到自己的目录；
    宿主内部对象（注册表、config 模块）不直接暴露给插件。
    """

    plugin_id: str
    settings: dict[str, Any]
    directory: Path
    _register: Callable[..., Any] = field(repr=False)
    _register_schema: Callable[..., Any] = field(repr=False)
    _unregister: Callable[[str], None] = field(repr=False)
    _warn: Callable[[str], None] = field(repr=False)
    _closers: list[Callable[[], None]] = field(default_factory=list, repr=False)

    def register(
        self,
        func: ToolFunc | None = None,
        *,
        name: str | None = None,
        retry_safe: bool = True,
        capabilities: Any = None,
    ):
        """注册一个工具函数：`@ctx.register` 或 `ctx.register(fn, name=...)`"""
        def _apply(fn: ToolFunc) -> ToolFunc:
            self._register(
                fn, name=name, retry_safe=retry_safe, capabilities=capabilities
            )
            return fn

        return _apply if func is None else _apply(func)

    def unregister(self, name: str) -> None:
        self._unregister(name)

    def register_schema(
        self,
        *,
        name: str,
        description: str,
        parameters: dict[str, Any],
        handler: ToolFunc,
        model: type[BaseModel],
        retry_safe: bool = False,
        capabilities: Any = None,
    ) -> None:
        """注册一个 schema 不由函数签名推导的工具（例如 MCP server 提供的工具）。

        handler 收到的是已经过 model 校验的 kwargs；schema 原样进入 tools 列表。
        """
        self._register_schema(
            name, description, parameters, handler, model, retry_safe, capabilities
        )

    def warn(self, message: str) -> None:
        """记录一条不致命的问题（例如某个 MCP server 连不上），会显示在插件状态里。"""
        self._warn(message)

    def on_close(self, callback: Callable[[], None]) -> None:
        """注册清理回调：插件卸载/加载失败/重载时调用（关闭连接、子进程等）。"""
        self._closers.append(callback)


@dataclass
class LoadedPlugin:
    """一个已加载插件的运行态信息"""

    manifest: PluginManifest
    settings: dict[str, Any]
    tools: list[str] = field(default_factory=list)
    error: str = ""
    warnings: list[str] = field(default_factory=list)
    closers: list[Callable[[], None]] = field(default_factory=list)


class PluginLoader:
    """发现并加载插件目录；失败隔离、重名回滚、支持 reload。"""

    def __init__(self, dirs: list[Path], settings: dict[str, dict[str, Any]] | None = None):
        self.dirs = [Path(d) for d in dirs]
        self.settings = settings or {}
        self.plugins: dict[str, LoadedPlugin] = {}

    # ---------- 发现 ----------
    def discover(self) -> list[PluginManifest]:
        """扫描目录，返回所有 plugin.yaml 合法的插件清单（按目录顺序）。"""
        found: list[PluginManifest] = []
        seen: set[str] = set()
        for root in self.dirs:
            if not root.is_dir():
                continue
            for entry in sorted(root.iterdir()):
                manifest_path = entry / "plugin.yaml"
                if not entry.is_dir() or not manifest_path.is_file():
                    continue
                try:
                    manifest = PluginManifest.load(manifest_path)
                except ValueError as exc:
                    print(f"[plugins] 跳过 {entry.name}：{exc}")
                    continue
                if manifest.id in seen:
                    print(f"[plugins] 跳过 {entry.name}：插件 id 重复（{manifest.id}）")
                    continue
                seen.add(manifest.id)
                found.append(manifest)
        return found

    # ---------- 加载 ----------
    def load_all(self) -> list[LoadedPlugin]:
        for manifest in self.discover():
            self.load(manifest)
        return list(self.plugins.values())

    def load(self, manifest: PluginManifest) -> LoadedPlugin:
        if manifest.id in self.plugins:
            return self.plugins[manifest.id]
        merged = {**manifest.settings, **self.settings.get(manifest.id, {})}
        loaded = LoadedPlugin(manifest=manifest, settings=merged)
        self.plugins[manifest.id] = loaded
        if not manifest.enabled:
            loaded.error = "disabled"
            return loaded
        before = _snapshot_tools()
        try:
            self._activate(loaded, before)
        except Exception as exc:  # noqa: BLE001 - 插件失败不该拖垮 Agent
            loaded.error = f"{type(exc).__name__}: {exc}"
            self._close_loaded(loaded)
            self._rollback(before)
            for key in [k for k in sys.modules if k.startswith(f"muse_plugin_{manifest.id}_")]:
                sys.modules.pop(key, None)
            loaded.tools = []
        return loaded

    def _activate(self, loaded: LoadedPlugin, before: dict[str, Any]) -> None:
        manifest = loaded.manifest

        def _run(module_file: str) -> None:
            path = manifest.directory / module_file
            if not path.is_file():
                return
            spec_name = f"muse_plugin_{manifest.id}_{path.stem}"
            spec = importlib.util.spec_from_file_location(spec_name, path)
            if spec is None or spec.loader is None:
                raise ImportError(f"无法加载 {path}")
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec_name] = module
            spec.loader.exec_module(module)

        ctx = PluginContext(
            plugin_id=manifest.id,
            settings=loaded.settings,
            directory=manifest.directory,
            _register=lambda fn, name=None, retry_safe=True, capabilities=None: self._register(
                loaded, fn, name=name, retry_safe=retry_safe, capabilities=capabilities
            ),
            _register_schema=lambda name, description, parameters, handler, model, retry_safe=False, capabilities=None: (
                self._register_schema(
                    loaded, name, description, parameters, handler, model, retry_safe,
                    capabilities=capabilities,
                )
            ),
            _unregister=lambda name: self._unregister(name),
            _warn=loaded.warnings.append,
            _closers=loaded.closers,
        )
        # 先跑 tools.py（装饰器注册），再跑 plugin.py（register(ctx) 编程式注册）。
        for module_file in ("tools.py", "plugin.py"):
            _run(module_file)
            module = sys.modules.get(f"muse_plugin_{manifest.id}_{Path(module_file).stem}")
            register = getattr(module, "register", None)
            if module_file == "plugin.py" and callable(register):
                register(ctx)

        # 用加载前后的注册表快照算「本插件新增/覆盖的工具」
        after = _snapshot_tools()
        for name, entry in before.items():
            current = after.get(name)
            if current is None or current[1] is not entry[1]:
                raise ValueError(f"插件覆盖了已存在的工具：{name}")
        added = sorted(set(after) - set(before))
        loaded.tools = added
        if not added and not manifest.allow_empty_tools:
            raise ValueError("没有注册任何工具（tools.py 或 plugin.register(ctx) 至少提供一个）")
        declared = set(manifest.tools)
        if declared and not declared <= set(added):
            missing = ", ".join(sorted(declared - set(added)))
            raise ValueError(f"清单声明的工具没有注册：{missing}")

    def _register(
        self, loaded: LoadedPlugin, fn: ToolFunc, *, name=None, retry_safe=True, capabilities=None
    ):
        register_tool(
            fn, name=name or fn.__name__, retry_safe=retry_safe, capabilities=capabilities
        )

    def _register_schema(
        self,
        loaded: LoadedPlugin,
        name,
        description,
        parameters,
        handler,
        model,
        retry_safe=False,
        capabilities=None,
    ) -> None:
        spec = {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": parameters,
            },
        }
        register_external_tool(
            spec, handler, model, retry_safe=retry_safe, capabilities=capabilities
        )

    def _unregister(self, name: str) -> None:
        unregister_tool(name)

    def _rollback(self, before: dict[str, Any]) -> None:
        from muse.core.tool import _models, _retry_safe, _tools

        after = _snapshot_tools()
        for name in list(before) + [n for n in after if n not in before]:
            original = before.get(name)
            if original is None:
                if name in after:
                    unregister_tool(name)
            elif name not in after or after[name][1] is not original[1]:
                # 被插件覆盖的内置工具：原样恢复（spec / 函数 / 校验模型 / 重试标记）
                spec, func, model, retry_safe = original
                _tools[name] = (spec, func)
                _models[name] = model
                _retry_safe[name] = retry_safe

    # ---------- 卸载 / 重载 ----------
    def unload_all(self) -> None:
        for plugin_id in list(self.plugins):
            self.unload(plugin_id)

    def unload(self, plugin_id: str) -> bool:
        loaded = self.plugins.pop(plugin_id, None)
        if loaded is None:
            return False
        for name in loaded.tools:
            unregister_tool(name)
        loaded.tools = []
        self._close_loaded(loaded)
        return True

    @staticmethod
    def _close_loaded(loaded: LoadedPlugin) -> None:
        closers = list(loaded.closers)
        loaded.closers.clear()
        for closer in closers:
            try:
                closer()
            except Exception as exc:  # noqa: BLE001 - 清理失败不影响卸载
                loaded.warnings.append(f"清理失败：{type(exc).__name__}: {exc}")

    def reload(self) -> list[LoadedPlugin]:
        self.unload_all()
        return self.load_all()

    def summary(self) -> list[dict[str, Any]]:
        return [
            {
                "id": p.manifest.id,
                "version": p.manifest.version,
                "enabled": p.manifest.enabled and not p.error,
                "tools": p.tools,
                "error": p.error,
                "warnings": p.warnings,
                "path": str(p.manifest.directory),
            }
            for p in self.plugins.values()
        ]


def _snapshot_tools() -> dict[str, Any]:
    from muse.core.tool import _models, _retry_safe, _tools

    return {
        name: (spec, func, _models.get(name), _retry_safe.get(name, True))
        for name, (spec, func) in _tools.items()
    }


def default_plugin_dirs() -> list[Path]:
    import muse.config as cfg

    return [
        (Path(d) if Path(d).is_absolute() else cfg.PROJECT_ROOT / d)
        for d in cfg.CONFIG.plugins.dirs
    ]


_loader: PluginLoader | None = None


def load_plugins(force: bool = False) -> PluginLoader:
    """加载所有插件（进程内只做一次，除非 force）。失败插件只记录 error，不抛异常。"""
    global _loader
    import muse.config as cfg

    if _loader is not None and not force:
        return _loader
    if _loader is not None:
        _loader.unload_all()
    if not cfg.CONFIG.plugins.enabled:
        _loader = PluginLoader([], {})
        return _loader
    _loader = PluginLoader(default_plugin_dirs(), {})
    _loader.load_all()
    for loaded in _loader.plugins.values():
        if loaded.error:
            print(f"[plugins] 插件 {loaded.manifest.id} 未启用：{loaded.error}")
    return _loader


def get_loader() -> PluginLoader | None:
    return _loader


def list_plugin_summary() -> list[dict[str, Any]]:
    """命令行/调试:当前已加载插件的状态（未加载时返回空列表）。"""
    loader = get_loader()
    return loader.summary() if loader else []
