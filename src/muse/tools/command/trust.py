"""run_command 的工作区信任记录与用户可见的风险说明。

默认不信任；只有交互式 CLI 里用户通过 /trust yes 显式确认后才持久化。
信任按规范化后的工作区路径绑定，撤销或换工作区立即失效。
这不是沙箱：信任后命令以当前用户权限在本机执行，可读写工作区外文件、访问网络。
这里只负责存储、查询与说明，不参与工具授权决策。
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

from muse import config as muse_config
from muse.tools import files as files_tool

_TRUST_LOCK = threading.Lock()


# ---------------------------------------------------------------------------
# 工作区路径与持久化信任
# ---------------------------------------------------------------------------


def current_workspace() -> Path:
    """当前 CLI 会话的工作区（由 /workspace 或配置决定）。"""
    return Path(os.path.realpath(str(files_tool.WORKSPACE)))


def _canonical_workspace(value: str | os.PathLike[str]) -> str:
    p = Path(os.path.expanduser(os.fspath(value)))
    if not p.is_absolute():
        p = muse_config.PROJECT_ROOT / p
    try:
        return os.path.realpath(str(p))
    except OSError:
        return os.path.abspath(str(p))


def _trust_key(value: str | os.PathLike[str]) -> str:
    return os.path.normcase(_canonical_workspace(value))


def _trust_file_path() -> Path:
    raw = muse_config.CONFIG.run_command.trust_file
    p = Path(os.path.expanduser(raw))
    if not p.is_absolute():
        p = muse_config.PROJECT_ROOT / p
    return p


def trusted_workspace_paths() -> tuple[list[str], str | None]:
    """读取持久化的信任记录；返回 (规范化路径列表, 错误说明或 None)。"""
    path = _trust_file_path()
    if not path.exists():
        return [], None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return [], f"信任记录无法读取：{path}（{type(exc).__name__}）"
    if not isinstance(data, dict):
        return [], f"信任记录格式无效：{path}"
    raw = data.get("trusted_workspaces", [])
    if not isinstance(raw, list):
        return [], f"信任记录格式无效：{path}"
    result: list[str] = []
    for item in raw:
        if isinstance(item, str) and item.strip():
            result.append(_canonical_workspace(item))
    return result, None


def _write_trust_file(entries: list[str]) -> None:
    path = _trust_file_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    unique: list[str] = []
    seen: set[str] = set()
    for entry in entries:
        key = _trust_key(entry)
        if key in seen:
            continue
        seen.add(key)
        unique.append(_canonical_workspace(entry))
    payload = {
        "version": 1,
        "note": "由交互式 CLI 的 /trust 显式写入；信任绑定到下列工作区路径，不是沙箱。",
        "trusted_workspaces": sorted(unique),
    }
    temp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        temp.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        os.replace(temp, path)
    finally:
        try:
            if temp.exists():
                temp.unlink()
        except OSError:
            pass


def is_workspace_trusted(workspace: str | os.PathLike[str] | None = None) -> bool:
    """该工作区路径此刻是否被显式信任；每次都重新读盘，撤销立即生效。"""
    target = _trust_key(current_workspace() if workspace is None else workspace)
    entries, error = trusted_workspace_paths()
    if error:
        return False
    return any(_trust_key(entry) == target for entry in entries)


def trust_workspace(workspace: str | os.PathLike[str] | None = None) -> str:
    """显式信任一个工作区路径并持久化；返回规范化后的路径。"""
    target = _canonical_workspace(current_workspace() if workspace is None else workspace)
    with _TRUST_LOCK:
        entries, error = trusted_workspace_paths()
        if error:
            raise RuntimeError(f"{error}；未覆盖原记录")
        if not any(_trust_key(entry) == _trust_key(target) for entry in entries):
            entries.append(target)
        _write_trust_file(entries)
    return target


def revoke_workspace_trust(workspace: str | os.PathLike[str] | None = None) -> bool:
    """撤销某个工作区路径的信任并持久化；返回撤销前是否存在。"""
    target = _trust_key(current_workspace() if workspace is None else workspace)
    with _TRUST_LOCK:
        entries, error = trusted_workspace_paths()
        if error:
            raise RuntimeError(f"{error}；未修改信任记录")
        kept = [entry for entry in entries if _trust_key(entry) != target]
        changed = len(kept) != len(entries)
        if changed:
            _write_trust_file(kept)
    return changed


# ---------------------------------------------------------------------------
# 给用户 / CLI 看的状态与风险说明
# ---------------------------------------------------------------------------


def trust_risk_notice(
    workspace: str | os.PathLike[str] | None = None, *, granted: bool = False
) -> str:
    target = _canonical_workspace(current_workspace() if workspace is None else workspace)
    lines = [
        "这不是沙箱：信任后 run_command 以你当前用户的权限在本机直接运行命令。",
        "  · 可以读取或修改工作区以外的文件（其它项目、用户目录、系统里你有权限的一切）",
        "  · 可以访问网络、启动其它程序；Muse 不会把命令限制在工作区或某个容器里",
        "  · 命令能读取你当前用户可见的环境变量和配置（可能包含密钥），没有密钥隔离",
        "  · cwd 只是默认工作目录，不是权限边界；超时与返回给模型的输出都有上限",
        "  · 同一信任下 run_command 的 mode=\"detach\"（仅 Windows）可启动独立运行的程序 / 窗口 / 终端："
        "它不受 Muse 管理，不捕获输出，也不会随 Muse 退出而结束",
        f"  · 信任只绑定这个路径：{target}",
    ]
    if granted:
        lines.append("已显式信任该工作区。之后在本交互式 CLI 里，run_command 直接运行，不再逐条询问。")
        lines.append("run_command 的 wait / detach 两种模式共用这份信任，不需要逐条批准。")
        lines.append("撤销：/untrust（立即对新命令生效；正在运行的命令可用 /stop 终止）。")
    else:
        if not muse_config.CONFIG.run_command.enabled:
            lines.append(
                "run_command 当前未开启。启用步骤：1) 在 config/muse.yaml 写 "
                "run_command.enabled: true 并重启 Muse；2) 在这里执行 /trust yes 明确确认。"
            )
        else:
            lines.append("确认信任请输入：/trust yes（在此之前 run_command 会被拒绝）。")
    return "\n".join(lines)


def trust_status_text(workspace: str | os.PathLike[str] | None = None) -> str:
    cfg = muse_config.CONFIG.run_command
    target = _canonical_workspace(current_workspace() if workspace is None else workspace)
    entries, error = trusted_workspace_paths()
    trusted = bool(entries is not None and any(_trust_key(e) == _trust_key(target) for e in entries))
    lines = [
        f"run_command 总开关（config run_command.enabled）：{'已开启' if cfg.enabled else '未开启（默认）'}",
        f"当前工作区：{target}",
        f"当前工作区信任状态：{'已信任' if trusted and not error else '未信任'}",
    ]
    if error:
        lines.append(error)
    lines.append(trust_risk_notice(target, granted=trusted and not error))
    lines.append("查看已信任路径：/trust list；撤销当前工作区：/untrust")
    return "\n".join(lines)
