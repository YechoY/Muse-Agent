"""run_command 的结果结构与对模型上下文的限长格式化。"""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass
class CommandResult:
    exit_code: int | None
    stdout: str
    stderr: str
    timed_out: bool
    cancelled: bool
    duration_seconds: float
    cwd: str
    stdout_dropped_bytes: int = 0
    stderr_dropped_bytes: int = 0


# ---------------------------------------------------------------------------
# 结果格式化（限制总长度，保留开头 / 结尾与截断提示）
# ---------------------------------------------------------------------------


def _display_path(path: str | os.PathLike[str], limit: int = 220) -> str:
    text = str(path)
    if len(text) <= limit:
        return text
    head = limit // 3
    return text[:head] + "…" + text[-(limit - head - 1):]


def _clip_stream(text: str, budget: int) -> tuple[str, int]:
    """把一段文本裁剪到 budget 字符，保留开头和结尾；返回 (文本, 省略字符数)。"""
    if not text or budget <= 0:
        return "", len(text)
    if len(text) <= budget:
        return text, 0
    if budget < 120:
        head = budget // 2
        tail = budget - head
        return text[:head] + (text[-tail:] if tail else ""), len(text) - budget
    template = "\n...（省略约 {n} 个字符）...\n"
    marker = template.format(n=len(text))
    keep = budget - len(marker)
    if keep < 50:
        head = budget // 2
        tail = budget - head
        return text[:head] + text[-tail:], len(text) - budget
    head = keep * 6 // 10
    tail = keep - head
    omitted = len(text) - head - tail
    marker = template.format(n=omitted)
    out = text[:head] + marker + (text[-tail:] if tail else "")
    if len(out) > budget:
        tail = max(0, tail - (len(out) - budget))
        omitted = len(text) - head - tail
        marker = template.format(n=omitted)
        out = text[:head] + marker + (text[-tail:] if tail else "")
    return out, omitted


def _format_command_result(
    result: CommandResult,
    budget: int,
    *,
    requested_timeout: float,
    effective_timeout: float,
    clamped: bool,
) -> str:
    header_lines: list[str] = []
    if result.cancelled:
        header_lines.append("[状态] 已取消（已终止子进程树）")
    elif result.timed_out:
        header_lines.append(
            f"[状态] 超时（达到 {effective_timeout:.2f}s 上限，已终止子进程树）"
        )
    elif result.exit_code == 0:
        header_lines.append("[状态] 成功（退出码 0）")
    else:
        header_lines.append(f"[状态] 失败（退出码 {result.exit_code}）")
    header_lines.append(
        f"[退出码] {result.exit_code if result.exit_code is not None else '无'}"
    )
    header_lines.append(f"[耗时] {result.duration_seconds:.2f}s")
    header_lines.append(f"[工作目录] {_display_path(result.cwd)}")
    if clamped:
        header_lines.append(
            f"[超时上限] 请求 {requested_timeout:g}s 超过上限，已按 {effective_timeout:g}s 执行"
        )
    header = "\n".join(header_lines)

    stdout, stderr = result.stdout, result.stderr
    if not stdout and not stderr:
        return header + "\n（无输出）"

    note = (
        "[输出截断] 输出过长，已截断：仅保留开头和结尾，中间部分已省略"
        f"（单次最多返回约 {budget} 个字符）"
    )
    out_tag, err_tag = "[stdout]\n", "[stderr]\n"
    overhead = (
        len(header)
        + 1
        + len(note)
        + 1
        + (len(out_tag) if stdout else 0)
        + (len(err_tag) if stderr else 0)
        + 4
    )
    avail = budget - overhead
    if avail < 160:
        # 极小上限（如 200 字符）下的兜底：只保留首行状态、截断提示与合并输出的两端。
        base = f"{header_lines[0]}\n{note}\n"
        room = max(20, budget - len(base))
        combined = stdout + (("\n" + stderr) if stderr else "")
        body, _omitted = _clip_stream(combined, room)
        return base + body

    s_len, e_len = len(stdout), len(stderr)
    if s_len and e_len:
        if s_len + e_len <= avail:
            s_alloc, e_alloc = s_len, e_len
        else:
            e_alloc = min(e_len, max(60, avail // 3))
            s_alloc = min(s_len, max(40, avail - e_alloc))
            remaining = avail - s_alloc - e_alloc
            if remaining > 0:
                e_alloc = min(e_len, e_alloc + remaining)
                remaining = avail - s_alloc - e_alloc
                if remaining > 0:
                    s_alloc = min(s_len, s_alloc + remaining)
    elif s_len:
        s_alloc, e_alloc = min(s_len, avail), 0
    else:
        s_alloc, e_alloc = 0, min(e_len, avail)

    out_text, out_omitted = _clip_stream(stdout, s_alloc)
    err_text, err_omitted = _clip_stream(stderr, e_alloc)
    truncated = bool(
        out_omitted
        or err_omitted
        or result.stdout_dropped_bytes
        or result.stderr_dropped_bytes
    )
    parts: list[str] = []
    if out_text:
        parts.append(out_tag + out_text)
    if err_text:
        parts.append(err_tag + err_text)
    lines = [header]
    if truncated:
        lines.append(note)
    lines.append("\n".join(parts))
    report = "\n".join(lines)
    if len(report) > budget:
        report = report[:budget]
    return report
