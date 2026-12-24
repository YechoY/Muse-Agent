"""记忆的可读导出与本地快照 / 回滚。

快照格式是普通的 JSON 文件，不依赖进程内存：
- ``scope`` 为空：整库快照，恢复时替换整个记忆库；
- ``scope`` 非空：只包含该作用域，恢复时只替换这一个作用域。

向量索引是派生数据，不写入快照。恢复后会清掉旧向量，文本检索立即可用；
需要向量召回时运行 ``muse-memory-index`` 重建索引即可。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from muse.config import DATA_DIR
from muse.memory.contracts.models import (
    CATEGORY_ALIASES,
    STATUS_ACTIVE,
    MemoryItem,
    now_iso,
)
from muse.memory.storage.store import SqliteMemoryStore, get_store

SNAPSHOT_FORMAT = "muse-memory-snapshot"
SNAPSHOT_VERSION = 1

_CATEGORY_ORDER = ["profile", "preference", "fact", "event", "task", "procedure", "reflection"]
_CATEGORY_TITLES = {
    "profile": "Profile · 画像",
    "preference": "Preference · 偏好",
    "fact": "Fact · 事实",
    "event": "Event · 事件",
    "task": "Task · 待办 / 目标",
    "procedure": "Procedure · 做法",
    "reflection": "Reflection · 反思",
}


def default_snapshot_dir() -> Path:
    return Path(
        os.getenv("MUSE_MEMORY_SNAPSHOT_DIR")
        or (DATA_DIR / "memory" / "snapshots")
    )


def _scope_part(scope: str | None) -> str:
    return scope if scope is not None else "*"


def _selected(
    store: SqliteMemoryStore,
    *,
    scope: str | None = None,
) -> tuple[list[MemoryItem], list[dict[str, Any]]]:
    items = store.list(include_inactive=True, scope=scope)
    ids = {item.id for item in items}
    history = [row for row in store.history() if row.get("memory_id") in ids]
    return items, history


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".memory-snapshot-", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def snapshot_payload(store: SqliteMemoryStore, *, scope: str | None = None) -> dict[str, Any]:
    """构造快照载荷（不修改数据库）。历史行去掉自增 id，恢复时重建。"""
    items, history = _selected(store, scope=scope)
    histories = [
        {key: value for key, value in row.items() if key != "id"}
        for row in history
    ]
    return {
        "format": SNAPSHOT_FORMAT,
        "version": SNAPSHOT_VERSION,
        "created_at": now_iso(),
        "scope": scope,
        "counts": {"items": len(items), "history": len(histories)},
        "items": [item.to_dict() for item in items],
        "history": histories,
    }


def create_snapshot(
    store: SqliteMemoryStore | None = None,
    *,
    directory: str | Path | None = None,
    scope: str | None = None,
    name: str | None = None,
) -> Path:
    """把当前记忆写成快照文件，返回路径。写入是原子替换。"""
    target = store or get_store()
    out_dir = Path(directory) if directory is not None else default_snapshot_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    suffix = ""
    if name:
        cleaned = re.sub(r"[^\w.-]+", "-", name.strip(), flags=re.UNICODE).strip("-.")
        if cleaned:
            suffix = "-" + cleaned[:48]
    filename = f"memory-{stamp}{suffix}.json"
    path = out_dir / filename
    counter = 1
    while path.exists():
        path = out_dir / f"memory-{stamp}{suffix}-{counter}.json"
        counter += 1
    payload = snapshot_payload(target, scope=scope)
    _atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    return path


def list_snapshots(directory: str | Path | None = None) -> list[Path]:
    out_dir = Path(directory) if directory is not None else default_snapshot_dir()
    if not out_dir.exists():
        return []
    return sorted(out_dir.glob("memory-*.json"), key=lambda p: (p.stat().st_mtime, p.name), reverse=True)


def load_snapshot(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict) or data.get("format") != SNAPSHOT_FORMAT:
        raise ValueError("不是 Muse 记忆快照（format 不匹配）")
    if data.get("version") != SNAPSHOT_VERSION:
        raise ValueError(f"不支持的快照版本：{data.get('version')!r}")
    if not isinstance(data.get("items"), list):
        raise ValueError("快照缺少 items 列表")
    if not isinstance(data.get("history", []), list):
        raise ValueError("快照 history 不是列表")
    if data.get("scope") is not None and not isinstance(data.get("scope"), str):
        raise ValueError("快照 scope 非法")
    return data


def _validate_snapshot_items(
    items: list[Any],
    *,
    target_scope: str | None,
) -> list[MemoryItem]:
    parsed: list[MemoryItem] = []
    seen: set[str] = set()
    for raw in items:
        if not isinstance(raw, dict) or not raw.get("id") or not raw.get("content"):
            raise ValueError("快照中有缺少 id/content 的记忆条目")
        if target_scope is not None and raw.get("scope", "default") != target_scope:
            raise ValueError("快照条目与目标 scope 不一致")
        if raw["id"] in seen:
            raise ValueError(f"快照中有重复 id：{raw['id']}")
        seen.add(raw["id"])
        parsed.append(MemoryItem.from_dict(raw))
    return parsed


def restore_snapshot(
    path: str | Path,
    store: SqliteMemoryStore | None = None,
    *,
    scope: str | None = None,
) -> dict[str, Any]:
    """用快照替换当前记忆（整库或单个 scope）。

    - 快照自带 scope：只允许恢复到同一 scope，忽略/校验调用方 scope；
    - scope 快照：清空并重建该 scope；其它 scope 不动；
    - 整库快照（snapshot.scope 为 None）：默认整库恢复；传 scope 则只恢复该 scope。
    """
    target = store or get_store()
    if not isinstance(target, SqliteMemoryStore):
        raise TypeError("快照恢复目前需要 SqliteMemoryStore")
    data = load_snapshot(path)
    payload_scope = data.get("scope")
    if payload_scope is not None:
        if scope is not None and scope != payload_scope:
            raise ValueError(f"快照属于 scope={payload_scope!r}，不能恢复到 {scope!r}")
        target_scope = payload_scope
    else:
        target_scope = scope

    if target_scope is not None and (not isinstance(target_scope, str) or not target_scope.strip()):
        raise ValueError("scope 不能为空")

    selected_raw = data["items"]
    if target_scope is not None:
        selected_raw = [
            raw for raw in selected_raw if isinstance(raw, dict) and raw.get("scope", "default") == target_scope
        ]
    items = _validate_snapshot_items(selected_raw, target_scope=target_scope)
    item_ids = {item.id for item in items}
    history = [
        row
        for row in data.get("history", [])
        if isinstance(row, dict) and row.get("memory_id") in item_ids
    ]

    with target.transaction() as conn:
        if target_scope is None:
            conn.execute("DELETE FROM memory_history")
            conn.execute("DELETE FROM memory_embeddings")
            conn.execute("DELETE FROM memory_items")
            try:
                conn.execute("DELETE FROM sqlite_sequence WHERE name = 'memory_history'")
            except Exception:
                pass
        else:
            old_ids = [
                row[0]
                for row in conn.execute(
                    "SELECT id FROM memory_items WHERE scope = ?", (target_scope,)
                ).fetchall()
            ]
            affected_ids = sorted(set(old_ids) | item_ids)
            if affected_ids:
                marks = ",".join("?" for _ in affected_ids)
                conn.execute(f"DELETE FROM memory_history WHERE memory_id IN ({marks})", affected_ids)
                conn.execute(f"DELETE FROM memory_embeddings WHERE memory_id IN ({marks})", affected_ids)
            conn.execute("DELETE FROM memory_items WHERE scope = ?", (target_scope,))

        for item in items:
            target.add(item)
        for row in history:
            conn.execute(
                """INSERT INTO memory_history
                   (memory_id, action, field, before, after, reason, changed_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    row.get("memory_id"),
                    row.get("action") or "restored",
                    row.get("field"),
                    row.get("before"),
                    row.get("after"),
                    row.get("reason"),
                    row.get("changed_at") or now_iso(),
                ),
            )
        conn.execute("INSERT INTO memory_fts(memory_fts) VALUES('rebuild')")
    return {
        "restored_items": len(items),
        "restored_history": len(history),
        "scope": target_scope,
        "snapshot": str(path),
    }


def _bullets(text: str) -> str:
    return " ".join(str(text).splitlines()).strip()


def _format_item(item: MemoryItem) -> list[str]:
    lines = [f"### `{item.id}` {_bullets(item.content)}"]
    bits = [f"importance {item.importance}", f"confidence {item.confidence:.2f}", f"status `{item.status}`"]
    if item.subject:
        bits.append(f"subject `{item.subject}`")
    if item.expires_at:
        bits.append(f"expires {item.expires_at}")
    lines.append("- " + " · ".join(bits))
    if item.evidence:
        lines.append(f"- evidence: {_bullets(item.evidence)}")
    if item.superseded_by:
        lines.append(f"- superseded_by: `{item.superseded_by}`")
    if item.source:
        lines.append(f"- source: `{item.source}` · updated: {item.updated_at}")
    return lines


def _format_history(rows: Iterable[dict[str, Any]]) -> list[str]:
    lines: list[str] = []
    for row in rows:
        detail = []
        if row.get("field"):
            detail.append(f"field={row['field']}")
        if row.get("before") is not None:
            detail.append(f"before={row['before']!r}")
        if row.get("after") is not None:
            detail.append(f"after={row['after']!r}")
        if row.get("reason"):
            detail.append(f"reason={row['reason']}")
        tail = " · " + " · ".join(detail) if detail else ""
        lines.append(
            f"- {row.get('changed_at', '')} `{row.get('memory_id', '')}` "
            f"**{row.get('action', '')}**{tail}"
        )
    return lines


def export_markdown(
    store: SqliteMemoryStore | None = None,
    *,
    scope: str | None = "default",
    include_history: bool = True,
) -> str:
    """导出人可读的 Markdown。默认只导 default scope，保留所有状态供审计。"""
    target = store or get_store()
    items, history = _selected(target, scope=scope)
    active = [item for item in items if item.status == STATUS_ACTIVE]
    inactive = [item for item in items if item.status != STATUS_ACTIVE]

    lines = [
        "# Muse Memory Export",
        "",
        f"> scope: `{_scope_part(scope)}` · generated_at: {now_iso()} · active: {len(active)} · all: {len(items)}",
        "",
    ]
    if not items:
        lines.extend(["_（当前没有记忆）_", ""])
    known = [name for name in _CATEGORY_ORDER if any(item.category == name for item in active)]
    known += sorted({item.category for item in active} - set(known))
    for category in known:
        group = [item for item in active if item.category == category]
        lines.extend([f"## {_CATEGORY_TITLES.get(category, category)}", ""])
        for item in group:
            lines.extend(_format_item(item))
            lines.append("")

    if inactive:
        lines.extend(["## Inactive · 非活跃记录（仅供审计，不参与召回）", ""])
        for item in inactive:
            lines.extend(_format_item(item))
            lines.append("")

    if include_history and history:
        lines.extend(["## History · 变更历史", ""])
        lines.extend(_format_history(history))
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def export_jsonl(
    store: SqliteMemoryStore | None = None,
    *,
    scope: str | None = "default",
    include_history: bool = True,
) -> str:
    """逐行 JSON 的审计导出：memory 与 history 记录分别成行。"""
    target = store or get_store()
    items, history = _selected(target, scope=scope)
    lines: list[str] = []
    for item in items:
        lines.append(json.dumps({"record": "memory", **item.to_dict()}, ensure_ascii=False))
    if include_history:
        for row in history:
            lines.append(json.dumps({"record": "history", **row}, ensure_ascii=False))
    return "\n".join(lines) + ("\n" if lines else "")


# --------------------------------------------------------------------------- CLI


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="muse-memory", description="Muse 记忆导出 / 快照 / 回滚")
    parser.add_argument("--db", help="记忆库路径（默认使用配置的 data/memory/memory.db）")
    subs = parser.add_subparsers(dest="command", required=True)

    export = subs.add_parser("export", help="导出可读 Markdown 或 JSONL")
    export.add_argument("--format", choices=["markdown", "jsonl"], default="markdown")
    export.add_argument("--scope", default="default", help="作用域；传空字符串表示全部 scope")
    export.add_argument("--no-history", action="store_true")
    export.add_argument("-o", "--output", help="输出文件；缺省写到 stdout")

    snap = subs.add_parser("snapshot", help="快照管理")
    snap_subs = snap.add_subparsers(dest="snapshot_command", required=True)
    create = snap_subs.add_parser("create", help="创建快照（整库或单个 scope）")
    create.add_argument("--scope", help="只快照一个 scope（不传为整库）")
    create.add_argument("--name", help="可选文件名后缀")
    create.add_argument("--dir", dest="directory", help="快照目录（默认 data/memory/snapshots）")
    listing = snap_subs.add_parser("list", help="列出快照，新的在前")
    listing.add_argument("--dir", dest="directory")
    restore = snap_subs.add_parser("restore", help="用快照替换当前记忆")
    restore.add_argument("path")
    restore.add_argument("--scope", help="把整库快照恢复到某个 scope；不传则整库恢复")
    restore.add_argument("--yes", action="store_true", help="确认执行破坏性恢复")

    procedure = subs.add_parser(
        "procedure", help="程序记忆（SOP）：查看草稿 / 显式批准生效 / 退役"
    )
    proc_sub = procedure.add_subparsers(dest="procedure_command", required=True)
    plist = proc_sub.add_parser("list", help="列出当前 scope 中允许进入上下文的程序记忆")
    plist.add_argument("--scope", default="default")
    plist.add_argument(
        "--status", choices=["all", "draft", "active", "retired"], default="all"
    )
    plist.add_argument("--limit", type=int, default=50)

    pshow = proc_sub.add_parser("show", help="查看步骤、证据、链接与版本历史")
    pshow.add_argument("id")
    pshow.add_argument("--scope", default="default")

    ppropose = proc_sub.add_parser(
        "propose", help="用原文证据创建 draft（不会自动传给模型）"
    )
    ppropose.add_argument("name")
    ppropose.add_argument("when_to_use")
    ppropose.add_argument("body_md")
    ppropose.add_argument("--message-id", required=True)
    ppropose.add_argument("--quote", required=True)
    ppropose.add_argument("--sensitivity", default="normal")
    ppropose.add_argument("--scope", default="default")

    papprove = proc_sub.add_parser("approve", help="用户显式批准 draft → active")
    papprove.add_argument("id")
    papprove.add_argument("--scope", default="default")

    pretire = proc_sub.add_parser("retire", help="退役一条程序记忆（保留历史）")
    pretire.add_argument("id")
    pretire.add_argument("--reason", default="manual_retire")
    pretire.add_argument("--scope", default="default")

    precord = proc_sub.add_parser("record", help="记录一条 active 程序记忆的实际使用结果")
    precord.add_argument("id")
    precord.add_argument("--outcome", choices=["success", "failure"], required=True)
    precord.add_argument("--scope", default="default")
    return parser


def _close_store(store: SqliteMemoryStore, supplied_path: str | None) -> None:
    # --db 创建的临时实例由本命令负责关闭；默认单例关闭后在进程退出时自然回收。
    if supplied_path is not None:
        store.close()


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    store = SqliteMemoryStore(Path(args.db)) if args.db else get_store()
    try:
        if args.command == "export":
            scope = None if args.scope == "" else args.scope
            fn = export_jsonl if args.format == "jsonl" else export_markdown
            text = fn(store, scope=scope, include_history=not args.no_history)
            if args.output:
                out = Path(args.output)
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(text, encoding="utf-8")
                print(f"已导出 {out}")
            else:
                print(text, end="")
            return 0

        if args.command == "procedure":
            from muse.memory.evolution.procedures import ProcedureService
            from muse.memory.ingest.service import EvidenceRef

            service = ProcedureService(store, scope=args.scope)
            command = args.procedure_command
            if command == "list":
                status = None if args.status == "all" else args.status
                for procedure in service.list_procedures(
                    status=status, limit=args.limit
                ):
                    print(
                        f"{procedure.id}\t{procedure.status}\tv{procedure.version}\t"
                        f"{procedure.name}"
                    )
                return 0
            if command == "show":
                detail = service.get_procedure(args.id)
                if detail is None:
                    print(f"未找到程序记忆：{args.id}")
                    return 1
                payload = {
                    "procedure": asdict(detail["procedure"]),
                    "evidence": [asdict(ev) for ev in detail["evidence"]],
                    "links": [asdict(link) for link in detail["links"]],
                    "history": detail["history"],
                }
                print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
                return 0
            if command == "propose":
                procedure = service.propose_procedure(
                    args.name,
                    args.when_to_use,
                    args.body_md,
                    evidence=EvidenceRef(
                        message_id=args.message_id, quote=args.quote
                    ),
                    sensitivity=args.sensitivity,
                    source="cli:procedure_propose",
                )
                print(f"已创建草稿：{procedure.id}（v{procedure.version}）")
                return 0
            if command == "approve":
                procedure = service.approve_procedure(args.id)
                print(f"已生效：{procedure.id}（v{procedure.version}，{procedure.status}）")
                return 0
            if command == "retire":
                procedure = service.retire_procedure(args.id, reason=args.reason)
                print(f"已退役：{procedure.id}（{procedure.status}）")
                return 0
            if command == "record":
                procedure = service.record_outcome(
                    args.id, success=args.outcome == "success"
                )
                print(
                    f"已记录：{procedure.id} 成功 {procedure.success_count} / "
                    f"失败 {procedure.failure_count}"
                )
                return 0
            return 2

        if args.snapshot_command == "create":
            path = create_snapshot(
                store,
                directory=args.directory,
                scope=args.scope,
                name=args.name,
            )
            print(f"快照已创建：{path}")
            return 0

        if args.snapshot_command == "list":
            for path in list_snapshots(args.directory):
                print(path)
            return 0

        if args.snapshot_command == "restore":
            if not args.yes:
                data = load_snapshot(args.path)
                print(
                    f"将恢复快照 {args.path}（scope={data.get('scope') or '*'}, "
                    f"{len(data.get('items', []))} 条）并替换同范围当前记忆。加 --yes 确认执行。"
                )
                return 2
            result = restore_snapshot(args.path, store, scope=args.scope)
            print(
                f"已恢复 {result['restored_items']} 条记忆、"
                f"{result['restored_history']} 条历史（scope={result['scope'] or '*'}）。"
            )
            return 0
    finally:
        _close_store(store, args.db)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
