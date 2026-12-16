"""插件命令：只读展示已加载插件与工具，供调试和部署自检。

用法::

    python -m muse.app.plugins_cli list
"""

from __future__ import annotations

import argparse
import json

from muse.core.loop import load_plugins  # noqa: F401  确保内置工具与插件已加载
from muse.core.plugins import get_loader
from muse.core.tool import get_specs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="muse-plugins", description="Muse 插件管理")
    parser.add_argument("command", choices=["list"], help="list: 列出已加载插件和工具")
    parser.add_argument("--json", action="store_true", help="输出 JSON")
    args = parser.parse_args(argv)

    loader = get_loader()
    if loader is None:
        print("没有插件加载器（plugins.enabled = false）")
        return 0
    rows = loader.summary()
    tools = sorted(spec["function"]["name"] for spec in get_specs())

    if args.json:
        print(json.dumps({"plugins": rows, "tools": tools}, ensure_ascii=False, indent=2))
        return 0

    if not rows:
        print("（没有加载任何插件）")
    for row in rows:
        status = "启用" if row["enabled"] else f"未启用（{row['error'] or 'disabled'}）"
        print(f"- {row['id']} {row['version']}  [{status}]  {row['path']}")
        if row["tools"]:
            print(f"    工具：{', '.join(row['tools'])}")
        for warning in row.get("warnings", []):
            print(f"    提示：{warning}")
    print(f"\n当前注册工具（{len(tools)}）：{', '.join(tools)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
