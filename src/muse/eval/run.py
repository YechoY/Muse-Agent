"""跑评测：每条任务独立会话、重复多轮，统计 pass^k 与 pass@k"""

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from muse.config import LLM_MODEL, PROJECT_ROOT
from muse.core.loop import run_agent
from muse.eval.tasks import TASKS, Task, reset
from muse.persona.muse import build_system_prompt

RUNS = 3
INDEX_HEAD = (
    "# 评测摘要\n\n"
    "每次 `python -m muse.eval.run` 跑完，最新一轮插在最上面；"
    "逐条回答与判定明细在同名 `.json` 里。\n\n"
)


def run_task(task: Task, runs: int = RUNS) -> dict[str, Any]:
    """同一条任务跑 runs 次，返回汇总结果"""
    results = []
    for _ in range(runs):
        reset()
        if task.setup:
            task.setup()

        messages = [
            {"role": "system", "content": build_system_prompt()},
            {"role": "user", "content": task.prompt},
        ]
        results.append(run_agent(messages))

    oks = []
    for r in results:
        try:
            oks.append(bool(task.check(r.reply)))
        except Exception:
            oks.append(False)

    return {
        "id": task.id,
        "pass_all": all(oks),      # pass^k：k 次全过，衡量可靠性
        "pass_any": any(oks),      # pass@k：至少一次过，衡量能力上限
        "passed": sum(oks),
        "runs": runs,
        "steps": sum(r.steps for r in results) / runs,
        "tokens": sum(r.prompt_tokens + r.completion_tokens for r in results) / runs,
        "replies": [r.reply for r in results],
    }


def _dump(rows: list[dict[str, Any]], out: Path) -> None:
    """每跑完一条就落一次盘：中途崩了也能看出跑到哪条、哪条开始不对"""
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")


def _block(rows: list[dict[str, Any]], runs: int, started: datetime, out: Path) -> str:
    """把一轮结果压成能一眼扫完的 Markdown"""
    total = len(rows)
    reliable = sum(1 for r in rows if r["pass_all"])
    capable = sum(1 for r in rows if r["pass_any"])
    lines = [
        f"## {started:%Y-%m-%d %H:%M} · {LLM_MODEL} · {runs} 轮",
        "",
        f"**pass^{runs} {reliable}/{total}**（可靠性，简历用这个）　"
        f"**pass@{runs} {capable}/{total}**（能力上限）　"
        f"平均步数 {sum(r['steps'] for r in rows) / total:.1f}　"
        f"平均 token {sum(r['tokens'] for r in rows) / total:.0f}",
        "",
        "| 任务 | 通过 | 步数 | token |",
        "|---|---|---|---|",
    ]
    for r in rows:
        mark = "✓" if r["pass_all"] else ("△" if r["pass_any"] else "✗")
        lines.append(
            f"| `{r['id']}` | {mark} {r['passed']}/{r['runs']} | {r['steps']:.1f} | {r['tokens']:.0f} |"
        )
    lines += ["", f"明细：`{out.name}`", ""]
    return "\n".join(lines) + "\n"


def update_index(rows: list[dict[str, Any]], runs: int, started: datetime, out: Path) -> Path:
    """把这一轮插到 reports/SUMMARY.md 顶部，新的一轮永远在最上面"""
    index = out.parent / "SUMMARY.md"
    block = _block(rows, runs, started, out)
    old = index.read_text(encoding="utf-8") if index.exists() else ""
    if "## " in old:
        head, rest = old.split("## ", 1)
        text = head + block + "## " + rest
    else:
        text = (old or INDEX_HEAD) + block
    index.write_text(text, encoding="utf-8")
    return index


def main() -> None:
    out_dir = PROJECT_ROOT / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    started = datetime.now()
    out = out_dir / f"{started:%Y-%m-%d_%H%M}.json"

    rows: list[dict[str, Any]] = []
    for task in TASKS:
        row = run_task(task)
        rows.append(row)
        _dump(rows, out)  # 逐条落盘
        mark = "✓" if row["pass_all"] else ("△" if row["pass_any"] else "✗")
        print(
            f"{mark} {row['id']:<16} {row['passed']}/{row['runs']}"
            f"  步数={row['steps']:.1f}  tokens={row['tokens']:.0f}"
        )

    total = len(rows)
    reliable = sum(r["pass_all"] for r in rows)
    capable = sum(r["pass_any"] for r in rows)
    print(f"\npass^{RUNS}   {reliable}/{total} = {reliable / total:.0%}   <- 可靠性，简历用这个")
    print(f"pass@{RUNS}   {capable}/{total} = {capable / total:.0%}   <- 能力上限")
    print(f"平均步数 {sum(r['steps'] for r in rows) / total:.1f}")
    print(f"平均 token {sum(r['tokens'] for r in rows) / total:.0f}")
    print(f"评测记录已存 {out}")
    print(f"摘要已更新 {update_index(rows, RUNS, started, out)}")


if __name__ == "__main__":
    main()