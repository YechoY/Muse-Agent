"""把配置、存储、权限策略、AgentRunner 和通知端装配成默认引擎。

CLI 和未来的常驻调度器都调用这里，避免各自复制装配逻辑。需要换模型、
换触发条件、换通知渠道或测试替身时，可以直接构造 ProactiveEngine，
也可以传入覆盖参数。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Mapping

from muse.proactive.engine import ConditionPredicate, ProactiveEngine
from muse.proactive.notify import FileNotifier, Notifier, NullNotifier
from muse.proactive.runner import AgentTaskRunner, TaskRunner
from muse.proactive.store import ProactiveStore


def _resolve_project_path(raw: str | Path, project_root: Path) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else project_root / path


def build_engine(
    config: Any | None = None,
    *,
    db_path: str | Path | None = None,
    notify_path: str | Path | None = None,
    runner: TaskRunner | None = None,
    runners: Mapping[str, TaskRunner] | None = None,
    notifier: Notifier | None = None,
    conditions: Mapping[str, ConditionPredicate] | None = None,
    clock: Callable[..., Any] | None = None,
) -> ProactiveEngine:
    """装配默认引擎；返回的 ``engine.store`` 由调用方负责 close。"""
    from muse.config import PROJECT_ROOT, load_config
    from muse.core.policy import policy_from_config

    cfg = config or load_config()
    proactive_cfg = cfg.proactive
    resolved_db = (
        Path(db_path)
        if db_path is not None
        else _resolve_project_path(proactive_cfg.db_path, PROJECT_ROOT)
    )
    store = ProactiveStore(resolved_db)
    if runner is not None:
        agent_runner = runner
    else:
        policy = policy_from_config(proactive_cfg)
        agent_runner = AgentTaskRunner(store, policies={"default": policy})
    all_runners: dict[str, TaskRunner] = {"agent": agent_runner}
    if runners:
        all_runners.update(runners)

    if notifier is None:
        if notify_path is not None:
            notifier = FileNotifier(notify_path)
        elif db_path is not None:
            # 自定义数据库时不要把通知写到项目默认数据目录，除非显式指定。
            notifier = NullNotifier()
        else:
            notifier = FileNotifier(
                _resolve_project_path(proactive_cfg.notify_path, PROJECT_ROOT)
            )
    return ProactiveEngine(
        store,
        runners=all_runners,
        conditions=conditions,
        notifier=notifier,
        clock=clock,
        max_tasks_per_tick=proactive_cfg.max_tasks_per_tick,
    )
