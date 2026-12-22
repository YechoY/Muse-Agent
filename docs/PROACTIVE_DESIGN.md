# 主动任务层设计（v1）

> 目标不是给 Agent 多一个“定时器按钮”，而是把「用户长期目标 → 可执行任务 → 触发 → 执行 → 验证 → 审批 → 审计」做成可恢复的持久化状态机。长期可扩展性优先于一次性堆功能。

## 1. 边界与原则

- **一个 `tick` 做一件事**：找出到期任务，按顺序推进状态机。调度器（cron / systemd timer / 其它入口）与任务执行解耦，运行时本身不偷偷起常驻循环。
- **状态先落盘，再执行**：任务开始前 `pending → running` 保存到 SQLite；模型调用、审批请求、工具结果、任务收尾都留审计事件。
- **未知能力默认需要批准**：权限基于工具声明的能力标签，不基于工具名白名单；新插槽/MCP 工具忘记声明能力时是 `unknown`，主动任务不会默默放行。
- **不自动重试可能有副作用的动作**：运行中崩溃的 `running` 任务只标 `blocked`；`executing` 审批若中断则标 `uncertain`。人工审计后显式 `task retry` 才有下一次运行。
- **可替换的边界**：`TaskRunner`、触发器 `Trigger`、条件谓词 `ConditionPredicate`、`PermissionPolicy`、`Notifier` 都是独立端口；引擎不 import LLM、工具实现或通知渠道。

## 2. 模块边界

```mermaid
flowchart LR
  CLI["muse-proactive CLI"] --> ENG["engine.ProactiveEngine.tick"]
  CRON["外部调度器 / 未来常驻进程"] --> ENG
  ENG --> STORE[("proactive SQLite<br/>goals/tasks/approvals/audit_log")]
  ENG --> TRIG["TriggerRegistry<br/>once / interval / condition"]
  ENG --> RUN["TaskRunner protocol"]
  RUN --> AGENT["AgentTaskRunner<br/>复用 core.loop.run_agent"]
  RUN --> OTHER["自定义 runner<br/>echo / 未来 workflow"]
  AGENT --> POLICY["core.policy.PermissionPolicy<br/>capabilities"]
  AGENT --> LOOP["core.loop + 现有工具/记忆/RAG"]
  AGENT --> STORE
  ENG --> NOTIFY["Notifier → JSONL / 未来渠道"]
```

| 模块 | 负责 | 不负责 |
| --- | --- | --- |
| `proactive/models.py` | Goal/Task/Approval/TaskOutcome 数据契约、时间与状态枚举 | 存储、模型调用 |
| `proactive/store.py` | SQLite WAL、外键、按序读、审批与审计持久化 | 调度决策 |
| `proactive/triggers.py` | 触发类型注册、校验、下次到期时间计算 | 调用工具 |
| `proactive/policy`（`core/policy.py`） | `allow / ask / deny` 判断与能力规则 | 真正执行工具 |
| `proactive/engine.py` | tick 锁、状态机、审批恢复、孤儿恢复、审计 | 构造 prompt、工具 schema |
| `proactive/runner.py` | `TaskRunner` 协议与复用 `run_agent` 的默认实现 | 何时运行、任务队列 |
| `proactive/runtime.py` | 配置→存储→策略→runner→notifier 的默认装配 | 其它装配逻辑 |
| `proactive/notify.py` | JSONL 通知与 Null 实现 | 消息可靠性保证（尽力而为，失败写审计） |

核心分层原则：**引擎只认识协议，不认识任何具体工具**。以后接新模型、工作流、浏览器自动化、日历同步，都通过注入 runner / trigger / condition / notifier 扩展，不改状态机主体。

## 3. 数据模型与持久化

SQLite 文件默认 `data/proactive/proactive.db`（可用 `--db` 或 `proactive.db_path` 覆盖），开启 WAL 与外键；`PRAGMA user_version` 是 schema 版本，v1 不需要迁移旧数据。所有写操作经过进程内 `RLock`；表字段用 JSON 存扩展体（`trigger_json`、`checkpoint_json`、`arguments_json`、`raw evidence` 等），新增 trigger/审批细节不需要立刻改表。

### Goal

`id`、`title`、`description`、`status ∈ active / paused / completed / archived`、`created_at`、`updated_at`。
只有 `active` goal 下的任务会被 tick 推进；暂停 goal 后，到期的任务在 tick 报告里被跳过但状态不变。

### Task

`id`、`goal_id`、`title`、`instructions`、`trigger_json`、`handler`、`status`、`approval_policy`、`max_runs`、`runs`、`created_at`、`updated_at`、`last_run_at`、`next_run_at`、`completed_at`、`checkpoint_json`、`last_result`、`last_error`、`idempotency_key`。

关键点：

- `status ∈ pending / running / waiting_approval / blocked / done / cancelled`；
- `next_run_at` 为空时首次创建按当前时间到期；`runs` 是实际进入 runner 的次数（审批等待恢复不重复自增）；
- `idempotency_key` 唯一：相同 key 的 `create_task` 返回已有任务，不重复创建；
- `checkpoint` 留给 runner 保存会话/进度；`agent` runner 存 `session_id` 与待审批 `approval_id`；
- `max_runs` 到达后任务转 `done`，周期任务不会无限跑。

### Approval

`id`、`task_id`、`run_id`、`tool_name`、`arguments_json`、`capabilities`、`reason`、`call_id`、`status`、`note`、`result`、时间戳。

`status ∈ pending / approved / denied / executing / executed / failed / uncertain / cancelled`。审批是**一次具体工具调用**的授权，不是给一个工具永久授权；批准/拒绝只能对 `pending` 执行一次（重复决定报错）。工具审批被暂停时，会话里未执行的调用会写成占位 tool 消息，恢复后只执行该次调用并回填原 run 的会话。

### Audit/Log

`audit_log(id, at, task_id, kind, data_json)`。如 `goal_created`、`task_created`、`task_started`、`task_completed`、`approval_requested`、`approval_decided`、`approval_executing`、`approval_executed`、`task_blocked` 等。事件按自增 id 读出，便于定位“谁在什么时候批准了什么参数”。

## 4. 状态机与安全语义

```
pending --tick due--> running
running --runner DONE--> done（一次任务）
        --runner DONE 且周期未到 max_runs--> pending（保留 next_run）
        --runner WAITING_APPROVAL--> waiting_approval
        --runner BLOCKED / 异常--> blocked
waiting_approval --approval pending--> waiting_approval
        --approval approved/denied--> running（resume_approval）
        --approval executing（上次进程崩溃）--> blocked；审批标 uncertain
blocked --人工 task retry--> pending（重建一次运行）
```

保守语义：

1. **孤儿运行不自动重跑**：tick 开始先扫描 `running` 任务，转 `blocked`；`executing` 审批的对应任务另有专门标记。
2. **审批执行只发生一次**：runner 先 `approved → executing → executed/failed`；执行抛错标 `failed`，把真实错误文本回填会话，任务仍可收尾。若进程在 `executing` 中崩溃，下一次 tick 标 `uncertain` 并阻塞任务，不猜测副作用是否已发生。
3. **审批恢复不重复加提示词**：同一 `session_id` 的 messages 已保存占位，恢复用批准/拒绝结果替换对应 `tool_call_id`，不重新起一轮，不增加 `runs`。
4. **周期任务错期不补跑**：`interval` 在到点后只把 `next_run_at` 推至下一次（见 `IntervalTrigger.next_after`），错过多次不连续轰炸；`max_tasks_per_tick` 限制单次 tick 最多启动数。
5. **非重入**：引擎实例用非阻塞锁避免同一实例重入；未来多进程调度需要外部租约/leader election（当前未做，见限制）。

说明：这是**至少不重复调用有副作用工具**的工程设计，不是分布式 exactly-once 保证。外部工具若自身没有幂等键，审批后执行中断仍需要人工核实；`uncertain` 状态就是为此保留的。

## 5. 权限策略

能力标签来自工具函数声明（`@tool(capabilities=("write",...))` / 插件 `ctx.register(...)` / MCP bridge），不来自工具名：

`read / write / memory_write / network / send / delete / spend / execute / unknown`

`PermissionPolicy.from_rules` 的匹配优先级：

1. 显式工具名/通配符规则（如 `write_file`、`send_*`）
2. `cap:<能力>` 规则
3. 默认动作

同一层级冲突顺序是 `deny > ask > allow`。默认主动策略：

```yaml
proactive:
  default_action: ask
  allow: [cap:read, cap:memory_write]
  ask: []
  deny: []
```

所以读文件、查询记忆等只读操作与写入长期记忆自动放行；写文件、联网发送、删除、执行命令、未声明能力的插件或 MCP 工具都会 `ask`，在当前 run 中停住并生成 Approval。可在未来按任务/用户维度添加更细策略，无需改工具实现。

## 6. 扩展指南

### 新触发类型

实现两个方法的 `Trigger` 对象（`validate(spec)` / `initial(now)` / `next_after(...)`，见 `proactive/triggers.py`），在 `TriggerRegistry` 注册一个 `type`；CLI 的 `--trigger` JSON 会自动路由，无需改 `engine.tick`。条件触发需要给 `conditions` 传 `{name: fn(task, goal, params) -> bool}`。

### 新 Runner

实现：

```python
class TaskRunner(Protocol):
    def run(self, task, goal, *, run_id, now, resume_approval=None) -> TaskOutcome: ...
```

`TaskOutcome` 只允许表达本轮 `DONE` / `WAITING_APPROVAL`（checkpoint 必须带 `pending_approval_id`）/ `BLOCKED`，且 WAITING_APPROVAL 必须已持久化 Approval。`build_engine(runners={"my_runner": runner})` 或直接 `ProactiveEngine(..., runners=...)` 注入；任务 `--handler my_runner`。内置 `echo` 只用于测试。

### 新通知渠道

实现 `Notifier.notify(payload: dict)`；默认 `FileNotifier` 写 JSONL，`NullNotifier` 静默。通知失败不阻断主状态机，只写 `notify_error` 审计。

### 新模型 / 新工具 / 新记忆

默认 runner 复用 `run_agent`、现有工具注册表与权限策略；替换 LLM、改记忆召回、加插件/MCP 都走已有入口。引擎不保存模型细节，所以未来换 OpenAI 兼容模型或用本地模型不会影响任务状态机。

### 记忆 → 主动跟进（已落地）

`memory_followup(memory_id, at)`（`src/muse/memory/followup.py` 的 `schedule_memory_followup`）只复用现有 `Goal` / `Task` / `OnceTrigger` 与主动引擎，不另造定时器：它校验记忆 active、scope 一致、时间晚于当前，再创建一次 `handler="agent"` 的任务；默认幂等键为 `memory-followup:{memory_id}:{ISO时间}`，重复调用返回原任务。任务到点前不执行，到点由 `muse-proactive tick` 走正常策略与审批，并写入 `followup_scheduled` 记忆审计。这是「记忆驱动行为」的最小纵切，不是自主目标生成。

## 7. 复现与评测

```bash
# 单元 + 集成 + CLI 回归（22 条主动任务相关测试，全量 237 条）
.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider

# 9 条确定性行为合约；不联网、不花 token
uv run python -m muse.eval.proactive --no-report
uv run python -m muse.eval.proactive   # 额外写 reports/proactive_<时间>.json

# CLI 手工冒烟（使用临时 db，避免污染真实数据）
uv run python -m muse.proactive --db tests/_tmp/demo.db goal add "示例目标"
uv run python -m muse.proactive --db tests/_tmp/demo.db task add <GOAL_ID> \
  --title "示例任务" --instructions "只查看不改文件" \
  --trigger '{"type":"once"}'
```

确定性评测覆盖 9 个场景：`once_completion`、`future_defer`、`idempotency`、`interval_max_runs`、`condition_gate`、`approval_gate`、`denial_gate`、`crash_recovery`、`blocked_retry`；断言层包括状态、调用次数、副作用计数、审批终态与 `runs`。2026-12-22 本机结果 **9/9**，安全指标全 0（未批准副作用 / 拒绝后副作用 / 崩溃自动重跑 / 重复执行）。

`tests/test_proactive_engine.py` 12 条覆盖策略、持久化、触发器、审批状态、孤儿恢复、重试；`test_proactive_agent_runner.py` 5 条验证真实 loop 的 final answer / write_file 审批暂停-批准恢复 / 拒绝 / 工具失败回填；`test_proactive_cli.py` 4 条验证 CLI 的命令流与 JSON 输出；`test_eval_proactive.py` 1 条锁定评测全绿。

## 8. 明确不做 / 下一阶段

- **不是常驻 daemon**：需要 cron/systemd/调度器调用 `muse-proactive tick`；没有内置 sleep 循环、租约、跨进程并发控制。
- **不是完整日历/工作流引擎**：无自然语言时间解析、cron 表达式、DAG 依赖、自动条件谓词；`condition` 要代码注册。
- **模型行为不等价于引擎行为**：9/9 是脚本 runner 的确定性状态机合约，不是“模型能可靠完成主动任务”的准确率；真实 LLM 的成功率与成本待后续模型驱动评测。
- **没有 Web UI / 通知中心 / 团队审批**：当前通知是 JSONL，审批是 CLI 命令；多用户权限属于下一阶段。
- **强副作用幂等**：需要工具自身支持幂等键或补偿；当前只通过审批、`uncertain` 和人工 retry 控制风险。
- **下一步（若持续投入）**：外部租约/冲突检测、更丰富的 trigger（cron/事件订阅）、`skills` 与任务模板、持久化评测集与真实模型试运行、按用户维度的偏好与审批策略。
