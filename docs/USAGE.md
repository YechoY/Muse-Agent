# 使用与配置

运行、配置、主动任务、RAG、插件/MCP、记忆命令与常用评测命令。指标口径见 [eval.md](eval.md)，记忆实现见 [MEMORY_DESIGN.md](MEMORY_DESIGN.md)。

## 1. 安装与对话

要求 Python 3.13+，推荐 [uv](https://docs.astral.sh/uv/)。

```bash
uv sync --all-groups
cp .env.example .env          # Windows: copy .env.example .env
# .env 只放密钥：必填 LLM_API_KEY；RAG 另需 RAG_EMBEDDING_API_KEY、RAG_RERANK_API_KEY；插件按需 API_PROVIDER_KEY
uv run muse                      # 常驻终端对话（TTY 下默认启用）
uv run muse --new work           # 新建命名会话
uv run muse -s work              # 继续已有会话
uv run muse --list-sessions      # 列出已保存会话
```

`uv run python main.py` 仍可用；非 TTY 环境会自动使用 `--plain` 的纯文本 REPL，也可手动指定。常驻终端使用 `prompt-toolkit==3.0.53`；升级后需在真实终端验证启动、发送、调整窗口宽度和退出。

常驻终端直接在当前终端运行，不进入全屏，也不覆盖终端背景；滚动、选中复制和搜索继续使用终端自身能力。回复流式输出，窗口宽度变化时会重新折行；思考过程、工具调用和结果可实时显示。

- `Enter` 发送，`Shift+Enter` 换行（无法识别 `Shift` 的终端可用 `Ctrl+J`）；`↑/↓` 在首行/末行时翻历史。输入 `/` 打开命令菜单，`↑/↓` 选择，`Tab` 补全，`Enter` 执行无参数命令或补全带参数命令。
- 回复过程中输入普通文本并回车会入队，在下一个安全边界并入当前任务。`Esc` 或 `/stop` 停止当前任务；运行中 `Ctrl+C` 同样会停止。空闲时 `Ctrl+C` 1.5 秒内按两次退出；`Ctrl+D`、`/exit` 或 `exit` 退出。
- `/help` 查看命令；`/sessions` 查看会话，`/resume <id>` 切换，`/rename <新id>` 重命名，`/new [id]` 新建，`/export [路径]` 导出 Markdown，`/delete <会话id>` 删除（按 `Enter` 或 `y` 确认，按 `Esc` 取消，不能删除当前会话）；`/status` 查看状态，`/thinking [on|off]` 开关思考过程，`/stop` 停止当前任务。`/retry` 把上一条用户消息填回输入框，编辑后按 `Enter` 重新发送；旧回复不会从终端回滚，历史不回退。
- 命令历史保存在 `data/cli_history.jsonl`，最多 200 条。`--hide-thinking` 可在启动时关闭思考过程显示；`NO_COLOR=1` 关闭颜色输出。
- `--plain` 使用旧纯文本 REPL：运行中可输入一行新消息，在下一个安全边界并入当前任务；运行中按 `Ctrl+C` 会先把取消信号交给正在运行的工具（`run_command` 据此终止整棵子进程树），再保存会话并退出；不支持本节常驻终端的命令菜单、会话命令等交互式功能。

`data/` 与 `reports/` 为本地数据目录，不入库；确定性单测不依赖它们。

### 配置分层

| 文件 | 放什么 | 是否入库 |
| --- | --- | --- |
| `.env` | 只有密钥（变量名见 `.env.example`） | 否 |
| `config/muse.yaml` | 模型名、base_url、超时与预算、检索参数、路径、记忆阈值、插件目录 | 是 |
| `plugins/*/plugin.yaml` | 单个插件的配置（能力列表、端点、超时、密钥变量名） | 是 |
| `prompts/SYSTEM_PROMPT.md` | 人格与工具使用规则 | 是 |

- 任意配置项可用环境变量覆盖，对应关系在 `src/muse/config.py` 的 `ENV_OVERRIDES`。`MUSE_CONFIG` 可指向另一份 YAML。
- 密钥只从环境变量读，不写进 YAML。
- 四个顶层记忆变量仍可直接覆盖：`MEMORY_TOP_K`、`MEMORY_USE_VECTORS`、`MEMORY_CONTEXT_MAX_CHARS`、`MEMORY_PINNED_TOP_N`；嵌套的 `memory.recall.quota.*`、`memory.recall.disclosure.*`、`memory.conflict.*`、`memory.reflection.*`、`memory.procedures.*` 的常用开关/模型/阈值也各有 `MEMORY_*` 覆盖项；其余直接改 YAML。不要同时在代码和 YAML 各写一份默认值。

### 本机命令执行（`run_command`，默认关闭）

内置工具 `run_command` 让交互式 CLI 里的 Muse 能真实执行本机命令（`git`、`python`、`pytest`、包管理器等，经系统 shell 执行；Windows 上默认经 PowerShell 解释）。**默认关闭，且默认不信任任何工作区**；模型不能替用户开启或写入信任。

**这不是沙箱。** 信任后命令以你当前用户的权限直接在本机运行：

- 可以读取或修改工作区以外的文件（其它项目、用户目录、系统里你有权限的一切）；
- 可以访问网络、启动其它程序；
- 能读取你当前用户可见的环境变量和配置（可能包含密钥）。Muse 的工具日志、错误信息和返回内容不会转储环境变量或配置，但**没有密钥隔离**；
- 参数 `cwd` 只是默认工作目录与基本参数校验，**不是权限边界**；Muse 不会宣称命令被限制在工作区或某个容器里。

开启与撤销（只面向交互式 CLI）：

1. 由你本人在 `config/muse.yaml` 把 `run_command.enabled` 改为 `true` 并重启 Muse。默认是 `false`，此时 `run_command` 一律拒绝。
2. 在常驻终端（`uv run muse`）输入 `/trust`：显示「这不是沙箱」的完整风险说明、总开关状态和当前工作区的信任状态。确认风险后输入 `/trust yes`，才会把**当前工作区路径**写入信任文件并持久化。`/trust list` 查看已信任路径；`/trust` 不会因为“用户已经开了总开关”就自动信任某个工作区。
3. 信任后，在这个交互式 CLI 里 `run_command` 直接执行，不再逐条询问。
4. `/untrust` 撤销当前工作区的信任并立即持久化：之后新发起的 `run_command` 会被拒绝（正在运行的命令用 `/stop` 终止）。信任绑定到规范化后的真实路径——换工作区、换路径都不会自动沿用。`--plain` 纯文本 REPL 沿用同一权限门，但不提供 `/trust` / `/untrust` 命令。

边界与约束：

- **只用于交互式 CLI + 已信任工作区**。主动任务、Open Loop 等后台路径不继承这份信任：它们沿用 `proactive.*` 策略（默认 `ask`），即使审批规则放行、或历史审批记录允许，没有交互式 `InteractiveToolGate` 给出的窄授权时 `run_command` 仍会拒绝执行。信任不是 `cap:execute` 级通配：插件、MCP 或其它声明了 `execute` 能力的工具不会因此被放行。
- 交互式 CLI 的每次工具调用先过 `interactive.*` 策略（`default_action` / `allow` / `ask` / `deny`，工具名或 `cap:<能力>` 规则；默认 `default_action: allow`，沿用旧行为）。策略为 `deny` 的工具直接拒绝；策略为 `ask` 的工具**不会被执行**——交互式 CLI 没有一次性批准界面，该次调用只返回“需要批准”的提示；策略为 `allow` 的 `run_command` 仍必须同时满足 `run_command.enabled: true` 且当前工作区被显式信任。其它工具（如 `write_file`）只受 `interactive.*` 策略约束，不因工作区被信任而改变。
- 参数：`command`（必填字符串，交给系统 shell 解释执行：Windows 上为 PowerShell，非 Windows 为 `/bin/sh`）；`cwd`（可选，默认当前工作区；相对路径按当前工作区解析，须存在且是目录）；`timeout_seconds`（可选，默认 `run_command.default_timeout_seconds`=60 秒；大于 `run_command.max_timeout_seconds`=300 秒的请求会被截断到上限并在结果里说明）；`mode`（可选，`"wait"` 为默认，`"detach"` 仅 Windows，用于打开独立窗口 / 常驻程序，见下一节）。命令非交互：stdin 关闭（DEVNULL），没有 TTY；需要交互输入的命令会读到 EOF 或失败。
- **Windows 默认 shell 是 PowerShell**：`mode="wait"` 与需要 shell 包装的 `mode="detach"` 都优先 PowerShell 7 的 `pwsh`（参数 `-NoLogo -NoProfile -NonInteractive`，不读用户 / 系统 profile），找不到 `pwsh` 才回退 Windows PowerShell 5.1 的 `powershell.exe`；两者都没有时拒绝执行，**不会静默回退 `cmd.exe`**。命令字符串原样作为单个 `-Command` 参数传入，不拼宿主机 shell 命令行；按 PowerShell 语法解释（管道、分号、引号、变量、多行、中文按 PowerShell 语义；`&&` 是 PowerShell 7 语法，在 5.1 下会报语法错误）。`git`、`python`、`pytest`、包管理器等真实程序可直接运行；`cmd` 内建命令需显式写 `cmd.exe /c ...`，例如 `cmd.exe /c dir`。Windows Store 版 `pwsh` 在 PATH 上是应用执行别名，会先解析到真实 `pwsh.exe` 再启动（用别名启动器会把真实进程放到 Job 之外，无法保证进程树清理）。
- **退出码与输出解码**：PowerShell 下命令成功（`$?` 为真）返回 0；命令失败（`$?` 为 false）时，若 `$LASTEXITCODE` 是非零整数就返回它，否则返回 1。显式的 `exit N` 直接返回 N，不会走到这段判断；原生命令正常结束时返回它自己的退出码。`$LASTEXITCODE` 是 PowerShell 的全局状态，会保留更早的原生命令留下的值：先前原生命令失败、随后 cmdlet 也失败时（例如 `cmd.exe /c exit 5; Write-Error "later-cmdlet-failure"`）返回的是先前的 5，不能据此区分最后失败的是原生命令还是 cmdlet——本工具不承诺 cmdlet 报错固定返回 1。只有当前没有非零 `$LASTEXITCODE` 的失败（如单独一个 `Write-Error`、命令不存在、`throw`）才返回 1。失败不会被报成成功。输出先按 UTF-8 解码，不是合法 UTF-8 时按系统首选编码解码并替换坏字节（中文 Windows 为 GBK/cp936）：PowerShell 7 和原生程序写出的 UTF-8 中文 / 符号按原样返回，只输出 GBK 的程序走回退解码。
- 超时、`/stop`、`Ctrl+C` 或退出时会终止整棵子进程树（`--plain` 中 `Ctrl+C` 同样如此：`_run_plain` 把每轮的取消事件传给 `run_agent`，捕获 `KeyboardInterrupt` 时先发出取消再保存会话退出）。Windows：子进程以 `CREATE_SUSPENDED` 启动并纳入 Job Object 后才恢复运行；超时/取消用 `TerminateJobObject` 结束整个 Job，命令正常结束后关闭 Job 也会结束仍留在后台的残留后代；无法创建或加入 Job Object 时拒绝执行，而不是运行一个无法清理的进程。POSIX：对独立进程组先 `SIGTERM`，宽限后 `SIGKILL`。命令自己脱离进程组（如 `setsid` 再 fork）时 POSIX 上无法追踪；Windows 上以 Job Object 为准。
- 非零退出码、超时、取消都如实返回为失败（不是成功）；stdout 和 stderr 分别保留、不丢失。返回给模型的输出受 `run_command.max_output_chars`（默认 4000）和 `agent.max_tool_chars` 共同约束：超长时保留开头和结尾、中间省略并给出截断提示（截断是提示信息，不代表命令成功或失败）。
- `run_command` 声明 `retry_safe=False`：失败或超时不会自动重试，也不会被重试逻辑当作可安全重放的调用。
- 返回与错误信息不附带环境变量、配置或密钥；但命令本身仍可读取你有权限访问的环境和文件，这是本机直接执行的固有权能，不是隔离。
- `run_tool` 对其它普通工具的超时仍只是“不再等待”，不保证中止其线程；这与 `run_command` 的进程树清理是两套机制。

### 打开独立窗口 / 常驻程序：`run_command(mode="detach")`（仅 Windows）

`run_command` 的默认模式 `mode="wait"` 会把命令放进带 `KILL_ON_JOB_CLOSE` 的 Windows Job Object，命令结束时（包括 `start "" wt -d ...` 这种返回 0 的情况）会连带结束它的后代，所以不能用它来“打开一个终端窗口”。需要独立窗口时用同一个工具的 `mode="detach"`；没有第二个终端工具，也不给 `start` / `wt` / `explorer` 开特例，不放宽 `mode="wait"` 或普通命令的后代清理。

- **可用条件与 `run_command(mode="wait")` 相同**：交互式 CLI、`run_command.enabled: true`、当前工作区已通过 `/trust yes` 显式信任，并经过交互式权限策略（`interactive.*`）。主动任务、Open Loop 以及 `cap:execute` 级通配不会让它自动可用；未授权、未启用或未信任时直接拒绝，不启动任何进程。`detach` 与 `wait` 共用同一个信任和授权，不单独审批。
- **只在用户明确要求“打开终端 / 窗口 / 文件夹 / 带界面的程序”，或明确要求把常驻进程交给用户接管时由模型调用**：不用于构建、测试或任何需要结果 / 退出码的普通命令（这些用 `mode="wait"`）。仍由 `command` 给出要启动的程序和参数；`cwd` 规则与 `wait` 相同（默认当前已信任工作区；也可以是工作区外路径——`cwd` 只是启动目录，不是权限边界）。`mode` 只接受 `"wait"`（默认）或 `"detach"`；`detach` 不接受 `timeout_seconds`（传了就是参数错误，不启动进程）。
- **启动方式**：第一个 token 能解析到程序（PATH 或显式路径）时不经 shell，直接启动该程序；否则（`.cmd` / `.bat`、无法解析到程序的 PowerShell 函数 / 别名 / 语法等）交给 shell 包装：与 `wait` 同一规则优先 `pwsh`，找不到才回退 `powershell.exe`（`-NoLogo -NoProfile -NonInteractive -Command ...`，不会回退 `cmd.exe`；此时 PID 是 PowerShell 包装层，不是它启动的程序或窗口的 PID）。`cmd.exe /c ...` 可作为命令显式写出。控制台程序用 `CREATE_NEW_CONSOLE` 得到自己的可交互控制台（不接 Muse 的 TTY，不捕获 stdout/stderr）；GUI 子系统程序（PE subsystem=2）不创建额外控制台，stdin/stdout/stderr 设为 DEVNULL（不接 Muse 的终端和管道，也不捕获）。所有 `detach` 进程带 `CREATE_NEW_PROCESS_GROUP | CREATE_BREAKAWAY_FROM_JOB`，**不加入 `run_command` 的 Job Object**。沿用当前用户环境；不捕获、也不返回它的输出或退出码。
- **独立于 Muse**：`detach` 进程不受 Muse 管理，不会因调用返回、工具超时、任务截止、`/stop`、`Ctrl+C` 或 Muse 退出而被结束，也不进入 `run_command` 正常结束时的 Job 清理。需要关闭时由用户自己关闭窗口或退出程序。
- **报告口径（不是成功确认）**：启动后只观察约 1 秒（`_DETACH_OBSERVE_SECONDS`）。观察窗口内以非零退出码退出 → 明确失败并报告退出码；以退出码 0 退出（例如请求交给了已有实例）→ 按失败返回，只报告“启动失败（无法确认持续运行）”，不声称已打开窗口；观察窗口结束时仍存活 → 返回 `[状态] 启动请求已发出（mode=detach，未确认持续运行）：观察 1.0s 内进程仍存活；无法确认它会持续运行，也无法确认窗口已经出现。...`。这表示启动请求已发出且当时尚未退出，**不是**已确认启动或成功：不保证窗口已打开，也不保证进程之后仍会持续运行——稍后才退出的一次性命令同样会先得到这个“无法确认”的报告（它退出后不会补报退出码）。探活本身失败（例如 `poll` 报错）→ 明确按“无法确认它是否存活”处理，不报告启动成功。返回里会说明 PID 对应哪一层进程（直接启动的程序 / PowerShell 包装层 `pwsh` 或 `powershell`）；如果这个可执行文件是启动器或应用执行别名，实际程序 / 窗口可能是它的子进程、PID 不同，本工具不做确认。`retry_safe=False`，失败不会自动重试。
- **同样不是沙箱**：`detach` 启动的程序拥有与你当前用户相同的权限（工作区外的文件、网络、环境变量），`cwd` 只决定启动目录；它之后运行什么不受 Muse 工具权限约束。

示例（模型调用形态）：用户明确说“打开一个终端”时，用 `run_command(command="powershell.exe -NoLogo -NoExit", mode="detach")` 或 `run_command(command="cmd.exe /k", mode="detach")`——这类应会保持运行，但工具只报告“启动请求已发出、观察约 1 秒内仍存活、无法确认持续运行或窗口已出现”，并不确认窗口真的打开。`wt.exe` / `start "" wt ...` 这类启动器通常把请求交给已有实例后立即以退出码 0 退出，本工具会按失败返回“无法确认持续运行”（窗口可能已经出现，但不能当作确认成功）；这不影响 `mode="wait"` 跑构建/测试。

相关配置（`config/muse.yaml`，通常只需改 `run_command.enabled`）：

| 配置项 | 默认 | 说明 |
| --- | --- | --- |
| `run_command.enabled` | `false` | 总开关；关闭时 `run_command` 一律拒绝 |
| `run_command.trust_file` | `data/run_command_trust.json` | 显式信任记录（相对项目根目录；JSON 含 `version` 与 `trusted_workspaces` 路径列表；由 `/trust yes` 写入、`/untrust` 更新） |
| `run_command.default_timeout_seconds` | `60` | 未指定 `timeout_seconds` 时的默认超时（秒） |
| `run_command.max_timeout_seconds` | `300` | 硬上限，不得小于默认超时；超出的请求被截断到该值 |
| `run_command.max_output_chars` | `4000` | 返回给模型的 stdout+stderr 字符预算 |
| `interactive.default_action` / `.allow` / `.ask` / `.deny` | `allow` / `[]` / `[]` / `[]` | 交互式 CLI 的工具策略（工具名或 `cap:<能力>`，同一层级 `deny` > `ask` > `allow`）；主动任务仍用 `proactive.*` |

## 2. 主动任务与持续跟进（Open Loop）

主动任务把长期目标、可执行任务、触发条件与审批记录放进 SQLite，由外部调度器（cron / systemd timer / 自定义循环）调用 `tick` 驱动。每个 `tick` 运行到期的任务，并将事件写入审计日志和 JSONL 通知。写文件、联网及未声明能力的插件默认进入待审批收件箱。

```bash
# 建一个长期目标和一个每小时的定时任务
uv run python -m muse.proactive goal add "整理我的 Agent 学习资料" --description "每周产出可复用的笔记"
uv run python -m muse.proactive task add <GOAL_ID> \
  --title "整理最新资料" --instructions "检查新资料，去重并写入笔记" \
  --trigger '{"type":"interval","every_seconds":3600}' --max-runs 10

# 跑一轮到期任务；在没有批准前不会执行副作用工具
uv run python -m muse.proactive tick

# 查看并处理需要授权的工具调用
uv run python -m muse.proactive inbox
uv run python -m muse.proactive approve <APPROVAL_ID>
uv run python -m muse.proactive tick

# 查看任务、审批与审计事件
uv run python -m muse.proactive show <TASK_ID>
uv run python -m muse.proactive events <TASK_ID>
```

触发器支持 `interval` 和 `once`（如 `{"type":"once","at":"2027-01-01T09:00:00+08:00"}`）；`condition` 使用已注册的命名谓词，可在 `muse.proactive.triggers` / `conditions` 注册新类型。`--approval-policy` 可切换策略，默认配置在 `proactive.*`：`allow: [cap:read, cap:memory_write]`，其余 `ask`。

运行中崩溃的 `running` 任务会转为 `blocked`；查看审计后可执行 `task retry`。`uncertain` 审批需要人工确认。

### Open Loop 持续跟进

Open Loop 用于个人承诺和未完成事项：从对话原文提出候选承诺，用户确认后才进入 `active`，之后在合适的时间窗口通过提醒、询问或草稿推进。它不新增长记忆 `kind`，也不自动执行有副作用的工具。对话运行时后台每 `memory.open_loops.tick_interval_seconds` 秒调用一次 `tick`；不是独立调度器，`--no-memory-worker` 或 `memory.open_loops.enabled=false` 时不启动。

```text
用户：明天下午3点前我会把周报发给老板
Muse：待确认承诺…… /loops confirm <candidate_id>
用户：/loops confirm <candidate_id>
Muse：已确认并持久化为 active open loop……

/loops list                         # 查看 active loop、待确认候选、待审批动作
/loops help                         # 全部子命令
/loops reschedule <id> 明天下午4点  # 显式改期
/loops history <id>                 # 看决策、动作、outcome 与 procedure 使用
/loops approve <action_id>          # 只有策略要求审批的待发动作才需这一步
/loops done <id>                    # 明确标记完成（动作已发出不等于完成）
```

- 对话中自然的明确反馈（如“完成了”“先不管”“改到明天下午3点”）会写回当前 scope 的 Open Loop；绑定持久化，重启后仍可接上最近已发出动作。若存在多个进行中事项或反馈含否定、条件、转述、疑问，Muse 会要求确认或用 `/loops done|ignore <loop_id>` 明确指定，不会静默改状态。
- 权限边界不变：`reminder / question / draft` 是低风险动作，但仍受 `PermissionPolicy`、`memory.open_loops.allowed_action_kinds`、`allowed_sensitivities`、静默时段、最小间隔和每 loop / 日 / tick 上限约束。策略要求审批时，必须执行 `/loops approve <action_id>` 才发出；`/loops deny <action_id>` 不发送，发出动作也不等于用户已完成。自然语言“批准了”不能代替审批命令。
- 配置集中在 `config/muse.yaml` 的 `memory.open_loops.*`：开关、可读敏感级、允许动作、时区、静默时段、提前量、无期限复查间隔、最小间隔、忽略退避、修订提案门槛、动作上限、对话内 tick 间隔，以及自然语言反馈可回溯最近已发出动作的小时数 `feedback_target_hours`（默认 168）。

## 3. RAG 语料与工具

RAG 用于特定知识问答：用户问到知识库收录的内容时，模型先调 `rag_search`，再依据片段回答并用 `[片段N]` 标注依据；没有命中就拒答。普通对话不触发检索。

```bash
# 把文本导入知识库
uv run python -m muse.rag.ingest --file data/corpus/sanguo.txt --collection sanguo --section-regex "^第[一二三四五六七八九十百零〇\d]+回"

# 更换向量模型后重建
uv run python -m muse.rag.ingest --file data/corpus/sanguo.txt --collection sanguo --replace

# 查看 / 删除知识库
uv run python -m muse.rag.ingest --list
uv run python -m muse.rag.ingest --info sanguo
uv run python -m muse.rag.ingest --delete sanguo
```

入库只支持 txt（可选 `--section-regex` 按章节切分，再按段落滑窗切块）；元数据含 `source` / `chunk_index` / `collection` 等字段。检索链是 BM25 + 可选向量召回 → RRF → rerank → 阈值拒答；阈值与对比结果见 [eval.md](eval.md)。

## 4. 插件与 MCP

```bash
# 查看已加载插件
uv run python -m muse.app.plugins_cli list
```

新增插件只需在 `plugins/<name>/` 放一个 `plugin.yaml` 和 `plugin.py`，说明工具名、参数和实现；启动时自动发现，单个插件加载失败只记错误，不影响启动。

**插件是扩展单位，MCP 是通信协议**：`plugins/mcp_client` 把外部 stdio server 的工具包装成 Agent 工具；`src/muse/mcp/` 只保留协议层 `client.py` 和一个用于测试的最小示例 server。加 server 时改 `plugins/mcp_client/plugin.yaml`：

```yaml
# plugins/mcp_client/plugin.yaml
settings:
  servers:
    - name: fs                # 命名空间；工具注册成 fs__<工具名>
      command: ["npx.cmd", "-y", "@modelcontextprotocol/server-filesystem", "data/workspace"]
      env:
        API_TOKEN: "${HOST_API_TOKEN}"   # 只写变量名，启动时从宿主环境变量展开
      timeout_seconds: 9      # 可选，默认 9
      cwd: data/workspace     # 可选，相对路径基于项目根
      enabled: true           # 可选，默认 true
```

- 启动时对每个 server 依次 `initialize` → `tools/list` → 包装成 Agent 工具；schema 由 server 提供，入参经 Pydantic 校验。
- 不同 server 的工具以 `<server>__` 前缀隔离；连不上/超时只记在插件的 `warnings`，其他 server 可用；插件卸载/重载会关闭子进程。
- 执行走正常超时；超时、断连、`isError` 都包装为 `FatalToolError`（外部工具可能有副作用，不鼓励盲目重试）。
- 传输方式为 stdio。

## 5. 记忆系统（v4）

数据模型、工具和配置见 [MEMORY_DESIGN.md](MEMORY_DESIGN.md)；这里列日常命令与使用方式。

```bash
# 手动推进到期的记忆任务（默认使用配置的 data/memory/memory.db）
uv run python -m muse.memory.ingest.worker --max-jobs 1

# 可选：开启向量融合（config/muse.yaml 的 memory.use_vectors: true）后建索引
uv run python -m muse.memory.storage.vectors index        # 只补没有向量的 active 记忆
uv run python -m muse.memory.storage.vectors index --force

# 可读导出、快照与回滚（仅记忆条目与历史；不含 Open Loop 与派生向量，恢复后重建 FTS）
uv run python -m muse.memory.evolution.portable export --format markdown -o reports/memory-export.md
uv run python -m muse.memory.evolution.portable snapshot create --name handoff
uv run python -m muse.memory.evolution.portable snapshot list
uv run python -m muse.memory.evolution.portable snapshot restore <快照.json> --yes

# 程序记忆（SOP）的命令由 muse-memory 子命令提供；先看 --help
uv run muse-memory procedure --help
```

- 模型面的 11 个工具：`memory_search` / `memory_get` / `memory_remember` / `memory_correct` / `memory_forget` / `memory_reflect` / `memory_consolidate` / `memory_followup` / `memory_relationship` / `memory_self_model` / `memory_procedure_propose`。
- 每条记忆有稳定 `id`、`kind`、单值主题键 `subject_key`、重要度、置信度、证据链、有效期、召回计数，以及 `active` / `disputed` / `superseded` / `expired` / `invalidated` 状态；原始 Episode 只增不改，写入/取代/争议/纠正/遗忘都留审计。
- `memory_search` 同时查语义记忆与原始对话（`kind=episode` 只查原文，`time_range` 按时间过滤），`memory_get` 看完整证据、链接、历史和 Episode 时间线；`memory_remember` 只接受当前用户原话作证据；`memory_correct` 写新版本不原地覆写；`memory_forget` 只软遗忘，不删 Episode 原文。`ttl_days>0` 到期自动不再召回，遗忘/到期沿 `derived_from` 递归 `invalidated`。`memory_consolidate` 结算到期并返回生效/争议数量、作业状态，不会自行编造总结。
- 关系投影：`memory_relationship(entity_key, query="", limit=8)` 按显式实体键（如 `person:小王`、`project:Muse`）和 `about` 链接，从事实源重建带证据的事实、可修订的评价、相关 Episode 摘要与旧值历史；`memory_self_model` 固定聚合 `self:muse`。两者都只读当前 scope 的 `normal` 记忆；评价保留 author 与时间。`memory_remember` / `memory_correct` / `memory_reflect` 可传 `entity_key`。
- 程序记忆（SOP）：`ProcedureService` 把有原文证据的流程保存为版本化 `draft`，经人工 `approve` 才 `active`，支持 revise/retire/record outcome；`memory_search(kind="procedure")` 或 `memory_get(proc_...)` 查生效流程。流程由显式调用起草，只作为建议，不自动执行。
- worker 消费 `extract_episode` / `resolve_scope` / `reflect_scope` 作业：抽取候选先校验封存原文 hash，再经 `MemoryService` 校验证据、去重、取代或争议判定；每个候选结果记在 `memory_candidates`。`resolve_scope` 将通过白名单与阈值校验的疑似冲突标为 `disputed`；`reflect_scope` 在跨独立 Episode 的证据检查通过后写入 `insight`。worker 在已注册类型间按到期时间公平认领，租约与退避可配置。可通过 `muse-memory-worker` 手动运行，CLI 启动和退出时有界推进；`muse --no-memory-worker` 关闭自动推进。
- 召回读取：system prompt 的 `build_memory_prompt` 与 `memory_search` 共用 `assemble_memory_context`。常驻画像只取 `identity/preference` 且 `importance>=4`；相关记忆按 FTS/词面、可选向量、激活分与证据强度竞争，按 `context_max_chars` 装入并记录 `dropped`；`disputed` 单列并要求先向用户澄清。默认只允许 `sensitivity=normal`，`private/local_only` 不进入默认上下文，也不发云端 embedding。自动召回按 `memory.recall.quota.*` 对类型/主题限流；默认只返回紧凑卡（`memory.recall.disclosure.*`，96 字，附 `memory_get` 提示），完整内容/证据/链接由 `memory_get` 取。显式 `memory_search` 不走自动召回配额。
- `memory_followup(memory_id, at)` 要求记忆为 active、时间晚于当前，同一记忆与时间只创建一次任务；到点后由 `muse-proactive tick` 按策略与审批执行。快照恢复是回滚：恢复旧值并重建 FTS；**快照只覆盖记忆条目与历史，不包含 Open Loop 的状态、候选、审批、动作、outcome，也不包含派生向量**。恢复后旧 Open Loop 可能仍引用已回滚的记忆或流程。

### 记忆配置位置

以下全部在 `config/muse.yaml`（除非另有说明）；当前默认以该文件和 `src/muse/config.py` 为准：

| 配置组 | 控制什么 |
| --- | --- |
| `memory.top_k` / `memory.use_vectors` / `memory.context_max_chars` / `memory.pinned_top_n` | 按需召回条数、可选向量、长期记忆字符预算、常驻画像上限 |
| `memory.recall.*` | 常驻画像规则、可读敏感级、FTS 候选数；`activation.*` / `relevance.*` / `ranking.*` 放激活分、相关性分、权重与冲突配额 |
| `memory.recall.quota.*` | 类型配额（identity=2 / preference=3 / fact=4 / insight=2 / appraisal=1）、每主题 2 席；`enabled=false` 关闭自动配额 |
| `memory.recall.disclosure.*` | 默认紧凑卡字数、`memory_get` 提示；`enabled=false` 返回完整内容 |
| `memory.extractor.*` | 抽取模型（留空跟 `llm.model`）与内容/消息/提示预算 |
| `memory.worker.*` | 租约秒数、退避基数、每次 drain 默认条数 |
| `memory.conflict.*` | 语义冲突审校开关/模型、候选数、置信度、可读敏感级、提示预算 |
| `memory.reflection.*` | 跨 Episode 反思开关/模型、每 N 次抽取触发、记忆/独立 Episode/置信度门槛与预算 |
| `memory.procedures.*` / `memory.recall.procedure_top_k` | SOP 开关、可读敏感级、证据/长度/搜索门槛与最多召回条数 |

### 写入与召回

- 事实写入有两条路径：模型主动调用 `memory_remember`；CLI 封存会话后由 `MemoryExtractor` 异步生成候选，候选仍经 `MemoryService` 校验；具体结果记在 `memory_candidates`。
- 自动抽取在启动、退出或手动运行 worker 时推进；`memory_consolidate` 执行到期结算与记忆体检。

## 6. 评测

评测数据、指标与全部复现命令见 [eval.md](eval.md)。日常回归运行 `uv run pytest -q`；评测报告写入 `reports/`。
