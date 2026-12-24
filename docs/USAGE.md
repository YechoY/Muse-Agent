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
- `--plain` 使用旧纯文本 REPL：运行中可输入一行新消息，在下一个安全边界并入当前任务；不支持本节常驻终端的命令菜单、会话命令等交互式功能。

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
uv run python -m muse.memory.worker --max-jobs 1

# 可选：开启向量融合（config/muse.yaml 的 memory.use_vectors: true）后建索引
uv run python -m muse.memory.vectors index        # 只补没有向量的 active 记忆
uv run python -m muse.memory.vectors index --force

# 可读导出、快照与回滚（快照不包含派生向量；恢复后重建 FTS）
uv run python -m muse.memory.portable export --format markdown -o reports/memory-export.md
uv run python -m muse.memory.portable snapshot create --name handoff
uv run python -m muse.memory.portable snapshot list
uv run python -m muse.memory.portable snapshot restore <快照.json> --yes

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
- `memory_followup(memory_id, at)` 要求记忆为 active、时间晚于当前，同一记忆与时间只创建一次任务；到点后由 `muse-proactive tick` 按策略与审批执行。快照恢复是回滚：恢复旧值并重建 FTS。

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
