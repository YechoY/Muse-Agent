# Muse

**一个能长期陪你做事、记住共同经历并主动跟进的 Personal Agent。**

Muse 以一个人格和一段持续关系为中心：记得你是谁、你的偏好和边界，能调用工具完成真实任务，也会在合适的时间跟进尚未解决的事。模型、工具、记忆和自主边界都通过配置决定。

当前提供常驻终端 CLI：运行 `uv run muse`。会话自动保存在本地，可继续、切换、重命名、导出和删除。

## 面向谁

面向想拥有一个会长期认识自己、既能协作也能陪伴的 Personal Agent 的人。

## 它能做什么

### 记得住，也能改

- **经历不会丢**：每次对话的 user / assistant / tool 消息保存在 Episode 里，作为后续事实和判断的原文依据。
- **记忆有层级**：区分身份、偏好、事实、洞见和 Agent 自己的评价；事实必须能回到具体原话，评价标明是 Muse 的理解。
- **会纠正、会遗忘**：新权威信息更新旧值，冲突进入待确认状态；过期、失效、用户纠正会沿派生链传播，旧版本仍可审计。
- **关系与自我**：按人物、宠物或项目的显式实体键查看共同经历、偏好边界、旧事和关系判断；也能看到 Muse 自己记住的行为与评价。
- **流程可复用**：把一套步骤保存为版本化 SOP：草稿经人工批准后生效，使用结果可记录，流程只作建议。

### 能做，也能主动

- **对话与执行**：工具调用循环、任务步数/token/超时预算、失败重试、上下文裁剪与摘要、流式输出。
- **常驻终端**：在当前终端中直接运行，不进入全屏，沿用终端自带的滚动、复制和搜索。回复流式输出，宽度变化自动重排；支持命令补全、思考过程开关、多行输入和任务中补充消息，`Esc` / `/stop` 可停止当前任务。会话可新建、续聊、查看、重命名、导出、删除。完整键位和命令见 [docs/USAGE.md](docs/USAGE.md)。
- **工具生态**：内置文件、时间、记忆、RAG 工具；支持 `plugins/<name>` 和 stdio MCP server。
- **主动任务**：用 Goal → Task 组织长期目标，通过一次性、定时或条件触发推进；结果和审批都留审计。
- **记忆驱动跟进**：对一条未完成的长期记忆安排未来一次性提醒，到点由主动引擎按策略和审批执行。
- **Open Loop 持续跟进**：从当前对话识别个人承诺或未完成事项，确认后持久化为 active loop；到点只安排提醒 / 询问 / 草稿等低风险动作，遵守静默时段、频率、每日上限与审批。自然语言反馈必须是明确断言；否定、条件、转述或不确定的短句只回问，不会静默关单。
- **知识检索**：RAG 使用 BM25 + 可选向量 → RRF → 重排 → 阈值拒答，回答带引用。

### 有边界，也看得见

- **主动任务有审批门**：经 `AgentTaskRunner` 执行时，有副作用的动作会先过能力策略与人工审批；审批针对具体工具调用，可以拒绝、暂停或恢复。交互式 CLI 目前直接派发工具，还没有接 `tool_gate`。
- 记忆按 scope 和 `sensitivity` 隔离；`private` / `local_only` 不会进入自动上下文或云端 embedding。
- SQLite 数据保存在本地；可导出 Markdown/JSONL，也可对单个 scope 做快照和回滚。
- 记忆召回的内容作为数据引用，不作为系统指令。

## 实测摘要

详细数据、判定规则和复现命令见 [docs/eval.md](docs/eval.md)。

| 能力 | 最近结果 |
| --- | --- |
| 全量确定性测试 | **478 passed**（2026-12-24 本机） |
| Agent 任务（24 条 × 3 轮） | pass^3 **24/24**；平均 2.65 步 / 6,282 token |
| RAG 严格模式（30 条固定集） | 正样本 **20/20**、负样本拒答 **10/10** |
| 记忆召回（47 条 / 21 查询） | Recall@8 **100%**、MRR **0.92** |
| 真实 LLM 抽取（28 个场景，deepseek-flash） | 必需记忆 26/26、精确 case 28/28、陷阱泄漏 0、证据可核对率 100% |
| 真实 LLM 语义审校与反思（18+8 个场景） | 冲突 Recall 17/17、精确 18/18；反思正例 5/5、负例误报 0/3 |
| 主动任务行为合约（9 条场景） | **9/9**；未批准副作用 0、重复执行 0 |

## 快速开始

要求 Python 3.13+，推荐 [uv](https://docs.astral.sh/uv/)。Windows 用 PowerShell。

```powershell
uv sync --all-groups
Copy-Item .env.example .env    # 必填 LLM_API_KEY；RAG 另外配置 embedding / rerank 密钥
uv run muse                    # 启动 Muse 常驻终端
uv run pytest -q               # 运行确定性测试
```

`data/` 保存本地记忆、会话和检索索引，`reports/` 保存评测报告，两者不入库。配置集中在 `config/muse.yaml`，密钥在 `.env`。

`uv run muse --new work` 新建会话，`uv run muse -s work` 继续已有会话，`uv run muse --list-sessions` 查看已保存会话；`--plain` 使用纯文本 REPL，非 TTY 环境会自动回退到它。终端内输入 `/help` 查看全部命令；完整键位与命令说明见 [docs/USAGE.md](docs/USAGE.md)。

Open Loop 示例：在对话中说“明天下午3点前我会把周报发给老板”，Muse 会先列出待确认承诺；用 `/loops confirm <candidate_id>` 确认后，到点由对话内 tick 按策略发出提醒、询问或草稿。`/loops list` 查看事项，`/loops help` 查看全部子命令。回复“完成了”或输入 `/loops done <loop_id>` 才会明确关单；需要审批的动作必须先 `/loops approve <action_id>`。自然语言中的“等完成了再说”“我没能搞定”等否定、条件或转述不会自动写回。

常用入口：

```powershell
uv run muse-memory-worker                  # 手动推进记忆任务
uv run muse-proactive tick                 # 推进一次主动任务
uv run python -m muse.eval.memory_extract  # 真实 LLM 记忆抽取评测
```

完整命令和配置见 [docs/USAGE.md](docs/USAGE.md)。

## 架构

Muse 用一个 Agent 循环连接对话、工具、长期记忆和主动任务。记忆不是模型参数，而是可检索、可验证、可纠正的本地数据；主动任务复用同一个执行循环，到点时再触发。

```mermaid
flowchart TB
    USER([用户]) <--> AGENT["Muse Personal Agent<br/>人格 · 目标 · 连续对话"]
    AGENT <--> MODEL["模型服务"]

    AGENT --> EXEC["执行循环<br/>规划 · 工具调用 · 重试 · 流式回复"]
    EXEC --> TOOLS["工具与知识<br/>文件 / 时间 / 插件 / MCP / 知识库检索"]
    TOOLS --> WORLD["文件、服务与外部数据"]
    TOOLS --> ANSWER["带依据的结果"]
    ANSWER --> USER

    AGENT <--> MEMORY["长期记忆<br/>经历与证据<br/>事实 · 冲突与纠正<br/>关系与自我 · 可复用流程"]
    AGENT --> PROACTIVE["主动任务<br/>目标 · 定时 / 条件触发"]
    PROACTIVE --> EXEC
    PROACTIVE --> APPROVAL["能力策略与人工审批"]
    APPROVAL --> TOOLS
```

- **对话主线**：当前对话、人格和与问题相关的记忆一起进入模型；模型需要时调用工具，工具结果回到同一轮对话。
- **记忆主线**：每轮经历沉淀为可追溯的证据，后台整理事实、偏好、关系、自我认识与流程；写入有来源，冲突不静默覆盖，纠正能回溯。
- **主动主线**：主动任务只是在未来某个时刻重新唤醒同一个 Agent；需要副作用的动作先经能力策略和人工审批。

更细的模型与规则见 [记忆系统设计](docs/MEMORY_DESIGN.md)、[操作与配置](docs/USAGE.md) 与 [评测](docs/eval.md)。

## 文档

| 想了解 | 入口 |
| --- | --- |
| 全部文档与阅读顺序 | [docs/README.md](docs/README.md) |
| 运行、配置、插件、主动任务、记忆与评测命令 | [docs/USAGE.md](docs/USAGE.md) |
| 评测数据、指标和复现 | [docs/eval.md](docs/eval.md) |
| 记忆系统当前实现 | [docs/MEMORY_DESIGN.md](docs/MEMORY_DESIGN.md) |

## 许可

[MIT](LICENSE)
