# Muse

**能长期认识你、记住共同经历，并在合适的时候继续做事的 Personal Agent。**

Muse 是本地优先的个人 Agent，当前入口是常驻终端 CLI。它通过工具完成任务，把对话沉淀为有证据、可纠正的长期记忆，并对用户确认过的未完成事项持续跟进。目前处于 Alpha。

## 快速开始

要求 Python 3.13+，推荐 [uv](https://docs.astral.sh/uv/)。Windows 使用 PowerShell。

```powershell
uv sync --all-groups
Copy-Item .env.example .env    # 必填 LLM_API_KEY；RAG 另配 embedding / rerank 密钥
uv run muse
```

数据在 `data/`，配置在 [config/muse.yaml](config/muse.yaml)，密钥在 `.env`。运行 `uv run muse --help` 或输入 `/help` 查看入口与命令；完整说明见 [docs/USAGE.md](docs/USAGE.md)。

## 它能做什么

- **长期记忆**：原始 Episode 不改写；事实、偏好、关系等记忆带证据、有效期与版本。纠正可追溯，冲突不静默覆盖，失效沿派生链传播；程序记忆以版本化 SOP 保存，人工批准后生效。
- **关系与自我**：按人物、宠物或项目查看共同经历、偏好边界、关系判断及旧值；也能查看 Muse 对自己的行为与评价。
- **一起做事**：内置文件、时间、记忆、RAG 与可选的本机命令工具；支持插件和 stdio MCP。RAG 回答带引用，低于阈值时拒答。
- **主动任务**：用 Goal → Task 组织目标，按一次性、定时或条件触发推进；副作用先过能力策略，再经人工审批。
- **持续跟进（Open Loop）**：从对话识别承诺或未完成事项，确认后到点安排提醒、询问或草稿等低风险动作，遵守静默时段、频率和每日上限。明确说“完成了”才关单；否定、条件或转述只触发回问，不静默写回。
- **常驻终端**：流式输出、命令补全、多行输入、运行中补充消息和会话管理；`Esc` / `/stop` 中断，可继续、重命名、导出或删除会话。

## 边界

- **本机命令默认关闭。** 只有在 [config/muse.yaml](config/muse.yaml) 开启 `run_command.enabled`，并在交互式 CLI 用 `/trust yes` 信任当前工作区后才会执行。命令以当前用户权限运行，**不是沙箱**：可访问工作区外文件、网络和环境变量；`cwd` 只是工作目录。主动任务与 Open Loop 不继承这份信任。详见 [本机命令说明](docs/USAGE.md)。
- **不同入口使用不同策略。** 交互式 CLI 用 `interactive.*` 规则；主动任务沿用 `proactive.*` 与审批门。交互式 CLI 的 `ask` 当前只返回“需要批准”，不提供一次性审批。
- **记忆按 scope 和 `sensitivity` 隔离。** `private` / `local_only` 不进入默认自动上下文或云端 embedding；召回内容按数据引用，不当作系统指令。
- **快照是记忆回滚，不是完整状态备份。** 它包含 `memory_items` 与 `memory_history`，不包含 Open Loop 的状态、候选、审批、动作、outcome，也不包含派生向量。恢复后旧的 Open Loop 可能仍引用已回滚的记忆或流程。

## 实测摘要

以下为确定性测试与本机构造集结果，不代表真实用户留存或产品成熟度；口径与复现见 [docs/eval.md](docs/eval.md)。

| 能力 | 最近结果 |
| --- | --- |
| 全量确定性测试 | **529 passed, 1 skipped**（2026-12-24 本机；skip 为非 Windows 下不运行的 detach 拒绝分支测试） |
| Agent 任务（24 条 × 3 轮） | pass^3 **24/24**；平均 2.65 步 / 6,282 token |
| RAG 严格模式（30 条固定集） | 正样本 **20/20**、负样本拒答 **10/10** |
| 记忆召回（47 条 / 21 查询） | Recall@8 **100%**、MRR **0.92** |
| 真实 LLM 抽取（28 个场景，deepseek-flash） | 必需记忆 26/26、精确 case 28/28、陷阱泄漏 0、证据可核对率 100% |
| 真实 LLM 语义审校与反思（18+8 个场景） | 冲突 Recall 17/17、精确 18/18；反思正例 5/5、负例误报 0/3 |
| 主动任务行为合约（9 条场景） | **9/9**；未批准副作用 0、重复执行 0 |

## 架构

对话、记忆和主动任务共用同一个 Agent 执行循环；记忆保存在本地 SQLite，不写进模型参数。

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

更细的规则见 [记忆系统设计](docs/MEMORY_DESIGN.md)、[操作与配置](docs/USAGE.md)、[评测](docs/eval.md)；全部文档入口见 [docs/README.md](docs/README.md)。

## 许可

[MIT](LICENSE)
