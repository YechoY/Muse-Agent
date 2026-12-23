# 记忆系统

Muse 的长期记忆是一个基于 SQLite 的本地记忆层：Episodes 保存会话原文，Memory Items 保存提炼后的身份、偏好、事实、洞见和评价；每条结论都能回到原文证据，更新保留历史，失效沿依赖链传播。写入、召回、导出、程序和关系投影都在同一个 scope 内工作。

## 1. 数据结构

`data/memory/memory.db`：SQLite WAL + 事务 + FTS5。主要表：

| 表 | 保存什么 |
| --- | --- |
| `episodes` / `episode_messages` | 会话原文：user/assistant/tool 消息、时间、角色、工具名、敏感级、meta；封存后写 `content_hash` 与 `ended_at` |
| `memory_items` | 语义记忆；与 Episode 分开，按需抽取和写入 |
| `memory_evidence` | 指向具体 `episode_messages` 的证据：quote、来源、关系、观察时间 |
| `memory_links` | `derived_from`、`supersedes`、`contradicts`、`supports`、`about` 等关系 |
| `memory_candidates` | worker 抽取/审校候选的逐条审计结果 |
| `memory_jobs` | 持久化作业队列（租约、重试、退避、认领） |
| `procedures` | 版本化 SOP：`draft` → `active` → `retired`，带证据、版本、outcome 记录 |

`memory_items` 的核心字段：`id`、`scope`、`kind`、`content`、`subject_key`、`importance`、`confidence`、`status`、`valid_from/valid_to`、`expires_at`、`sensitivity`、`access_count`、`last_used_at`、`source`、`meta`、`created_at/updated_at`。`kind` 为 `identity / preference / fact / insight / appraisal`。

状态：`active` 可召回；`superseded` 已被新值取代；`expired` 已过期或已遗忘；`invalidated` 的依赖证据失效；`disputed` 存在未解决冲突。所有状态变化写入 `memory_history`；原 Episode 不被改写。

## 2. 写入

`MemoryService` 是统一的写入边界。

- **证据**：记忆必须引用当前 scope 内真实消息的子串；`source_kind`、消息时间、`observed_at` 随证据保存。只有 user 消息可以作为 `user_statement` / `user_correction` 的权威来源。
- **槽位**：带 `subject_key` 的新权威值使旧值 `superseded`；非权威冲突把双方置为 `disputed`，不默认选边。用户纠正后旧值仍可审计。
- **纠正**：`correct` 生成新版本，保留旧版本与证据；`entity_key` 从旧版本继承，也支持显式重设。
- **派生**：`insight` 的 `derived_from` 必须指向 current scope 的 active 记忆；`appraisal` 是 Agent 自己的可修订评价，标 `author=agent`。
- **失效传播**：`forget`、TTL 到期会沿 `derived_from` 递归使下游记忆 `invalidated`。物理 `purge` 不暴露给模型。
- **迟到保护**：权威证据的 `observed_at` 早于当前槽位值时拒绝覆盖。

### 事件驱动 worker

1. 会话封存时，`EpisodeRecorder.seal_episode` 计算 hash 并幂等入队 `extract_episode`。
2. `MemoryExtractor` 用 LLM 产候选，每条带 `kind`、正文、原话证据、subject、重要度、置信度和可选 `entity_key`。
3. worker 校验封存 hash、证据和原文，再走 `MemoryService.remember`。单个候选校验失败记为 `rejected`；临时失败按租约退避重试。
4. 语义审校作业 `resolve_scope` 把 LLM 检出的疑似冲突经白名单、置信度和证据校验后标为 `disputed`。它只提候选，不替用户选边。
5. 反思作业 `reflect_scope` 需要至少 `min_independent_episodes` 个独立 Episode 支持，才通过 `MemoryService.remember(kind="insight")` 写入。

`MemoryWorker` 支持注册 handler；`build_memory_worker` 按 `memory.conflict.enabled` / `memory.reflection.enabled` 注册三类 handler。worker 在已注册类型间按到期时间公平认领，可由 `muse-memory-worker` 手动推进，CLI 启动与封存退出时有界推进一次。

## 3. 召回

`assemble_memory_context`（`recall_context` 为别名；旧的 `build_memory_prompt` 转发到这里）统一服务 system prompt 和 `memory_search`。

- 常驻画像：`identity/preference`、`importance >= 4`、active，稳定排序，便于复用 prompt 前缀。
- 相关记忆：FTS/词项、可选向量、激活分、证据强度、近因与访问次数综合排序；同一 `subject` 记账。
- 预算：按 `context_max_chars` 装入；`disputed` 单独列出，不混入正常结果；`memory_search` 的显式检索不应用自动配额。
- 配额：`memory.recall.quota.*` 对类型和主题限流；候选用完时允许少于 `top_k`，不删除记忆。
- 披露：默认返回带 `id/kind/摘要/证据数/时间` 的紧凑卡，`memory_get(id)` 返回正文、证据、链接、状态与 history；`disclosure.enabled=false` 返回完整正文。
- 隐私：默认只读取 `sensitivity=normal`。`private/local_only` 不进入自动 prompt，也不发给云端 embedding；`local_only` 始终不出本机。
- 向量：`memory.use_vectors=false` 默认关闭；启用后 FTS/向量用 RRF 融合，可用 `muse.memory.vectors index` 建索引。

## 4. 关系、自我模型与程序记忆

- **关系/自我投影**：`memory_relationship(entity_key)` / `memory_self_model()` 从 `memory_items`、`about` 链接、证据和 Episode 实时投影：带证据的 facts、单独列出的 appraisals（author/时间）、shared episodes、旧值历史。只有显式 `entity_key` 才聚合，不写第二套事实表。`SELF_ENTITY_KEY="self:muse"`。默认只返回 `normal`。
- **程序记忆**：`ProcedureService` 把流程保存为版本化 `draft`，必须带可核对的 user 原文证据。`memory_procedure_propose` 只能起草；人工 `muse-memory procedure approve <id>` 才变为 `active`。支持 `revise`、`retire`、`record_outcome`。`memory_search(kind="procedure")` / `memory_get(proc_...)` 读取生效流程。流程只作为建议，不自动执行，也不授予权限。

## 5. 模型工具（11 个）

`memory_search` · `memory_get` · `memory_remember` · `memory_correct` · `memory_forget` · `memory_reflect` · `memory_consolidate` · `memory_followup` · `memory_relationship` · `memory_self_model` · `memory_procedure_propose`

- `memory_search(query, kind, time_range, limit)` 同时查长期记忆与 Episode 原文；`kind="episode"` 只查原文。
- `memory_remember(...)` 只接受当前用户原话为证据；`memory_correct(id, ...)` 写新版本；`memory_forget(id)` 软遗忘；`memory_reflect(...)` 写 insight 或 appraisal。
- `memory_consolidate()` 结算到期并汇总 active/disputed 数量与作业状态，不调用 LLM。
- `memory_followup(memory_id, at)` 创建一次性主动任务，到点由 `muse-proactive tick` 按策略和审批运行。
- `memory_remember/correct/reflect` 支持可选 `entity_key`；`memory_relationship` / `memory_self_model` 只读投影。

工具规则在 `prompts/SYSTEM_PROMPT.md`。旧 v3 工具名不在模型面。

## 6. 配置

集中在 `config/muse.yaml` 与 `src/muse/config.py`，常见字段有环境变量覆盖：

| 配置组 | 控制什么 |
| --- | --- |
| `memory.top_k` / `use_vectors` / `context_max_chars` / `pinned_top_n` | 召回条数、向量、上下文预算、常驻画像 |
| `memory.recall.*` | 画像规则、可读敏感级、FTS 候选数、激活/相关/排序权重 |
| `memory.recall.quota.*` | 类型与主题配额、开关 |
| `memory.recall.disclosure.*` | 紧凑卡字数、展开提示、开关 |
| `memory.extractor.*` | 抽取模型与内容/消息/提示预算 |
| `memory.worker.*` | 租约、退避、drain 条数 |
| `memory.conflict.*` | 语义冲突审校开关/模型/阈值/预算 |
| `memory.reflection.*` | 跨 Episode 反思开关/阈值/频率 |
| `memory.procedures.*`、`memory.recall.procedure_top_k` | 程序记忆开关、证据/长度门槛、召回条数 |

## 7. 快照与导出

`muse.memory.portable` 提供 Markdown/JSONL 导出与 JSON 快照。快照包含 items/history；恢复在一个事务里替换目标 scope、重建 FTS，并依赖查询重建向量。scope 级快照只影响该 scope。恢复是回滚，不合并。

## 8. 验证

- 确定性回归：`tests/test_memory*.py` 覆盖写入、证据、冲突/纠正、TTL 与失效传播、worker、召回/预算、披露、隐私、关系投影、语义审校、程序记忆、快照与工具契约。
- 47 条构造集：Recall@8 100%、MRR 0.9206。
- 真实 LLM 抽取（28 个场景，deepseek-flash）：必需记忆 26/26、精确 case 28/28、陷阱泄漏 0、证据可核对率 100%。
- 真实 LLM 语义审校（18+8 个场景）：冲突 Recall 17/17、精确 18/18；反思正例 5/5、负例误报 0/3。
- 全量回归：**300 passed**（2026-12-23，本机）。详细口径与评测命令见 [eval.md](eval.md)。

## 9. 后续方向

- 自动从 Episode 提炼 SOP 候选，并把程序使用结果接入成功率评测。
- 真实 LLM 抽取 `entity_key`、关系/自我投影的独立质量评测。
- 更难的盲测、多说话人/长上下文/否定与不确定语气数据，以及真实写入后的生命周期评测。
- `episode.messages.meta.affect` 标注、完整六变量激活排序、更强的渐进披露与使用日志校准。
