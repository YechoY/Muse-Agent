# 记忆系统设计（v3 基线 → v4 核心已落地）

> 面向个人 Agent 的长期记忆：**每条记忆带证据，新值取代旧值但不删历史，临时信息可以到期，反思必须建立在仍生效的证据上，遗忘会沿依赖链传播。**
>
> 前半部分保留 v3 的语义记忆、证据、反思与生命周期设计；v4 在它之上增加 Episode 原文、统一写入边界、异步抽取/worker 与读取装配，并从模型面切换到 8 个 v4 工具（见文末）。v3 不兼容 v2 的旧库；旧数据没有真实使用积累，因此没有保留迁移层。

## 1. 为什么不是「一个 JSON + 全量注入」

个人 Agent 的记忆会持续累积：越往后条目越多，全量拼进 system prompt 既贵又会被噪声稀释；同 key 原地覆盖会丢历史，冲突无法追溯。所以记忆必须是**独立存储 + 按需召回 + 有生命周期的写入管线**，而不是 prompt 里的一个列表。

参考的行业做法（2026-12 调研，代码/文档见调研记录）：

| 系统 | 吸收的机制 |
|---|---|
| Mem0 | 写入不是 INSERT 就完了，而是比较后 ADD / UPDATE / DELETE / NOOP |
| Zep / Graphiti | 新事实使旧事实失效而非消失，保留时间与来源 |
| Letta / MemGPT | 常驻画像块 + 外存按需检索 |
| Hindsight | retain / recall / reflect：把「反思」做成独立记忆，并带依据 |
| Muse（个人 Agent） | 记忆带证据与状态；后台整理；冲突、遗忘与来源可追溯 |

本项目的取舍：先把**数据模型、证据、生命周期、反思与遗忘传播**做扎实，再谈向量、图谱和自动抽取。

## 2. 分层与边界

| 层 | 内容 | 生命周期 | 是否注入 prompt |
|---|---|---|---|
| Working memory | 当前会话消息（`data/sessions/*.json`，已有压缩/摘要） | 一次会话 | 最近 N 轮 + 摘要 |
| Profile | `category in (profile, preference)` 且 `importance >= 4` 的 active 条目 | 跨会话 | 常驻，top 5 |
| Long-term memory | `memory_items` 表：画像、偏好、事实、事件、任务、做事方式、反思 | 跨会话；可带有效期 | 按需召回 top-k |
| Archive | `superseded` / `expired` / `invalidated` 的旧条目 | 保留在库里 | 不注入，可审计 |

「记忆」与 RAG 的关系：`memory` 存的是**关于用户、跨会话仍有效的状态**；RAG 存的是**外部静态知识**。表、工具、评测互相独立；记忆召回不进入 RAG 的引用编号体系。

## 3. 数据模型（SQLite 单文件）

`data/memory/memory.db`：SQLite WAL + 事务 + FTS5，无新依赖。

### 3.1 `memory_items`

| 字段 | 类型 | 说明 |
|---|---|---|
| `id` | TEXT PK | `mem_<12hex>`，创建后不变 |
| `scope` | TEXT | 作用域（默认 `default`）；所有查询带 scope，防跨用户泄漏 |
| `category` | TEXT | `profile` / `preference` / `fact` / `event` / `task` / `procedure` / `reflection` |
| `content` | TEXT | 记忆正文，一句完整的话 |
| `subject` | TEXT NULL | 单值主题键。同一 scope + subject 的新 active 值会使旧值 `superseded` |
| `importance` | INTEGER 1~5 | 重要度 |
| `confidence` | REAL 0~1 | 置信度；推测不要写成高置信事实 |
| `evidence` | TEXT | **来源证据**：用户原话/上下文摘录；反思存被引用依据的摘要 |
| `expires_at` | TEXT NULL | ISO-8601 UTC 过期时间；为空=不过期。到期后 `expired` |
| `access_count` | INTEGER | 被自动召回/按需召回累计次数（用于体检与冷热分析） |
| `status` | TEXT | `active` / `superseded` / `expired` / `invalidated` |
| `superseded_by` | TEXT NULL | 被哪条新记忆取代 |
| `source` | TEXT | `chat` / `tool:remember` / `tool:memory_reflect` / `import` 等 |
| `created_at`, `updated_at` | TEXT ISO-8601 UTC | 创建/最近更新时间 |
| `last_used_at` | TEXT NULL | 最近一次被召回的时间 |
| `keywords` | TEXT | FTS 用的检索文本（content + subject + 类别别名 + 证据关键词），写入管线维护 |
| `meta` | TEXT JSON | 扩展元数据：反思的 `derived_from`/`reflection`，失效的 `invalidated_reason` 等 |

索引：`(scope,status)`、`(scope,subject,status)`、`(scope,status,expires_at)`。

**状态语义**

- `active`：生效，可被召回、可作为新反思的依据。
- `superseded`：被同主题新值取代，保留旧正文/旧证据，`superseded_by` 指向新 id；不再召回。
- `expired`：用户主动 `memory_forget`，或 TTL 到期；不再召回。
- `invalidated`：**派生记忆（反思）的证据已经失效**。它不是用户的原始记忆；不再召回，可查历史与失效原因。

### 3.2 `memory_history`（只追加审计）

| 字段 | 说明 |
|---|---|
| `memory_id` | 对应记忆 |
| `action` | `created` / `updated` / `superseded` / `expired` / `invalidated` |
| `field`, `before`, `after` | 变更字段与前后值；整条快照可进 before/after |
| `reason` | 原因：`source=...`、`superseded_by=...`、`ttl_expired`、`user_requested`、`evidence_missing_or_inactive` 等 |
| `changed_at` | 变更时间 |

用途：回答「这条从哪来、什么时候变了、为什么失效」，支撑冲突与遗忘的审计。

### 3.3 `memory_embeddings` 与 `memory_fts`

- 向量表 `(memory_id, model)`，BLOB float32；默认 `memory.use_vectors=false`，打开后与 RAG 共用 embedding 配置，FTS + 向量用 RRF(k=60) 融合；启用向量后 `memory.vectors index` 建索引，条目失效/删除时清掉对应向量。
- `memory_fts` 是 `memory_items.keywords` 的 FTS5 虚表，trigram 由 jieba 预处理后的词/二元组/单字覆盖；由触发器随 INSERT / UPDATE keywords / DELETE 同步。

## 4. 写入管线

```
函数入参 / 模型工具调用
    │  normalize content、evidence、subject；校验 category、importance、confidence、scope、ttl
    ▼
先 expire_due：到期的 active → expired，并传播反思失效
    ▼
同 scope 查重（逐字相同）── 是 → unchanged，返回已有 id
    │ 否
    ▼
若给了 subject：同 scope 同 subject 的 active 全部 superseded
    │ （旧证据/旧正文保留；history 记 superseded，reason=superseded_by=<新 id>）
    ▼
INSERT 新条 active；history 记 created（source）
```

- **证据**：`remember` 的 `evidence` 存用户原话或上下文摘录；`memory_get` 可完整核对。没有证据的普通事实仍允许写入，但请在 `confidence` 上保守，并会被体检列入 `need_review`。
- **有效期**：调用方传 `ttl_days>0`（API 也可传 `expires_at`，两者互斥）。重复写入同一 active 条目不会重置它的 TTL。
- **冲突**：显式 `subject` 的新值为准，旧值不删只标记；没有 subject 的隐式语义矛盾不在本轮范围（需要 LLM 语义判定，属于尚未实现的自动抽取器）。
- **事务**：写新条、旧条 supersede、history 在一个事务里（失败回滚）。
- **不直接删除**：用户要求忘记走 `forget`；物理 `purge` 不暴露给模型。

## 5. 生命周期、反思与遗忘传播

### 5.1 TTL 到期

`expire_due(store, scope?, now?)`：扫描 active 且 `expires_at <= now` 的条目，状态置 `expired`，写 history（`ttl_expired`），删除向量；随后对每个受影响 scope 调 `invalidate_dependents(...)`。

### 5.2 反思（reflection）

`create_reflection(content, evidence_ids, importance=4, confidence=0.75, subject=None, scope="default")`：

1. 先 `expire_due`。
2. `evidence_ids` 可为逗号/空白分隔字符串或列表；必须非空、去重、**每条都存在且当前 `active`**，否则拒绝写入（“以下依据不存在、已遗忘或已过期，不能基于它们写反思”）。
3. 反思以普通记忆存为 `category="reflection"`，`evidence` 写入被引依据的正文摘要（带 id），`meta={"derived_from": [id...], "reflection": True}`，`source="tool:memory_reflect"`。
4. 反思也进入 FTS/可被召回；它是 model 在对话里主动提出、由管线校验证据后写入的，不会后台偷偷总结。

### 5.3 遗忘传播

`forget_memory(id, reason="user_requested")` 把记忆置 `expired`（支持按精确 content 找 id），写 history，然后 `invalidate_dependents`：

- 找出所有 active 记忆，`meta.derived_from` 与失效集有交集的条目（**任一依据失效就整条 invalidated**，隐私优先）。
- 每条 invalidation 写 history，`meta.invalidated_reason` 记原因与依赖 id，删除向量；被 invalidated 的反思继续作为来源，迭代直到没有新的下游条目。

### 5.4 整理 / 体检

- `memory_stats()`：生效/总条数、各状态分布、各类别、`evidence_coverage`、7 天内将过期、`need_review`（confidence<0.5 或缺 evidence）。
- `consolidate_memories()`：`expire_due` 结算 TTL → 扫描 active 中有 `meta.derived_from` 的反思，**任一依据缺失或非 active** 就置 `invalidated`（`reason="evidence_missing_or_inactive"`），并递归传播下游 → 返回 `expired`、`invalidated_orphans` 与最新 stats。正常 forget/expire 已实时传播，这一步是兜底外部导入/手工改库留下的孤儿。
- 这里不调用 LLM，也不总结用户对话；是确定性的维护与体检。

## 6. 召回策略

> 以下 1–5 是 v3 召回原语，仍保留用于兼容与评测；实际对话的常驻注入和 `memory_search` 走 v4 装配器（见「v4 读取侧」）。

1. **常驻 profile**：`category in (profile, preference)` 且 `importance >= 4`，按重要度/最近更新取 top 5，注入 `【关于用户的长期记忆】`。
2. **按需检索**：其余 active 记忆用 FTS5（jieba 预处理 + BM25）召回；启用向量时 RRF(k=60) 融合；无命中退化为 importance/updated_at top-k。默认 top_k=8（`memory.top_k`）。
3. **过期过滤**：读取前先 `expire_due`（避免 TTL 到点仍被召回）；只返回 `active` 且 scope 匹配。
4. **访问统计**：自动召回/旧 `recall_all` 会 `touch`（+access_count、last_used_at）；`memory_search` 使用 `touch=False`，避免单纯检索改变访问统计。
5. **渲染**：`[id]（category，重要度 N）content（主题：...）｜依据：evidence[:120]｜到期：YYYY-MM-DD`；`memory_get` 返回完整 JSON + 最近 30 条 history。
6. 与 RAG 隔离：记忆不进 `rag_search` 引用编号；分别标注为「关于用户的长期记忆」和「知识库片段」。

## 7. 模型工具（v4，8 个）

| 工具 | 语义 |
|---|---|
| `memory_search(query="", kind="", time_range="", limit=8)` | 同时查长期记忆和 Episode 原文；`kind` 为空查全部，可选 identity/preference/fact/insight/appraisal，`episode` 只查原文；支持 UTC 时间范围；返回中 `[mem_]` 是带证据的记忆，`[ep_]` 是待核对原文 |
| `memory_get(id)` | 核对语义记忆的完整证据、链接、状态、有效期与 history；以 `ep_` 开头或命中 Episode id 时返回原文时间线（默认隐藏非 normal 消息） |
| `memory_remember(content, kind="fact", subject_key="", importance=3, confidence=0.8, evidence_quote="", ttl_days=0, expires_at="", sensitivity="normal")` | 用当前用户原话作证据写 identity/preference/fact；`evidence_quote` 留空时引用最近一条未封存用户消息；`ttl_days>0` 或 `expires_at` 定时过期；同 `subject_key` 的权威新值取代旧值，非权威冲突进 disputed |
| `memory_correct(id, content="", importance=0, confidence=-1.0, evidence_quote="")` | 用户纠正/补充时按 id 写新版本并保留旧版本与旧证据；只改传入字段；仅 active/disputed 可纠正 |
| `memory_forget(id)` | 软遗忘为 expired，沿依赖链让反思失效；不删除 Episode 原文 |
| `memory_reflect(content, evidence_ids="", kind="insight", importance=4, confidence=0.75)` | `insight` 必须引用当前生效记忆的 id；`appraisal` 可无证据但是 Agent 自己的立场，标 author=agent，不能冒充事实 |
| `memory_consolidate(scope="")` | 结算到期、汇总生效/争议数量与抽取作业状态和最近失败原因；确定性体检，不自行编造总结或删原文 |
| `memory_followup(memory_id, at, title="", instructions="", approval_policy="default")` | 把一条 active 记忆排成未来一次性主动任务；同一记忆+时间幂等创建，不会立即执行，到点仍走策略与审批 |

规则写在 `prompts/SYSTEM_PROMPT.md`：用户透露值得长期记住的个人信息才 `memory_remember`，并用可核对的原话作证据；推测/不确定用低置信度或先别记成事实；用户纠正用 `memory_correct` 而不是再记一条或原地覆写；用户让删除用 `memory_forget`；反思必须用 `memory_reflect` 且给出依据 id，只有主观评价才用不带证据的 `appraisal`；整理/体检用 `memory_consolidate`；需要未来跟进时用 `memory_followup`，时间必须晚于当前且任务由主动引擎到点执行。旧 v3 工具名已从模型面移除。

## 8. 评测与验证

`python -m muse.eval.memory`（确定性、不联网、不调用 LLM）继续使用既有构造集：

- 47 条记忆（15 核心 + 32 干扰）、21 条手工查询。
- Recall@1 85.7%、Recall@3 100%、Recall@8 100%、MRR 0.921、过期泄漏 0。
- 冲突取代 2/2；遗忘/隔离/向量降级通过；常驻画像 4 条满足约束。

v3 新增的确定性回归在 `tests/test_memory_lifecycle.py`（及既有 `tests/test_memory.py`）：

- evidence / expires_at / access_count 真实持久化，重开 SQLite 仍在；召回递增 access_count；
- TTL 到期从 recall/list/prompt 隐藏，history 记 expired；TTL 到期会 invalidated 依赖它的反思；
- 带 evidence 的冲突 supersede 保留旧证据/副本身份；更新 evidence、ttl 清除、改 subject 再冲突；
- 无 active 依据不能写反思；反思可被召回、evidence 含依据正文；
- forget 递归 invalidated 两阶反思并清向量；history 可追；
- consolidate 在**任一依据缺失或非 active** 时清理反思并传播下游，包括 mixed active/missing 情形；
- stats 覆盖 evidence_coverage / expiring_soon / need_review；
- 工具契约往返（Episode → `memory_remember` → `memory_search` → `memory_get` → `memory_reflect` → `memory_consolidate`）。

全量测试：`.venv\Scripts\python.exe -m pytest -q` → **265 passed**（2026-12-23，本机；含主动任务层、v4 最小纵切、v4 记忆核心、worker、v4 读取侧、v4 工具契约与抽取评测单元测试）。

**口径边界**：47 条评测集是手工构造的，只证明管线行为正确，不代表真实用户分布或线上 LLM 的提取质量；自动抽取的 6 条 worker 回归用确定性 fake extractor，验证队列/校验/审计。真实 LLM 抽取首版评测见下方，但只是 28 个内部场景的初测（顶部效应明显），没有 LLM 语义矛盾评测。RAGAS 分数只用于 RAG 质量参考，不是记忆指标。

### v4 最小纵切（2026-12-22 已落地）

不是完整 v4，只是先把「记忆能读出、能回滚、能变成下一次跟进」这条确定性管线打通：

- `src/muse/memory/portable.py`：Markdown（active 按类别 + inactive 审计分节 + History）与 JSONL 导出；整库或 scope 级 JSON 快照；回滚在一个事务里替换该范围内 items/history、重建 FTS。
- `src/muse/memory/followup.py` 与 `memory_followup` 工具：只接受 active 记忆和未来时间；幂等键 `memory-followup:{memory_id}:{ISO时间}`；写入 `followup_scheduled` history；不立刻执行，`muse-proactive tick` 到点才由原引擎策略/审批运行。
- `src/muse/eval/memory_loop.py`：11 项确定性检查（重启召回/纠正取代/导出/快照回滚/FTS 重建/回滚后遗忘/记忆→主动跟进/幂等），2026-12-22 实跑 **11/11**。
- 快照不含派生向量；恢复后依赖查询重建/缺向量时降级为 FTS。scope 快照只恢复该 scope，不触碰其他 scope。禁止把恢复当作合并。
- 本节只记录最小纵切。其后已落地 v4 第一批（Episode、证据链、争议/纠正、失效传播、作业队列），见下节。

### v4 第一批（2026-12-22 已落地，仍未完成全部 v4）

- `src/muse/memory/schema.py` + `models.py` + `store.py`：新增 `episodes`、`episode_messages`、`memory_evidence`、`memory_links`、`memory_jobs`，`memory_items` 增加 `kind/subject_key/valid_from/valid_to/sensitivity`。`MemoryService` 是 v4 写入边界的唯一入口。后续发现默认 `data/memory/memory.db` 仍是很早的 schema（缺少 `evidence/expires_at/access_count` 等列），`_ensure_legacy_item_columns` 在 `CREATE INDEX` 前只加缺列、不改写旧行；新库仍直接建全列。
- `src/muse/memory/episodes.py`：`EpisodeRecorder` 按 scope + session 复用 open Episode，消息逐条追加、`seq` 递增、`message_id` 幂等；只记 user/assistant/tool 的原文与工具名，拒绝落 system prompt、reasoning 和 tool 私有参数；封存时写 `content_hash`、`ended_at`，并在同一事务里幂等入队 `extract_episode`。封存后不能追加。
- `src/muse/memory/service.py`：`remember` 必须给支持原文（`evidence.quote` 必须是当前 scope 中真实消息的子串）并记录 `source_kind`、消息时间与 `observed_at`；appraisal 可由 Agent 自主形成但不是事实；insight 必须通过 `derived_from` 链接到现有记忆。同内容证据追加/去重；同 `subject_key` 的权威新值使旧 `superseded` 并保留旧版本；非权威冲突将双方标 `disputed`、不默认选边，用户新的权威支持会解除争议；`correct` 生成新版本保留旧条目；`forget` 与 TTL 到期通过 `derived_from` 递归传播 `invalidated`。
- `src/muse/memory/jobs.py`：SQLite 确定性 job 队列原语 `enqueue/get/list/claim_due/finish/fail`，租约、重试次数与退避入库；`EpisodeRecorder.seal_episode` 只入队不执行，供后续 worker 使用；不依赖每天打开应用。
- `src/muse/memory/extractor.py`：`MemoryExtractor` 用 OpenAI 兼容 LLM 从封存 Episode 产出结构化候选（kind、原文 message_id/quote、subject_key、importance/confidence），只产候选，不直接写库；非法 JSON/超时等抛 `ExtractionError`。
- `src/muse/memory/worker.py` + `muse-memory-worker`：`MemoryWorker` 认领到期 `extract_episode` 作业，校验 Episode sealed 与原文 hash，调 Extractor，再对每个候选走 `MemoryService.remember`（证据/权威/取代/争议规则不变）。每轮的 `added/deduplicated/superseded/disputed/rejected` 结果落 `memory_candidates` 审计；单候选校验失败只记 rejected，不拖垮整个 job；确定性载荷错误永久失败，临时错误按租约退避重试。handler 可按 job_type 注册。
- `src/muse/app/cli.py`：会话启动/恢复时捕获 Episode，每轮记录用户输入与 agent 新增消息，退出或中断时封存入队；启动时有界后台 drain、退出封存后同步 drain 一轮（max=1），`muse --no-memory-worker` 可关闭。捕获或 worker 失败不阻断对话；仍需手动运行 `muse-memory-worker` 做多批追赶，不是常驻守护进程。
- `tests/test_memory_integrity.py`（21 条）：只追加/幂等、证据必须原文可核对与 scope 隔离、去重与权威取代、争议与确认解决、纠正新版本、遗忘/TTL 失效传播（含 `disputed` 可遗忘/到期）、job 租约/重试与过期回收/fencing、跨 scope 去重与并发 claim、重复槽位冲突、同内容纠正解除争议、权威来源必须来自 user 消息、insight 的 `derived_from` 必须 active、appraisal/insight 边界、迟到候选不能覆盖新槽位、旧库缺列迁移不丢行。
- `tests/test_memory_worker.py`（6 条）：用 fake extractor 确定性验证 sealed→候选→证据落库→重启召回、异常退避重试、quote 不匹配拒绝候选但 job 完成、hash 篡改永久失败且不抽取、重放幂等与两轮审计、drain 预算与 superseded/dedup 路径。全量 **265 passed**。
- 仍待实现：LLM 反思/程序候选、完整按类型配额与渐进披露、关系/自我投影、affect 标注、完整六变量衰减排序、真实模型抽取的更硬留出集/行为评测。

### v4 读取侧（2026-12-23 已接入实际对话）

- `src/muse/memory/recall_assembly.py`：`assemble_memory_context`（`recall_context` 为语义化别名，旧 `build_memory_prompt` 也转发到这里）统一装配 system prompt 与 `memory_search`。常驻画像只取 `identity/preference` 且 `importance>=4` 的 active 记忆，用稳定顺序利于缓存；按需召回用 FTS/词项、可选向量、激活分（重要度/置信度/近因/访问次数）与证据强度排序。
- 预算与披露：按 `max_chars` 逐行装入，接受顺序 pinned → relevant → disputed，不够的行进 `dropped`；空结果返回空串。默认最多显式展示 `min(top_k, 4)` 条 disputed，不混入正常结果，并附“存在冲突，引用前须向用户澄清”。
- 隐私：默认只允许 `sensitivity=normal`；`private/local_only` 不注入 system prompt，`memory_search`/`memory_get` 也走同一过滤，`search_episodes` 默认只查 normal 原文；`index_memories` 不再把非 normal 记忆发送给云端 embedding。未知 sensitivity 抛错而不是默默放行。
- `src/muse/memory/recall.py` 的旧 `build_memory_prompt` 已转发到 v4 装配器，旧 `recall_memories/recall_profile` 保留作 v3 兼容/评测；`src/muse/tools/memory.py` 已整体切换到 8 个 v4 工具，模型面不再暴露 `remember` / `memory_recall` / `memory_list` / `memory_update`。
- `src/muse/memory/service.py`：权威证据的 `observed_at` 若早于同槽位当前值则拒绝为“迟到证据”，不能覆盖较新状态。`src/muse/config.py` / `config/muse.yaml`：`memory.context_max_chars=2400`、`memory.pinned_top_n=5`，并有 `MEMORY_CONTEXT_MAX_CHARS` / `MEMORY_PINNED_TOP_N` 环境覆盖；读取侧的 `memory.recall.*`（常驻、可读敏感级、FTS 候选、激活/相关性/排序权重与冲突配额）、`memory.extractor.*`、`memory.worker.*` 也集中在嵌套配置中，不再把阈值散成模块常量。
- 数据访问边界：`src/muse/memory/repository.py` 承接 v4 证据/链接、历史派生关系与槽位权威观察等 SQL；`service.py` 不再直接执行 SQL 或导入 sqlite3。`tests/test_memory_architecture.py` 用静态断言防止数据访问回流到服务层。
- 回归：`tests/test_memory_recall_context.py` 6 条（常驻稳定+选择/touch、字符预算 dropped、disputed 显式、默认隐私+显式允许、向量索引不发 private/local_only、TTL）；`tests/test_memory_integrity.py` 现 21 条（含迟到权威候选拒绝、旧库缺列迁移）；`tests/test_memory_v4_tools.py` 5 条（原文可检索/可回查、写入→纠正→反思→遗忘证据链、隐私边界、整理/工具 schema、参数错误）。实测全量 **265 passed**（2026-12-23）。

### 真实 LLM 抽取质量（2026-12-23 首版内部留出集）

- 代码：`src/muse/eval/memory_extract.py` 与 `tests/test_eval_memory_extract.py`。该评测只读封存 Episode 的 user 原文，调 `MemoryExtractor` 产候选，用关键词/类别/来源与原文证据核对打分；与 `memory_loop` 的确定性写入/回滚回归互补。数据 `memory-extract-heldout.v1` 共 28 个场景、26 条必需记忆，含 allowed 补充、trap 陷阱与 `local_only` 样例。
- 真实 `deepseek-flash` 首测：必需记忆 26/26、精确 case 28/28、陷阱泄漏 0、证据可核对率 100%、错误 0；首轮 28 次调用 17,680 tokens / 44.3 秒，报告 `reports/memory_extract_2026-12-23_1108.json`。重跑一次仍 26/26、28/28，允许候选数 29→31。
- 边界：场景为项目内自建，虽首跑前已标注且模型不可见，但不是第三方盲测；100% 顶部效应说明需要更难/更多样的留出集。当前首版不是“线上准确率”或“抽取问题已解决”。

## 9. 当前状态与已知限制

**已实现**：SQLite 存储/事务、history 审计、subject 取代、软删除、scope 隔离、常驻画像、FTS/BM25 召回、可选向量融合与降级、证据字段、TTL、access_count、反思与依据校验、遗忘/到期/孤儿清理的递归失效传播、导出/快照回滚、记忆→一次性主动跟进；v4 的 Episode 原文捕获、可核对证据、`disputed` 争议状态、纠正版本、作业队列、LLM Extractor、事件驱动 worker 与候选审计；v4 读取装配（类型化常驻/按需召回、字符预算、disputed 显式、默认隐私过滤）、迟到权威候选保护、旧库补列和 8 个模型工具（含 `search_episodes` 原文检索）；确定性评测/回归与首版真实 LLM 抽取质量评测。

**尚未实现**（明确不做假成）：更难/更大规模的真实抽取盲测与行为留出评测、LLM 语义矛盾检测（没有 subject 的冲突）、图谱/实体关系、关系/自我投影、程序记忆、完整六变量衰减/软遗忘曲线、跨设备同步、多租户鉴权、记忆管理 UI；v4 读取装配已接入，但尚无按类型配额、渐进披露（工具只返回装配后的文本）。旧 v2 数据模型不保证兼容，仅对缺列旧表做非破坏性补列。

## 10. 演进路线

| 阶段 | 做什么 | 是否改表 |
|---|---|---|
| 现在（v3 + v4 核心/读取侧/工具面） | 证据 + 生命周期 + 反思/遗忘传播 + 8 个 v4 工具 + 导出/快照/跟进 + Episode/证据链/争议纠正/作业队列 + Extractor/worker/候选审计 + v4 读取装配/隐私过滤 + 抽取质量首测 + 265 tests | — |
| 后续 | 语义矛盾检测、更硬的抽取留出集/盲测、反思/程序候选（仍走同一写入契约） | 否 |
| 后续 | 用真实使用日志验证激活启发式与完整六变量衰减/复核提醒 | 否 |
| 后续 | 图谱/实体关系、时间线 | 新增表 |

不做：为了“看起来高级”而没有评测支撑的图谱/多智能体记忆/自动常驻总结。
