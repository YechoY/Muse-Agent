# 记忆系统设计（v2）

> 面向长期演进的 durable 设计：新增能力以**加表 / 加索引 / 加策略**的方式扩展，不推翻字段与表结构。

## 1. 为什么不是「一个 JSON + 全量注入」

个人 agent 的记忆会持续累积：越往后条目越多，全量拼进 system prompt 既贵又会被噪声稀释；同 key 原地覆盖会丢历史，冲突无法追溯。所以记忆必须是**独立存储 + 按需召回**，而不是 prompt 里的一个列表。

参考的行业做法：

| 系统 | 核心机制 |
|---|---|
| Mem0 (arXiv:2504.19413) | 每轮从对话提取候选事实，与已有记忆比较后做 ADD / UPDATE / DELETE / NOOP，向量（可选图）召回 |
| Letta / MemGPT | memory blocks 常驻上下文 + archival memory 外存按需检索 + recall memory 搜索历史对话 |
| Zep / Graphiti | 时序知识图谱：新事实使旧边失效（invalid_at）而非删除，保留历史与来源 |
| Claude memory tool | 目录式文件记忆，模型用工具 CRUD，跨会话持久，按需检索 |
| ChatGPT | saved memories + 历史对话引用，可自动保存/合并/删除，用户可管理 |
| Hermes | 分层记忆：agent 笔记 + 用户画像 + 会话全文 FTS 搜索 + 技能（程序性记忆） |

共同点（本项目的取舍依据）：

1. **分层**：常驻的核心事实 vs 按需检索的外存，不能全量塞上下文。
2. **写入是管线**：不是「存一条」，而是「提取 → 去重 → 冲突/更新 → 记录来源」。
3. **不丢历史**：更新不销毁旧值，可追溯、可回滚。
4. **可遗忘、可管理**：软删除、用户可见、可纠正。
5. **评测驱动**：记忆的好坏只能靠跨会话场景评测，不是靠「能存进去」。

## 2. 分层与边界

| 层 | 内容 | 生命周期 | 是否注入 prompt |
|---|---|---|---|
| Working memory | 当前会话消息（`data/sessions/*.json`，已有压缩/摘要） | 一次会话 | 最近 N 轮 + 摘要 |
| Long-term semantic / episodic / procedural | 本条目的 `memory_items` 表：用户事实、偏好、事件、任务、画像、技能说明 | 跨会话、长期 | 召回 top-k |
| Archive | 被 supersede / forgot 的旧条目 | 永久保留 | 不注入 |

「记忆」与 RAG 的关系：`memory` 存的是**关于用户、跨会话仍有效的状态**；RAG 存的是**外部静态知识**。两者都有向量索引但表、工具、评测互相独立。

## 3. 数据模型

SQLite 单文件 `data/memory/memory.db`（Python 内置 sqlite3，无新依赖；FTS5 用于检索；支持并发读写、事务、WAL）。

### 3.1 memory_items（当前记忆）

| 字段 | 类型 | 说明 |
|---|---|---|
| id | TEXT PK | `mem_<12hex>`，创建后不变 |
| scope | TEXT | 作用域（默认 `default`）；多用户/多工作区隔离维度，所有查询必须带 |
| category | TEXT | 记忆类别：`profile`（长期画像）/ `preference`（偏好）/ `fact`（事实）/ `event`（事件）/ `task`（任务/目标）/ `procedure`（做事方式） |
| content | TEXT | 记忆正文，自然语言一句话（如「用户住在上海」） |
| subject | TEXT | 主题键（可空）。同一 subject 的新记忆会被判定为对旧值的更新 |
| importance | INTEGER 1~5 | 重要度 |
| confidence | REAL 0~1 | 置信度 |
| status | TEXT | `active` / `superseded` / `expired` |
| superseded_by | TEXT NULL | 被哪条取代 |
| source | TEXT | 来源：`tool:remember` / `consolidate:<run_id>` / `import` / `user` |
| created_at | TEXT ISO-8601 UTC | |
| updated_at | TEXT ISO-8601 UTC | |
| last_used_at | TEXT NULL | 最近一次被召回的时间（后续做衰减/冷热排序用，不改变语义） |
| keywords | TEXT | 供 FTS 的检索文本（content + subject + 类别别名），由写入管线维护 |
| meta | TEXT JSON | 预留扩展字段（如 `{"emotion":...}`），不改表结构 |

可扩展：新类别直接写入新值，不需要改表；新元数据进 `meta`；需要**新维度**（如多模态附件）时加表。

### 3.2 memory_history（变更历史，不可变追加）

| 字段 | 说明 |
|---|---|
| id | 自增 |
| memory_id | 对应 memory_items.id |
| action | `created` / `updated` / `superseded` / `expired` / `consolidated` |
| field | 变更字段（category / content / subject / importance ...），整条快照进 snapshot 列 |
| before | 变更前值（JSON 或文本） |
| after | 变更后值 |
| reason | 原因 / 来源 run_id |
| changed_at | 时间 |

用途：审计、回滚、为未来的时序查询（「用户上个月说住在哪」）提供数据，不需要提前建图谱。

### 3.3 memory_embeddings（可选向量索引，默认不启用）

`memory_id`、`model`、`dim`、`vector`（BLOB float32）、`created_at`。默认走 FTS5 全文 + 关键词召回；启用后写入/召回与 RAG 的 embedding 客户端一致，直接复用 `muse.rag.embedding.embed_texts`，没配密钥时自动降级为 FTS 召回，不阻塞记忆功能。表已建好，切换不需要改数据。

### 3.4 FTS 索引

`memory_fts` 是 `memory_items` 的 FTS5 虚表（`keywords`, `content`，trigram 分词器，中文>=3 字子串可匹配；SQLite ≥ 3.34 支持）。由 store 在写入/状态变化时维护，`content=''` 避免重复存储，只存索引。

## 4. 写入管线（consolidate）

```
候选事实 { category, content, subject?, importance?, confidence? }
   │ 规范化/校验
   ▼
与同 scope 的 active 记忆比较（subject 精确匹配 → 全文相似度候选）
   ├─ 完全重复        → NOOP（返回已有，不写历史）
   ├─ 同 subject 新值  → 旧条目 status=superseded，superseded_by=新 id；
   │                    新条目 active；history 记 superseded + created
   ├─ 与已有条目整合   → 明显是同主题的补充（如同 subject、或高相似且无矛盾）→ 更新 content/updated_at；
   │                    history 记 updated 前后值
   └─ 全新            → INSERT active；history 记 created
```

- **两条写入通道**，共用同一管线：
  1. 对话中模型调 `remember`（同步、可靠、可测试；system prompt 要求透露个人信息时主动调用）。
  2. 可选离线整合：会话轮次结束后从最近对话中抽取候选（由调用方提供候选列表，管线不直接调模型，保持确定性可测；默认关闭，extractor 可插拔）。
- **已落地 vs 预留**：记忆召回评测已落地（`src/muse/eval/memory.py`，确定性场景，不调 LLM）；向量索引入口已落地（`src/muse/memory/vectors.py`，默认 `memory.use_vectors=false`）；自动抽取器与 LLM 语义矛盾判定仅为接口预留，**当前未实现**。
- **冲突策略**：显式 subject 冲突以新值为准但旧值不删（superseded），保留 `superseded_by` 与 history；隐式矛盾（无 subject、语义相反）不在本次范围——需要 LLM 语义判定，属于提取器职责。
- **遗忘**：`forget` 支持按 id 或按 subject/content 关键词定位，置 `expired`；物理删除只留给用户显式 `purge`（不在模型工具里暴露）。
- **事务**：一次 consolidate 的全部 SQL 在一个事务里。

## 5. 召回策略

1. **常驻 profile 块**：`category in (profile, preference)` 且 importance≥4 的 top 5（按 importance + 最近更新）常驻 system prompt，满足「她是谁/偏好」这类每轮都要用到的记忆。条数上限可配置，避免膨胀。
2. **按需检索**：其余 active 记忆用 FTS5（trigram，查询词转 OR 短语）召回最多 `candidate_k`，再用 BM25 排序取 top_k（默认 8）；启用向量时与 FTS 用 RRF(k=60) 融合。无命中时退化为按 importance/updated_at 取 top_k。
3. **过滤**：严格 `status='active'` 且 `scope` 匹配；召回后批量更新 `last_used_at`（不异步阻塞）。
4. **格式化**：id + category + importance + content；模型用 `memory_update(id, ...)`、`memory_forget(id)` 管理和纠正。
5. **与 RAG 隔离**：记忆召回不调用 rerank、不进入 `rag_search` 的引用编号体系；prompt 标注为「关于用户的长期记忆」与「知识库片段」两段。

## 6. 工具契约（模型可见）

- `remember(content, category="fact", subject=None, importance=3)` → 写入并返回 id 或合并结果
- `memory_recall(query="", top_k=8)` → 主动查记忆（可选，prompt 已自动注入相关记忆）
- `memory_list(category=None, include_inactive=False)` → 列出全部
- `memory_update(id, content=None, category=None, subject=None, importance=None)` → 修正一条记忆（写历史）
- `memory_forget(id)` → 软删除

模型工具保持少而稳定；list/update/forget 让模型能自我纠正，覆盖「记错、记旧、用户要求删除」等场景。

## 7. 评测

`muse.eval.memory` 跑确定性场景（不依赖真实 LLM 回答质量）：

- 写入正确性：字段、规范化、校验
- 去重：重复事实不产生新条目
- 更新/冲突：新值取代旧值，旧值仍可查历史，当前召回不再出现旧值
- 遗忘：forget 后不再召回，仍可 include_inactive 查到
- 跨会话召回：先写 30+ 条干扰记忆，再查目标条目的 Recall@k 与 top-1 命中
- 隔离：scope 之间互不可见
- 常驻 profile 不超过上限
- 向量开关关闭时仍能召回（降级）
- 工具：remember → recall → update → forget 全链路

指标：Recall@8、MRR、重复写入率、过期记忆泄漏数（应为 0）。

## 8. 演进路线（不推翻当前结构）

| 阶段 | 做什么 | 是否改表 |
|---|---|---|
| 现在（v2） | SQLite + history + FTS5 召回 + 常驻 profile + 冲突 supersede + 工具 + 评测/向量开关 | — |
| 后续 | 开启向量索引（已有表）→ RRF 融合 | 否 |
| 后续 | 自动抽取管线（模型从对话产出候选）+ 矛盾检测 | 否（新增抽取器） |
| 后续 | 图谱 / 实体关系（Zep 式时间边） | 新增表，旧表不动 |
| 后续 | 衰减/冷热排序（用 last_used_at）/ 记忆管理页 | 否 |

不做的（目前无数据支撑、会变成过度设计）：知识图谱、自动总结常驻、跨设备同步、多租户鉴权。

## 9. 当前实现状态与已知限制

- FTS5 分词器用 `unicode61` + 写入前 jieba 预处理（`tokenize.py`）；中文索引侧含 jieba 词/二元组/单字，查询侧含词+二元组+非虚词单字，疑问词（什么/哪个等）不入查询。
- **已实现**：SQLite 存储/事务回滚、history 审计、subject 取代、软删除、scope 隔离、常驻画像、FTS/BM25 召回、可选向量融合、embedding 异常降级、5 个模型工具。
- **尚未实现**：向量索引默认关闭；自动抽取、LLM 语义矛盾检测、衰减排序、图谱/实体关系、跨设备同步、多租户鉴权。
- **评测现状**：`python -m muse.eval.memory` 47 条记忆（15 核心 + 32 干扰）、21 条查询；Recall@1=85.7%、Recall@3=100%、Recall@8=100%、MRR=0.921、过期泄漏 0；冲突取代 2/2、遗忘/隔离/向量融合场景通过。数据是**手工构造**的，只证明管线行为正确，不代表真实分布效果。
- **数据迁移**：旧 `data/memory/facts.json`（3 条：姓名/目标/偏好）已迁入 `data/memory/memory.db` 并删除旧文件；`src/muse/core/memory.py` 保留 `load_facts` / `save_fact` 旧函数名兼容。
