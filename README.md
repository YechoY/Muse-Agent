# Muse

**A configurable, framework-free Personal Agent runtime in Python** — tool-calling loop, plugins & MCP, streaming, long-term memory, persistent proactive tasks, hybrid RAG, and a pass^k + reliability evaluation harness.

面向想拥有一个会长期认识自己、既能协作也能陪伴的 **Personal Agent（个人助手 + 陪伴型意识体）**：**工具调用循环 + 插件化扩展 + 长期记忆 + 混合检索 RAG**。不依赖 LangChain / LlamaIndex 等 Agent 框架，核心循环、上下文管理和工具协议都是自研的，每一层边界可查、可换，失败能定位到层并用回归复现。

![Python](https://img.shields.io/badge/python-3.13-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Tests](https://img.shields.io/badge/tests-265%20passed-brightgreen)

<!-- TODO: 录一段真实对话后替换为 ![demo](docs/images/demo.png) -->

## 实测数据

| 能力 | 结果 |
| --- | --- |
| Agent 任务（24 条 × 3 轮，自建） | **pass^3 24/24**，平均 2.65 步 / 6282 token |
| RAG 严格模式（30 条固定集） | 正样本 **20/20**、负样本拒答 **10/10**、top-1 命中 19/20 |
| RAG 检索消融（开发集 30 + 新留出集 30） | 正样本 top-3：BM25 26/40 → 向量 35/40 → RRF 混合 31/40 → **混合 + 精排 40/40**；精排后 top-1 38/40、负样本拒答 20/20 |
| SAG2-inspired 稀疏扩展（探索，未接入默认链） | 正样本 top-3 开发 **19/20**、留出 **17/20**；同轮无扩展 BM25+rerank 为 18/20、17/20；两集负样本拒答均 10/10 |
| RAGAS（judge = qwen4-max） | Faithfulness **0.93** / Context Precision 0.96 / Context Recall 1.00 |
| 记忆召回（47 条 / 21 查询，构造集） | Recall@8 **100%**、MRR **0.92** |
| Harness 行为合约（10 条故障注入，脚本模型） | **10/10**（确定性回归；不是模型能力分数） |
| 主动任务行为合约（9 条确定性场景，脚本 runner） | **9/9**；未批准副作用 0 / 拒绝后副作用 0 / 崩溃自动重跑 0 / 重复执行 0 |
| 记忆回流最小纵切（11 项确定性检查） | **11/11**；重启召回 / 纠正取代 / 导出 / 快照回滚 / 遗忘 / 记忆→主动跟进幂等 |
| 记忆抽取质量（28 个自建留出场景，deepseek-flash，两轮） | 必需记忆 **26/26**、精确 case **28/28**、陷阱泄漏 **0**、证据可核对率 **100%**、错误 **0** |
| 单元测试 | **265 passed** |

数字的**口径、任务分布、裁判模型与复现命令**见 [docs/eval.md](docs/eval.md)；原始报告在 `reports/`（不入库），评测数据与语料在 `data/`（不入库，需本地准备）。全部评测集为自建；RAG 新 30 条与记忆抽取 28 个场景都是首跑前写好的内部留出集，其余没有 held-out 划分；没有第三方复核，证明的是管线行为与当前配置下的一次性结果，不代表通用能力。检索消融里 RRF 混合反而低于纯向量（31/40 vs 35/40），这个反例如实保留在文档里。SAG2-inspired 扩展只是用 rerank 分代理 decision model 的简化复刻，不是官方 SAG2/Jev，在留出集没有超过同轮稀疏基线，也未超过默认混合链，因此没有接入默认检索。

## 它做了什么

- **工具调用循环**：预算控制（步数 / token / 全局超时 / 单工具超时 / 重试）、上下文裁剪、历史压缩、流式输出（`on_token` / `on_reasoning` / `on_tool`）
- **运行中可补充**：CLI 在 Agent 跑任务时仍能打字；后台输入线程把新消息放进线程安全队列，循环在**下一次模型调用的安全边界**把补充合并进同一任务并继续，不丢已完成步骤、不另开一局。工具执行中不会强杀；普通消息在下一个边界生效
- **主动任务（v1）**：`Goal → Task → Trigger → Tick`，SQLite 持久化状态机（待执行/运行中/待审批/阻塞/完成/取消），单次/间隔/条件三类触发器；重复执行保护、最大运行次数、崩溃孤儿任务不自动重跑；副作用工具先过能力策略并进入审批收件箱，批准后只执行一次（执行中崩溃标为 `uncertain`）
- **记忆可读、可回滚、可变成任务（v4 最小纵切）**：Markdown/JSONL 可读导出保留证据与审计历史；整库或 scope 级 JSON 快照可回滚并重建 FTS 索引；`memory_followup` 把一条 active 记忆排成一次性主动任务，幂等、持久化，执行仍走原有策略与审批
- **记忆 v4（Episode → 证据 → 冲突/纠正 → 失效传播 → 异步抽取）**：CLI 会话逐条落入只追加的 Episode，原文可回查；记忆须附当前 scope 内可核对的原文证据；同主题权威新值取代旧值并留版本，非权威冲突进入 `disputed` 且不静默选边，用户确认后解决；纠正生成新版本，遗忘/到期沿 `derived_from` 递归失效；封存的 Episode 入 SQLite 作业队列，`MemoryExtractor` 只产带出处的候选，`MemoryWorker` 在租约保护下经 `MemoryService` 统一校验写入，每个候选的 added/rejected/… 状态落审计表。CLI 启动时后台有界追赶、退出封存后再推进一轮，`muse-memory-worker` 可手动推进，不依赖每日定时；模型面提供 8 个 v4 记忆工具，`memory_search` 同时查长期记忆与 `episode_messages` 原文并支持类型/时间过滤；system prompt 与 `memory_search` 都走 v4 读取装配：常驻画像 + 按需召回、证据与激活排序、字符预算、冲突单列提示；默认只注入 normal，private/local_only 不进入默认上下文。v4 的证据/链接/槽位查询集中在 `repository.py`，`service.py` 只留业务校验、冲突规则与事务；结构回归阻止原始 SQL 回流到服务层
- **插件系统**：扫描 `plugins/<name>/plugin.yaml` 自动发现，单插件失败只记错误、不影响启动
- **MCP**：客户端做成普通插件（`plugins/mcp_client`），加一条配置接入任意 stdio server，工具自动以 `<server>__<tool>` 注册
- **长期记忆的语义模型（v3 起）**：SQLite（WAL + 事务）+ FTS5/BM25 召回；每条带证据、`confidence` 与可选 `ttl_days`；同主题新值取代旧值但保留旧证据与 `memory_history`；反思必须引用当前生效的记忆 id，遗忘/到期会让依赖它的反思递归 `invalidated`；`memory_reflect`/`memory_consolidate` 继续提供反思与体检入口
- **混合检索**：BM25 + 向量召回 → RRF 融合 → rerank → 相关性阈值拒答，回答强制 `[片段N]` 引用
- **评测**：Agent / RAG / 记忆 / 故障注入四类自建评测；RAGAS 五指标 + 失败归因、RAG 四档检索消融、SAG2-inspired 稀疏扩展对照（探索）；运行中插话、v3 记忆冲突/到期/反思传播由 pytest 确定性回归覆盖；另有记忆回流最小纵切的 11 项确定性检查（重启→纠正→回滚→遗忘→跟进）
- **主动行为评测**：9 条确定性场景覆盖未来触发/幂等/间隔上限/条件门/审批/拒绝/崩溃恢复/阻塞重试；指标与逐项检查写入 `reports/proactive_*.json`

## 快速开始

要求 Python 3.13+，推荐用 [uv](https://docs.astral.sh/uv/)。

```bash
# 1. 安装依赖（可编辑安装本项目）
uv sync --all-groups

# 2. 配置密钥（只放密钥）
cp .env.example .env    # Windows: copy .env.example .env
#   必填：LLM_API_KEY；RAG 必填：RAG_EMBEDDING_API_KEY、RAG_RERANK_API_KEY
#   插件：API_PROVIDER_KEY

# 3. 启动对话
uv run python main.py
```

不想装包时也可以用 `$env:PYTHONPATH="src"` 后运行 `python main.py`。

`data/` 与 `reports/` 不入版本库：本地评测集、语料与运行态数据留在本机，克隆后需要自行准备，不影响确定性单测。

运行中可以直接输入一行新消息再回车：它会显示 `↳ 收到补充（会在当前任务中继续处理）`，在下一个安全边界与当前任务合并。`exit` / `quit` 退出；`Ctrl+C` 中断当前运行并保存已有对话（目前不会在中断后自动恢复未完成任务；也还不支持 ESC 取消）。

### 主动任务：让 Agent 在对话之外继续推进

主动任务层不是常驻守护进程：它把**长期目标、可执行任务、触发条件与审批记录**放进 SQLite，由外部调度器（cron / systemd timer / 你自己的循环）调用 `tick`。每个 `tick` 运行当时到期的任务，并把可观察事件追加到审计日志和 JSONL 通知。默认不自动执行：写文件、联网、未声明能力的插件都会先进入待审批收件箱。完整设计见 [docs/PROACTIVE_DESIGN.md](docs/PROACTIVE_DESIGN.md)。

```bash
# 1. 建一个长期目标和一个每小时的定时任务
uv run python -m muse.proactive goal add "整理我的 Agent 学习资料" --description "每周产出可复用的笔记"
uv run python -m muse.proactive task add <GOAL_ID> \
  --title "整理最新资料" --instructions "检查新资料，去重并写入笔记" \
  --trigger '{"type":"interval","every_seconds":3600}' --max-runs 10

# 2. 运行一轮到期任务（会调用 Agent；先看清任务与权限）
uv run python -m muse.proactive tick

# 3. 查看并处理需要授权的工具调用
uv run python -m muse.proactive inbox
uv run python -m muse.proactive approve <APPROVAL_ID>
uv run python -m muse.proactive tick

# 4. 查看任务、审批与审计事件
uv run python -m muse.proactive show <TASK_ID>
uv run python -m muse.proactive events <TASK_ID>
```

触发条件还可写成 `{"type":"once","at":"2027-01-01T09:00:00+08:00"}`；`condition` 用注册的命名谓词判断，工程上用 `muse.proactive.triggers` / `conditions` 注入自定义类型。`--approval-policy` 可切换策略，配置见 `proactive.*`（默认 `allow: [cap:read, cap:memory_write]`，其余默认 `ask`）。**边界**：目前只有确定性引擎和 AgentTaskRunner；没有内置常驻循环、Web UI、日历解析、自动条件谓词（需注册）与跨进程租约；同一任务运行中崩溃不会自动重试，需要人看审计后 `task retry`。

## 架构

```mermaid
graph TD
  CLI["CLI / main.py"] --> LOOP["Agent 循环 core/loop"]
  LOOP --> LLM["LLM Provider<br/>OpenAI 兼容接口"]
  LLM --> LOOP
  LOOP --> TOOLS["工具注册表 tools/"]
  TOOLS --> BUILTIN["内置工具<br/>文件 · 时间 · 记忆"]
  TOOLS --> PLUG["插件 plugins/*"]
  PLUG --> MCP["MCP 客户端<br/>stdio server"]
  LOOP --> MEM["长期记忆<br/>SQLite + FTS5/BM25"]
  LOOP --> RAG["RAG 检索"]
  RAG --> BM["BM25 召回"]
  RAG --> DN["向量召回"]
  BM --> RRF["RRF 融合"]
  DN --> RRF
  RRF --> RR["Rerank + 阈值拒答"]
  RR --> LOOP
  LOOP --> CLI
  CLI -.-> EVAL["评测：RAG 指标 / 记忆召回 / pass^k"]
```

两个刻意的边界：**插件是扩展单位，MCP 只是通信协议**，所以 MCP 客户端不内置在核心里，而是 `plugins/mcp_client`；**评测不进运行时链路**，只消费运行时产出的报告与轨迹。

## 配置分层

| 文件 | 放什么 | 是否入库 |
| --- | --- | --- |
| `.env` | 只有密钥（4 个变量名见 `.env.example`） | 否 |
| `config/muse.yaml` | 模型名、base_url、超时与预算、检索参数、路径、插件目录 | 是 |
| `plugins/*/plugin.yaml` | 单个插件的配置（能力列表、端点、超时、密钥变量名） | 是 |
| `prompts/SYSTEM_PROMPT.md` | 人格与工具使用规则 | 是 |

- 任意配置项可用环境变量覆盖，对应关系在 `src/muse/config.py` 的 `ENV_OVERRIDES`
- `MUSE_CONFIG` 可指向另一份 YAML，便于切换环境
- 密钥永远只从环境变量读，不写进 YAML

## 目录结构

```
config/          运行配置（muse.yaml）
prompts/         系统提示词
plugins/         插件（weather: 天气查询；mcp_client: 连接外部 stdio MCP server）
src/muse/
  app/           入口（main、插件 CLI）
  core/          Agent 循环、上下文、消息、工具注册、运行中补充队列（steering）
  memory/       记忆：契约、SQLite 存储/数据访问层、写入服务、反思/体检、召回、可选向量
  proactive/    主动任务：Goal/Task 模型、SQLite 状态机、触发注册表、权限策略、Agent runner、通知器
  providers/     LLM 客户端
  tools/         内置工具（文件读写/编辑/glob/search、时间、8 个记忆工具、RAG 工具）
  rag/           语料入库、混合检索、重排、引用
  jieba_env.py   jieba 缓存目录（data/cache/jieba）与日志的统一配置
  persona/       人格与系统提示词组装
  mcp/           MCP 协议层（client 协议客户端 / 示例 server）
  eval/          评测任务与报告（含 reliability.py 故障注入回归）
data/
  corpus/        原始语料（txt）
  eval/          固定评测集
  memory/ sessions/ traces/ workspace/ rag/chroma/   运行时数据
tests/           pytest 测试（265 条，`uv run pytest -q`）
```

## RAG 使用

RAG 有两个用途：

1. **特定知识问答**：用户问到知识库收录的内容时，模型先调 `rag_search`，再依据片段回答并用 `[片段N]` 标注依据；没有命中就拒答，不编造
2. **普通对话不检索**：只有相关的问题才触发，避免每轮都付检索和精排的成本

### 语料入库（命令行管理）

```bash
# 把小说 / 文档文本导入知识库
uv run python -m muse.rag.ingest --file data/corpus/sanguo.txt --collection sanguo --section-regex "^第[一二三四五六七八九十百零〇\d]+回"

# 更换向量模型后重建
uv run python -m muse.rag.ingest --file data/corpus/sanguo.txt --collection sanguo --replace

# 查看 / 删除知识库
uv run python -m muse.rag.ingest --list
uv run python -m muse.rag.ingest --info sanguo
uv run python -m muse.rag.ingest --delete sanguo
```

入库只支持 txt（可选 `--section-regex` 按章节切分，再按语义/段落滑窗切块），元数据含 `source` / `chunk_index` / `collection` 等通用字段。

## 评测

```bash
# 检索层：只跑 召回 → 排序 → 阈值 → 拒答（便宜、可复现）
uv run python -m muse.eval.rag --retrieval

# 端到端：模型完整 Agent 循环回答，检查答案 / 引用 / 拒答
uv run python -m muse.eval.rag --answers

# 严格知识库模式：只依据检索片段作答，检索不到只说明未收录、不补库外答案
uv run python -m muse.eval.rag --answers --strict

# 端到端 + 官方 RAGAS 质量指标（可选依赖组 eval，先 uv sync --group eval；失败归因随报告一起出）
uv run python -m muse.eval.rag --answers --strict --judge
```

### 质量指标与失败归因（`--judge`）

`--judge` 会在回答评测之后，用**官方 `ragas>=0.4.4` 的 collections 指标**给每条回答打 5 个质量分（都在 0~1，越高越好）：faithfulness、context_precision、context_recall、answer_correctness、answer_relevancy。官方库作为可选依赖组 `eval`（`uv sync --group eval`），不装不影响主程序；实现见 `src/muse/eval/ragas_judge.py`。报告里 `judge_backend` 字段记录 `ragas`，`quality.backend/version/model` 记录明细。

| 指标 | 口径 | 适用样本 |
| --- | --- | --- |
| faithfulness 忠实度 | 回答里的每条事实声明是否有检索片段直接支持 | 检索到上下文的样本（正样本） |
| context_precision 上下文精确率 | 检回片段按顺序的相关性平均精度 | 正样本且检索到上下文 |
| context_recall 上下文召回率 | 参考答案要点被检索片段覆盖的比例 | 正样本且检索到上下文 |
| answer_correctness 回答正确性 | 官方 Factual(0.75)+Semantic(0.25) 连续分；负样本的 reference 是“应拒答、不编造” | 全部有 reference 的样本（负样本用统一拒答参考） |
| answer_relevancy 回答相关性 | 回答是否切题（生成反向问题算相似度） | 正样本 |

<details>
<summary>裁判与指标口径说明</summary>

裁判模型走 `config/muse.yaml` 的 `eval.judge_model`（当前 `deepseek-v4-pro`，留空则用 `llm.model`；`EVAL_JUDGE_MODEL` 可临时覆盖），超时 `eval.judge_timeout_seconds`、并发 `eval.judge_workers` 也在配置里；命令行 `--judge-model` / `--judge-workers` 可单次覆盖。**换裁判后分数不可比**——本文表格里的 0.93 / 0.96 / 1.00 出自 `qwen4-max` 那一轮，换模型只能看同一裁判下的趋势。只走标准 OpenAI 兼容接口（`llm_factory(..., max_tokens=4096)`），不做模型专属适配；换裁判只改配置。这是官方 ragas 的 LLM 裁判，不是人工金标；每条明细落在报告 `sections.answers.rows[*].quality`（官方 collections 指标只给分数/理由文本），可抽查。单条失败只记 `error` 不会让整个评测崩。官方 `answer_correctness` 对"短参考答案 + 详细信息更多的正确回答"会扣分（多出的正确细节被算 FP），只作质量参考，**不参与通过/不通过的二元判定**；通过与否由确定性规则 `answer_ok` 决定，裁判仅用于 `context_recall` 归因和 `judge_failed` 标记（见 `src/muse/eval/diagnose.py`）。

</details>

**失败归因**（`src/muse/eval/diagnose.py`）：回答评测每跑完一次都会写 `sections.answers.summary.failure_attribution`，把未通过确定性规则（`answer_ok`）的用例按证据链归到一个主因——没有调用检索（no_retrieval_call）、检索为空/被阈值过滤/降级、证据没被检索到（evidence_not_retrieved / partially_retrieved）、缺引用（missing_citation）、答案不完整（answer_incomplete）、负样本过度作答（over_answer）、裁判调用失败（judge_failed）等；同时给出 `failed_ids`。逐条定位用的完整数据在 `rows[*].replies[*]`：`run_id`、`check`、`retrievals`（每条检索的候选数/降级/阈值过滤数/命中的片段与上下文原文）、以及 `quality`。`run_id` 与 `data/trace` 的运行日志对应，可以追到同一轮的工具调用。

```bash
# 完整评测：检索 + 回答 + 裁判 + 归因
uv run python -m muse.eval.rag --both --strict --judge
```

### Agent 任务评测（pass^k）

```bash
# 24 条确定性任务，每条独立会话重复 3 轮，统计 pass^k（可靠性）与 pass@k（能力上限）
uv run python -m muse.eval.run
```

工作区默认落在 `data/eval_workspace`（`muse.eval` 包在导入配置前设好），不会碰 `data/workspace` 里的真实文件；要换目录用 `MUSE_WORKSPACE` 覆盖。**每条任务开跑前会切到一个全新空目录**（`data/eval_workspace/MMDD-HHMMSS-NNN/`），上一条任务的文件不可能残留；跑完可以随手删，不影响复现——报告里记的是判定结果，不是工作区路径。


报告写入 `reports/`（不入库），历史报告在 `reports/legacy/`。每跑完一条任务就落一次盘，中途崩了也留下跑过的证据；整轮结束后会在 `reports/SUMMARY.md` 顶部插一段可读摘要（时间、模型、pass^k、逐条结果），不用再手工 tee 日志。本地评测集在 `data/eval/rag_sanguo.json`（`data/` 不入库）。
端到端模式下，开放对话类问题（知识库外的）可能被模型直接作答而非拒答，这是"个人助手 vs 严格客服"的模式边界，见「已知限制」。
严格模式由 `rag.strict_knowledge_only` 开关控制（YAML 默认 `false`，环境变量 `RAG_STRICT_KNOWLEDGE_ONLY=true` 可覆盖，`--strict` 等价于当次强制打开），报告顶层记录 `strict_knowledge_only` 字段。

检索报告的 `latency_by_stage_ms` 给出 `bm25 / dense / fuse / rerank / metadata / setup` 各阶段平均延迟与占比，用来定位检索瓶颈。

### Harness 行为合约与故障注入回归

pass^k 测的是「模型能不能把任务做完」，这里测的是另一件事：**模型使坏或外部依赖抽风时，运行时自己会不会守住边界**。10 条场景走真实 `run_agent`、真实工具和 trace 事件，只把 LLM 响应换成固定脚本（不联网、不花 token）：

- 正常多步编排：读两份文件 → 求和 → 写回结果
- 故障恢复（6 条）：非法 JSON 修复、路径越界拦截、文件不存在后 ls 找回、瞎编工具名纠正、同参重复调用第三次被拦、压缩服务失败时保留完整历史
- 边界收口（2 条）：token 预算熔断、`MAX_STEPS` 上限
- 上下文（1 条）：长对话触发摘要，断言摘要进入下一次请求且被裁原文移出 messages

```bash
uv run python -m muse.eval.reliability --out reports/reliability.json --check
```

当前 **10/10** 通过（baseline 1、故障恢复 6、边界 2、上下文 1）。输出是每条行为合约的 PASS/FAIL 与 `checks` 断言，不是 LLM 准确率；换模型不影响这组回归的结果。

### 主动任务行为合约（确定性）

```bash
uv run python -m muse.eval.proactive --no-report
```

**9/9** 场景通过，安全指标 `unapproved_side_effect_count=0`、`denied_side_effect_count=0`、`crash_auto_rerun_count=0`、`duplicate_run_count=0`。场景包括 `once_completion`、`future_defer`、`idempotency`、`interval_max_runs`、`condition_gate`、`approval_gate`、`denial_gate`、`crash_recovery`、`blocked_retry`；脚本 runner 不联网、不花 token，验证的是状态机/审批/恢复的管线行为，不是模型能力。

### 记忆回流最小纵切（确定性）

```bash
uv run python -m muse.eval.memory_loop --no-report
```

**11/11** 项检查通过，覆盖：写入→快照→重开 SQLite 召回；同 `subject` 纠正取代；提示词只带当前值；Markdown/JSONL 导出保留状态与 history；快照回滚恢复当前事实、审计历史与 FTS；回滚后遗忘传播；记忆→一次性主动跟进、幂等不重复建任务。这是不调用 LLM 的管线回归，不是模型能力分数。

### 记忆抽取质量（真实 LLM，内部留出集）

```bash
uv run python -m muse.eval.memory_extract
uv run python -m muse.eval.memory_extract --limit 3 --no-report   # 小样本试跑
```

28 个先标注再首跑的场景 / 26 条必需记忆、29–31 条允许但非必需的候选；真实 `deepseek-flash` 两轮都命中 **26/26**、精确 case **28/28**、陷阱泄漏 **0**、证据可核对率 **100%**、错误 **0**。首轮 28 次调用共 17,680 tokens、44.3 秒；候选数在 29 与 31 之间波动（允许的多提取，不是错）。这验证了当前抽取器在**这批内部场景**上可用，但 100% 顶部效应说明还需要更难、更多来源的盲测，不能外推为线上准确率；评测只测“候选抽取”，不代替写入后的冲突/遗忘行为回归。

## 插件

```bash
# 查看已加载插件
uv run python -m muse.app.plugins_cli list
```

新增插件只需在 `plugins/<name>/` 放一个 `plugin.yaml` 和 `plugin.py`，说明工具名、参数和实现，启动时自动发现。单个插件加载失败只记录错误，不影响 Agent 启动。

### 接外部 MCP server（插件方式，加一条配置即可）

定位上区分两件事：**插件是扩展单位**（发现 / 启停 / 隔离 / 卸载），**MCP 是通信协议**（JSON-RPC 握手 / `tools/list` / `tools/call`）。所以 MCP 客户端不内置在核心里，而是 `plugins/mcp_client` 这个插件，`src/muse/mcp/` 只保留协议层 `client.py` 和一个最小示例 server（也用于测试）。接一个新 server 只需要在 `plugins/mcp_client/plugin.yaml` 的 `settings.servers` 里加一项：

```yaml
# plugins/mcp_client/plugin.yaml
settings:
  servers:
    - name: fs                # 命名空间；工具注册成 fs__<工具名>
      command: ["npx.cmd", "-y", "@modelcontextprotocol/server-filesystem", "data/workspace"]
      env:
        API_TOKEN: "${HOST_API_TOKEN}"   # 密钥只写变量名，启动时从宿主环境变量展开
      timeout_seconds: 9      # 可选，默认 9
      cwd: data/workspace     # 可选，相对路径基于项目根
      enabled: true           # 可选，默认 true
```

- 插件启动时对每个 server 依次握手（`initialize`）→ `tools/list` → 包装成 Agent 工具；schema 由 server 提供，入参经 Pydantic 统一校验
- 不同 server 的工具名以 `<server>__` 前缀隔离，撞名不会互相覆盖；单个 server 连不上/超时只记在该插件的 `warnings` 里（`python -m muse.app.plugins_cli list` 可见），其他 server 照常可用；插件卸载/重载时自动关闭子进程
- 工具执行走正常超时；超时/断连/`isError` 都包装成 `FatalToolError`，因为外部工具可能有副作用，不鼓励模型盲目重试
- 目前只实现 stdio transport，不是完整 MCP 规范（没有 SSE/HTTP、resources/prompts、sampling）
- `src/muse/mcp/` 两层：`client.py` 协议客户端、`server.py` 最小示例 server

## 记忆系统

设计取舍、数据模型、写入管线与演进路线见 [docs/MEMORY_DESIGN.md](docs/MEMORY_DESIGN.md)。

```bash
# 确定性评测（不联网）：Recall@k / MRR / 过期泄漏 / 冲突取代 / 遗忘 / 隔离
python -m muse.eval.memory

# 记忆回流最小纵切（不联网、不花 token）
python -m muse.eval.memory_loop --no-report

# 手动推进到期的记忆任务（默认使用配置的 data/memory/memory.db）
python -m muse.memory.worker --max-jobs 1

# 可选：开启向量融合（config/muse.yaml 的 memory.use_vectors: true）后建索引
python -m muse.memory.vectors index        # 只补没有向量的 active 记忆
python -m muse.memory.vectors index --force

# 可读导出、快照与回滚（快照不包含派生向量；恢复后重建 FTS）
python -m muse.memory.portable export --format markdown -o reports/memory-export.md
python -m muse.memory.portable snapshot create --name handoff
python -m muse.memory.portable snapshot list
python -m muse.memory.portable snapshot restore <快照.json> --yes
```

- 数据在 `data/memory/memory.db`（运行时数据，不入库）；模型工具为 `memory_search` / `memory_get` / `memory_remember` / `memory_correct` / `memory_forget` / `memory_reflect` / `memory_consolidate` / `memory_followup`。旧的 v3 工具名已从模型面移除
- 每条记忆有稳定 `id`、`kind`、单值主题键 `subject_key`、重要度、置信度、**证据链**、有效期、召回计数，以及 `active` / `disputed` / `superseded` / `expired` / `invalidated` 状态；原始 Episode 只增不改，写入/取代/争议/纠正/遗忘都留审计
- `memory_search` 可同时查找语义记忆与原始对话（`kind=episode` 只查原文，`time_range` 可按时间过滤），`memory_get` 能看完整证据、链接、历史和 Episode 时间线；`memory_remember` 只接受当前用户原话作证据，`memory_correct` 写新版本而不是原地覆写；`memory_forget` 只软遗忘，不删 Episode 原文。`ttl_days>0` 的临时信息到期自动不再召回，遗忘/到期会沿 `derived_from` 让依赖它的洞见递归 `invalidated`；`memory_consolidate` 结算到期并返回生效/争议数量、抽取作业状态，不会自行编造总结
- 当前默认只用 FTS5/BM25 召回（中文 jieba 分词 + 二元组/单字兜底）；`memory.use_vectors` 打开后与 RAG 共用 embedding 配置做 RRF 融合
- `memory_followup(memory_id, at)` 只接受 active 记忆与未来时间；同一记忆+同一时间只会创建一次任务，到点后仍由 `muse-proactive tick` 通过策略和审批执行，不是即时执行
- 快照保存记忆与审计历史，不保存派生向量；`snapshot restore --yes` 恢复所选范围（默认整库）前会先清除该范围内的当前行，因此它是回滚工具而不是合并工具
- v4 的模型抽取只产候选：`muse-memory-worker`（或 `muse` 启动/退出的有界 drain）消费 `extract_episode` 作业，先校验封存原文的 hash，再逐条经过 `MemoryService` 校验证据、去重、取代或争议判定；每个候选的写入结果在 `memory_candidates` 可查。`muse --no-memory-worker` 关闭 CLI 自动推进；worker 不是常驻守护进程，失败重试采用租约与退避（`retry_after_seconds × attempts`）
- 读取侧：system prompt 的 `build_memory_prompt` 与 `memory_search` 共用 `assemble_memory_context`。常驻只取 `identity/preference` 且 `importance>=4` 的稳定画像；相关记忆按 FTS/词面、可选向量、激活分与证据强度竞争（激活分参考重要度、置信度、近因、访问次数、证据数与争议状态），按 `context_max_chars` 逐行装入并用 `dropped` 记录未入选；`disputed` 不混入正常结果，单独最多取 `min(top_k, 4)` 条并要求先向用户澄清。默认只允许 `sensitivity=normal`，`private/local_only` 不进入默认上下文，也不发送给云端 embedding；显式允许其他敏感级别只能由调用方能力开启，prompt 不能开启

### 配置分层（记忆相关）

| 配置项 | 位置 | 默认 |
| --- | --- | --- |
| `memory.top_k` | `config/muse.yaml` | 8（每轮按需召回条数，不含常驻画像） |
| `memory.use_vectors` | `config/muse.yaml` | false |
| `memory.context_max_chars` | `config/muse.yaml` | 2400（长期记忆注入的字符预算） |
| `memory.pinned_top_n` | `config/muse.yaml` | 5（常驻画像上限，不占按需召回额度） |
| `memory.recall.*` | `config/muse.yaml` | 常驻画像规则、可读敏感级、FTS 候选数；`activation.*` / `relevance.*` / `ranking.*` 分别放激活分、相关性分与总分权重/冲突配额 |
| `memory.extractor.*` | `config/muse.yaml` | LLM 候选抽取模型（留空跟随 `llm.model`）与内容/消息/提示字符上限 |
| `memory.worker.*` | `config/muse.yaml` | 任务租约 300 秒、退避基数 60 秒、默认每次 drain 20 条 |
| 环境变量覆盖 | `MEMORY_TOP_K` / `MEMORY_USE_VECTORS` / `MEMORY_CONTEXT_MAX_CHARS` / `MEMORY_PINNED_TOP_N` / `MUSE_MEMORY_FILE` / `MUSE_MEMORY_SNAPSHOT_DIR` | 可选 |

读取、抽取与 worker 的阈值统一从 `muse.config.CONFIG.memory` 读取，不再把权重散成各模块常量；四个旧环境变量继续覆盖 `memory` 顶层字段，嵌套阈值直接改 YAML。

### 记忆设计的边界

- 事实写入有两条路：模型可在对话中主动调 `memory_remember`；CLI 会话封存后也会由 `MemoryExtractor` 异步产候选，但候选必须经过 `MemoryService` 的证据/冲突校验才会生效。自动抽取目前只在启动、退出或手动 `muse-memory-worker` 时推进（不保证每轮立即完成）；`memory_consolidate` 是确定性的到期结算/体检，不是 LLM 总结
- 不做主观衰减/按遗忘概率删记忆、知识图谱、时间线问答、跨设备同步；早期 `memory_items` 缺列时只会非破坏性补列（不重写旧行），不保证兼容 v2 数据模型
- 目前落地的是 v4 的 Episode、证据链、争议/纠正、失效传播、持久化作业队列、LLM extractor、事件驱动 worker 与候选审计（另含导出/快照/跟进纵切），以及 8 个 v4 记忆工具面（含 `search_episodes` 原文检索）、类型化常驻 + 按需召回、字符预算、冲突提示与默认隐私过滤；关系/自我投影、程序记忆、完整六变量衰减排序、按类型配额与渐进披露、真实模型抽取质量、LLM 语义冲突与行为留出评测尚未实现
- 记忆评测里的 47 条 / 21 查询是手工构造集，只证明管线行为；生命周期与 v4 工具契约由 `tests/test_memory_lifecycle.py`、`tests/test_memory_integrity.py`、`tests/test_memory_recall_context.py` 与 `tests/test_memory_v4_tools.py` 覆盖

## 已知限制

- **拒答模式边界**：默认是"个人助手 + 可选知识库检索"，开放问答可能绕过拒答；需要严格客服模式时打开 `rag.strict_knowledge_only`（或评测加 `--strict`），知识/事实类问题强制先 `rag_search`、只依据片段作答并标注引用，检索不到只说明未收录。最新一轮（2026-12-16，30 条集）严格模式正样本正确率 20/20、负样本拒答 10/10、top-1 命中 19/20；此前 p19 缺关键词"七星灯"、n05 拒答但附了无关片段被口径判 fail，两处已修复并回归。默认模式负样本因允许补库外常识，拒答口径不适用。
- **检索指标口径**：正样本按"返回 top-n 中有片段包含全部关键词"计命中，top-1 另计；负样本按阈值拒答计；端到端负样本按"回答里出现拒答表述"判定，是字符串口径而非人工/语义评判
- **检索消融口径**：`muse.eval.rag_ablation` 的四档共享同一次 BM25 / dense 候选；仅 `hybrid_rerank` 有 0~1 精排阈值可算拒答，前三档只报正样本命中与耗时。旧 30 条与首跑前新写的留出 30 条上，混合+精排都是正样本 top-3 20/20、top-1 19/20、负样本拒答 10/10；同时纯向量 top-3 在 40 条正样本上为 35/40，高于 RRF 混合的 31/40。这是一轮单次对照，不是显著性检验
- **SAG2-inspired 扩展不是论文复现**：`muse.rag.sag2_lite` 用现有 cross-encoder rerank 分近似 SAG2 的 decision model，只用 BM25 top-20 作初始池（论文 B=100），没有 Jev、FTS5 超图或多轮打分。开发集 19/20、留出集 17/20，低于默认混合链的 20/20；因此默认链路不变，结果只作为探索记录，不能把论文报告的数字当成本项目结果
- **入库格式**：仅 txt，扫描版 PDF / 图片 / 网页抓取尚未支持
- **记忆召回指标是构造集**：`muse.eval.memory` 的 21 条查询为手工构造（47 条记忆、21 查询，Recall@8=100% / MRR=0.921）；规模小，只证明管线行为正确，不代表真实用户分布下的效果
- **主动任务层边界**：`muse.proactive` 是确定性调度/审批/状态机内核，不是内置守护进程；条件触发需显式注册谓词；崩溃中的 `running` 任务按保守策略转 `blocked`，不自动重跑（避免重复副作用），由审计后人工 `task retry`；审批恢复前只执行被批准的那一次工具调用，工具参数来自持久化审批记录

## 测试

```bash
uv run pytest -q
```
