# Muse

**A small, framework-free AI agent runtime in Python** — tool-calling loop, plugins & MCP, streaming, long-term memory, hybrid RAG, and a pass^k evaluation harness.

面向个人使用的小型 AI Agent 运行时：**工具调用循环 + 插件化扩展 + 长期记忆 + 混合检索 RAG**。不依赖 LangChain / LlamaIndex 等 Agent 框架，核心循环、上下文管理和工具协议都是自研的，方便理解每一层的边界，也方便按需改造。

![Python](https://img.shields.io/badge/python-3.13-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Tests](https://img.shields.io/badge/tests-161%20passed-brightgreen)

<!-- TODO: 录一段真实对话后替换为 ![demo](docs/images/demo.png) -->

## 实测数据

| 能力 | 结果 |
| --- | --- |
| Agent 任务（24 条 × 3 轮，自建） | **pass^3 24/24**，平均 2.65 步 / 6282 token |
| RAG 严格模式（30 条固定集） | 正样本 **20/20**、负样本拒答 **10/10**、top-1 命中 19/20 |
| RAGAS（judge = qwen4-max） | Faithfulness **0.93** / Context Precision 0.96 / Context Recall 1.00 |
| 记忆召回（47 条 / 21 查询，构造集） | Recall@8 **100%**、MRR **0.92** |
| 单元测试 | **161 passed** |

数字的**口径、任务分布、裁判模型与复现命令**见 [docs/eval.md](docs/eval.md)；原始报告在 `reports/`（不入库）。全部评测集为自建，没有 held-out 划分——证明的是管线正确与链路稳定，不代表通用能力。

## 它做了什么

- **工具调用循环**：预算控制（步数 / token / 全局超时 / 单工具超时 / 重试）、上下文裁剪、历史压缩、流式输出（`on_token` / `on_reasoning` / `on_tool`）
- **插件系统**：扫描 `plugins/<name>/plugin.yaml` 自动发现，单插件失败只记错误、不影响启动
- **MCP**：客户端做成普通插件（`plugins/mcp_client`），加一条配置接入任意 stdio server，工具自动以 `<server>__<tool>` 注册
- **长期记忆**：SQLite（WAL + 事务）+ FTS5/BM25 召回，同 `subject` 新值取代旧值并保留 `memory_history` 审计
- **混合检索**：BM25 + 向量召回 → RRF 融合 → rerank → 相关性阈值拒答，回答强制 `[片段N]` 引用
- **评测**：RAGAS 五指标 + 失败归因、记忆 Recall@k / MRR、Agent 任务 pass^k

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
  core/          Agent 循环、上下文、消息、工具注册
  memory/       记忆：契约、SQLite 存储、FTS 分词、写入管线、召回、可选向量
  providers/     LLM 客户端
  tools/         内置工具（文件读写、时间、记忆、RAG 工具）
  rag/           语料入库、混合检索、重排、引用
  jieba_env.py   jieba 缓存目录（data/cache/jieba）与日志的统一配置
  persona/       人格与系统提示词组装
  mcp/           MCP 协议层（client 协议客户端 / 示例 server）
  eval/          评测任务与报告
data/
  corpus/        原始语料（txt）
  eval/          固定评测集
  memory/ sessions/ traces/ workspace/ rag/chroma/   运行时数据
tests/           pytest 测试（161 条，`uv run pytest -q`）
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


报告写入 `reports/`（不入库），历史报告在 `reports/legacy/`。每跑完一条任务就落一次盘，中途崩了也留下跑过的证据；整轮结束后会在 `reports/SUMMARY.md` 顶部插一段可读摘要（时间、模型、pass^k、逐条结果），不用再手工 tee 日志。评测集在 `data/eval/rag_sanguo.json`。
端到端模式下，开放对话类问题（知识库外的）可能被模型直接作答而非拒答，这是"个人助手 vs 严格客服"的模式边界，见「已知限制」。
严格模式由 `rag.strict_knowledge_only` 开关控制（YAML 默认 `false`，环境变量 `RAG_STRICT_KNOWLEDGE_ONLY=true` 可覆盖，`--strict` 等价于当次强制打开），报告顶层记录 `strict_knowledge_only` 字段。

检索报告的 `latency_by_stage_ms` 给出 `bm25 / dense / fuse / rerank / metadata / setup` 各阶段平均延迟与占比，用来定位检索瓶颈。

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

# 可选：开启向量融合（config/muse.yaml 的 memory.use_vectors: true）后建索引
python -m muse.memory.vectors index        # 只补没有向量的 active 记忆
python -m muse.memory.vectors index --force
```

- 数据在 `data/memory/memory.db`（运行时数据，不入库）；模型工具为 `remember` / `memory_recall` / `memory_list` / `memory_update` / `memory_forget`
- 每条记忆有稳定 `id`、主题键 `subject`、重要度 `importance` 与 `status`（`active` / `superseded` / `expired`），更新写 `memory_history` 审计
- 当前默认只用 FTS5/BM25 召回（中文 jieba 分词 + 二元组/单字兜底）；`memory.use_vectors` 打开后与 RAG 共用 embedding 配置做 RRF 融合

### 配置分层（记忆相关）

| 配置项 | 位置 | 默认 |
| --- | --- | --- |
| `memory.top_k` | `config/muse.yaml` | 8（每轮按需召回条数，不含常驻画像） |
| `memory.use_vectors` | `config/muse.yaml` | false |
| 环境变量覆盖 | `MEMORY_TOP_K` / `MEMORY_USE_VECTORS` / `MUSE_MEMORY_FILE` | 可选 |

### 记忆设计的边界

- 事实提取目前由模型在对话中主动调 `remember` 完成；自动抽取（consolidate）是预留接口，尚未接入每轮对话
- 衰减/冷热排序、知识图谱、跨设备同步没有做，理由见设计文档

## 已知限制

- **拒答模式边界**：默认是"个人助手 + 可选知识库检索"，开放问答可能绕过拒答；需要严格客服模式时打开 `rag.strict_knowledge_only`（或评测加 `--strict`），知识/事实类问题强制先 `rag_search`、只依据片段作答并标注引用，检索不到只说明未收录。最新一轮（2026-12-16，30 条集）严格模式正样本正确率 20/20、负样本拒答 10/10、top-1 命中 19/20；此前 p19 缺关键词"七星灯"、n05 拒答但附了无关片段被口径判 fail，两处已修复并回归。默认模式负样本因允许补库外常识，拒答口径不适用。
- **检索指标口径**：正样本按"返回 top-n 中有片段包含全部关键词"计命中，top-1 另计；负样本按阈值拒答计；端到端负样本按"回答里出现拒答表述"判定，是字符串口径而非人工/语义评判
- **入库格式**：仅 txt，扫描版 PDF / 图片 / 网页抓取尚未支持
- **记忆召回指标是构造集**：`muse.eval.memory` 的 21 条查询为手工构造（47 条记忆、21 查询，Recall@8=100% / MRR=0.921）；规模小，只证明管线行为正确，不代表真实用户分布下的效果

## 测试

```bash
uv run pytest -q
```
