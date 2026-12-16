# Muse 缪斯

一个面向个人使用的小型 AI Agent 运行时：**工具调用循环 + 插件化扩展 + 长期记忆 + 混合检索 RAG**。
不依赖 LangChain / LlamaIndex 等 Agent 框架，核心循环、上下文管理和工具协议都是自研的，方便理解每一层的边界，也方便按需改造。

## 能力一览

- **Agent 循环**：OpenAI 兼容的 function calling 循环，带预算控制（最大步数、token 预算、全局超时、单工具超时、重试）、上下文裁剪与历史压缩；支持流式输出（`on_token` 回答、`on_reasoning` 思考、`on_tool` 工具事件回调；CLI 用 rich 着色实时打印，`--hide-thinking` 可隐藏思考）
- **工具系统**：内置文件读写、`get_time`、长期记忆 `remember` / `forget`，以及 RAG 工具 `rag_search` / `rag_list_collections`
- **插件系统**：扫描 `plugins/<name>/plugin.yaml`，单个插件失败不影响启动，也不会拖垮启动流程；已内置天气插件（走多能力 API 服务商，密钥与地址都在插件配置里）
- **MCP 外部生态**：MCP 客户端是一个普通插件（`plugins/mcp_client`），在它的 `plugin.yaml` 的 `settings.servers` 里加一项就能接入任意 stdio MCP server（握手 → `tools/list` → `tools/call`），工具自动以 `<server>__<tool>` 注册；命名空间避免撞名，单个 server 连不上只记提示、不影响其他 server 和 Agent 启动
- **长期记忆（v2）**：SQLite 单库 `data/memory/memory.db`（WAL + 事务），记忆按 `scope / category / subject / content / importance / status` 建模，全字段见 [docs/MEMORY_DESIGN.md](docs/MEMORY_DESIGN.md)；模型通过 `remember` / `memory_recall` / `memory_list` / `memory_update` / `memory_forget` 主动读写，同 `subject` 新值取代旧值并保留历史（`memory_history`），可软删除、可追溯；召回 = 常驻画像（高重要度 profile/preference）+ FTS5/BM25 按需 top-k（可选向量 RRF 融合，配置 `memory.use_vectors`，异常自动降级），每轮按当前输入重新召回
- **记忆评测**：`python -m muse.eval.memory` 跑确定性跨会话场景（写入/去重/取代/遗忘/隔离/向量融合），输出 Recall@k / MRR / Top-1 / 过期泄漏数，报告写入 `reports/`
- **混合检索 RAG**：BM25 + 向量召回 → RRF 融合 → 云端/本地 rerank → 相关性阈值拒答；回答强制 `[片段N]` 引用
- **评测**：30 条固定 RAG 评测集（20 正样本 + 10 负样本），检索层（召回 / top-1 / 负样本拒答 / 延迟）与端到端回答（正确性 / 引用 / 拒答）分开统计；另有 Agent 任务的 pass^k / pass@k 评测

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

裁判模型走 `config/muse.yaml` 的 `eval.judge_model`（当前 `qwen4-max`，留空则用 `llm.model`；`EVAL_JUDGE_MODEL` 可临时覆盖），超时 `eval.judge_timeout_seconds`、并发 `eval.judge_workers` 也在配置里；命令行 `--judge-model` / `--judge-workers` 可单次覆盖。只走标准 OpenAI 兼容接口（`llm_factory(..., max_tokens=4096)`），不做模型专属适配；换裁判只改配置。这是官方 ragas 的 LLM 裁判，不是人工金标；每条明细落在报告 `sections.answers.rows[*].quality`（官方 collections 指标只给分数/理由文本），可抽查。单条失败只记 `error` 不会让整个评测崩。官方 `answer_correctness` 对"短参考答案 + 详细信息更多的正确回答"会扣分（多出的正确细节被算 FP），只作质量参考，**不参与通过/不通过的二元判定**；通过与否由确定性规则 `answer_ok` 决定，裁判仅用于 `context_recall` 归因和 `judge_failed` 标记（见 `src/muse/eval/diagnose.py`）。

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

> 为什么不是“清空旧目录”：本机 Python 进程的删除会被文件系统层丢掉（`os.remove` 不报错但文件还在，`rmtree` 永远 `WinError 145`），清理不可靠，所以改成每条任务换新目录。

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

## 已知限制

- **拒答模式边界**：默认是"个人助手 + 可选知识库检索"，开放问答可能绕过拒答；需要严格客服模式时打开 `rag.strict_knowledge_only`（或评测加 `--strict`），知识/事实类问题强制先 `rag_search`、只依据片段作答并标注引用，检索不到只说明未收录。最新一轮（2026-12-16，30 条集）严格模式正样本正确率 20/20、负样本拒答 10/10、top-1 命中 19/20；此前 p19 缺关键词"七星灯"、n05 拒答但附了无关片段被口径判 fail，两处已修复并回归。默认模式负样本因允许补库外常识，拒答口径不适用。
- **检索指标口径**：正样本按"返回 top-n 中有片段包含全部关键词"计命中，top-1 另计；负样本按阈值拒答计；端到端负样本按"回答里出现拒答表述"判定，是字符串口径而非人工/语义评判
- **入库格式**：仅 txt，扫描版 PDF / 图片 / 网页抓取尚未支持
- **记忆召回指标是构造集**：`muse.eval.memory` 的 21 条查询为手工构造（47 条记忆、21 查询，Recall@8=100% / MRR=0.921）；规模小，只证明管线行为正确，不代表真实用户分布下的效果

## 测试

```bash
uv run pytest -q
```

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
