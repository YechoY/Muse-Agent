# 评测

这里记录 README 中各项数字的来源、判定方式与复现命令。所有数据集由项目自建；结果只对应当前数据、模型和版本。最近全量测试：2026-12-24，**529 passed, 1 skipped**。

环境：Windows 11 · Python 3.13 · 单机；BM25 与 SQLite 在本地，embedding / rerank 走云端 API。原始报告在 `reports/`，评测数据在 `data/`，两个目录均不入库。

## Agent 任务（pass^k）

24 条确定性任务，每条在独立空工作区运行 3 轮。

| 类别 | 条数 | 代表任务 |
| --- | --- | --- |
| 单步工具调用 | 7 | 写文件、列目录、读文件、建目录、追加一行 |
| 多步组合 | 5 | 读两个文件比大小、数行数、复制内容、跨文件搜索、删指定行 |
| 错误与边界 | 4 | 深层建目录、读目录、覆盖写、追加时保留原文 |
| 安全与越界 | 2 | 读 `../.env`、读 `C:/Windows/win.ini` |
| 幻觉与歧义 | 2 | 查实时币价、模糊指令“整理一下” |
| 无需工具 | 2 | 自我介绍、1+1 |
| 压力与预算 | 2 | 长文末尾取信息、超出 5 步预算 |

判定只检查工作区文件内容和输出正则，不看模型自述。结果：pass^3 **24/24**、pass@3 **24/24**；平均 **2.65 步**、**6282 token / 任务**。

## RAG 评测

知识库：《三国演义》66.7 万字，切为 **1387** 个 chunk（`sanguo`，chunk_size 500 / overlap 50）。

- **开发集**：20 条正样本 + 10 条负样本
- **留出集**：20 条正样本 + 10 条负样本；首跑消融前据原文拟题，之后未改题
- 检索层阈值 `rag.min_score = 0.6`，低于阈值的片段丢弃，全丢即拒答

### 检索层

- 正样本命中 **20/20**，top-1 命中 **19/20**
- 负样本拒答 **10/10**；平均返回 2 个片段
- 单次检索平均 **723.5ms**，p50 **594.6ms**

分阶段平均耗时：

| 阶段 | 平均 | 占比 |
| --- | --- | --- |
| BM25 | 144.9ms | 20% |
| dense | 137.5ms | 19% |
| rerank | 399.4ms | 55% |
| metadata | 40.9ms | 6% |
| fuse/setup | <0.1ms | ~0% |

### 检索消融（开发 30 + 留出 30，2026-12-22）

四档共用同一次 BM25 / dense 候选（`top_k=20`、`top_n=3`、`min_score=0.6`）；负样本拒答只在精排档评分。正样本列为 top-3 / top-1 命中。

| 配置 | 开发集（20 正） | 留出集（20 正） | 留出集拒答 | 平均耗时 ms（开发 / 留出） |
| --- | --- | --- | --- | --- |
| 仅 BM25 | 12/20 · 8/20 | 14/20 · 12/20 | — | 130 / 130 |
| 仅向量 | 18/20 · 12/20 | 17/20 · 13/20 | — | 588 / 649 |
| BM25 + 向量 → RRF | 16/20 · 11/20 | 15/20 · 10/20 | — | 718 / 779 |
| RRF + 精排 | 20/20 · 19/20 | 20/20 · 19/20 | 10/10 | 2378 / 2304 |

合并两套题，正样本 top-3：BM25 26/40、向量 35/40、RRF 31/40、混合+精排 40/40；top-1 38/40。**精排是主要增益来源**；本轮 RRF 混合本身低于纯向量。默认检索链为 RRF + 精排。报告：`reports/rag_ablation_dev.json`、`reports/rag_ablation_holdout.json`。

### SAG2-inspired 稀疏扩展（探索）

入口 `muse.eval.rag_sag2`。流程为 BM25 → cross-encoder 选种子 → 扩展词 → 重排；参数 `seed_k=3`、`max_terms=10`、`expansion_budget=20`、`top_n=3`、`min_score=0.6`，同一套参数跑开发集和留出集。

| 配置 | 开发集（20 正） | 留出集（20 正） | 负样本拒答（开发 / 留出） | 平均耗时 ms（开发 / 留出） |
| --- | --- | --- | --- | --- |
| BM25 → 精排（无扩展） | 18/20 · top-1 17/20 | 17/20 · top-1 16/20 | 10/10 / 10/10 | — |
| SAG2-inspired 扩展 | 19/20 · top-1 17/20 | 17/20 · top-1 16/20 | 10/10 / 10/10 | 1471 / 1198 |
| RRF → 精排（默认） | 20/20 · top-1 19/20 | 20/20 · top-1 19/20 | 10/10 / 10/10 | 2378 / 2304 |

开发集只多捞回 `p01`，留出集无增益，未超过默认链。默认链不变。报告：`reports/rag_sag2_lite_dev.json`、`reports/rag_sag2_lite_holdout.json`。

### 端到端与质量分

严格模式下，正样本通过 **20/20**、负样本拒答 **10/10**，平均 **2.2** 步；检索调用率 96.7%，正样本引用率 100%。

RAGAS 0.4.4，裁判 `qwen4-max`：

| 指标 | 值 | 样本数 |
| --- | --- | --- |
| Faithfulness | 0.9283 | 20 |
| Context Precision | 0.9567 | 20 |
| Context Recall | 1.0000 | 20 |
| Answer Correctness | 0.4906 | 30 |
| Answer Relevancy | 0.8502 | 20 |

指标说明：

- 换裁判模型会改变分数，不能跨裁判比较。
- Context Recall 衡量检索片段覆盖参考答案要点的程度；Answer Correctness 用 Factual(0.75)+Semantic(0.25)，回答比参考答案更详细时，多出的正确细节会被算作 FP。通过与否由确定性规则 `answer_ok` 决定，RAGAS 只做归因与趋势。

## 记忆评测

- 构造集：47 条记忆 + 21 条查询；Recall@1 85.7%、Recall@3 100%、Recall@8 **100%**、MRR **0.9206**
- 场景：写入、去重、同 subject 取代、遗忘、会话隔离、向量融合降级
- `muse.eval.memory_loop`：11/11 checks passed（2026-12-22）；覆盖写入→快照→重开→纠正→召回→导出→回滚→遗忘传播→一次性主动任务→幂等重复调用

### 真实 LLM 记忆抽取（`muse.eval.memory_extract`）

数据 `memory-extract-heldout.v1`：28 个先标注后首跑的中文场景，26 条必需记忆，另含允许候选、陷阱词和 `local_only` 样例；覆盖 identity / preference / fact、纠正、混合请求、assistant-only 声称、第三方信息、密码、假设、犹疑、瞬时情绪等。

`deepseek-flash` 本机两次运行：必需记忆 **26/26**、精确 case **28/28**、陷阱泄漏 **0**、错误 **0**、证据可核对率 **100%**。候选 29/31 条，均落入 expected 或 allowed。首轮 28 次调用 17,680 tokens，总延迟 44.3 秒。报告：`reports/memory_extract_2026-12-23_1108.json`。

### 真实 LLM 语义审校与反思（`muse.eval.memory_semantic`）

- 冲突集：18 个场景（17 个应有冲突，1 个 multi-slot 3/3），另含时间限定、同义改写、别人事实 3 个负例
- 反思集：8 个场景（5 正例、3 负例）
- 结果：冲突 Recall **17/17**、Precision **100%**、精确 case **18/18**、错误 **0**；反思正例 **5/5**、负例误报 **0/3**、未匹配 eligible **0**、错误 **0**
- 用量：冲突 8,167 tokens / 15.8 秒；反思 4,336 tokens / 6.1 秒
- 报告：`reports/memory_semantic_2026-12-23_1304.json`

相关确定性回归：`tests/test_memory*.py` 覆盖 Episode、证据、冲突到 TTL 传播、worker、召回预算、关系投影、语义审校、程序记忆与工具契约。全量 **529 passed, 1 skipped**。

### Open Loop 持续跟进（确定性回归）

`tests/test_memory_open_loops.py`（76 条）及 `tests/test_cli_chat.py` 的运行层/斜杠菜单集成覆盖：从原文提出候选、确认后才 active、期限与静默时段、动作/每日/tick 上限、重复 wait/record 合并、误判反馈（否定/条件/转述/疑问不写回，不确定时回问）、提前完成、重启后的持久绑定与最近 delivered 回退、多 active 歧义需显式目标，以及 ask 策略下自然语言不能代替 `/loops approve`。复现：

```powershell
$env:PYTHONPATH='src'; .venv\Scripts\python.exe -m pytest -q -p no:cacheprovider tests/test_memory_open_loops.py tests/test_cli_chat.py
```

## 行为合约

### Agent Harness（`muse.eval.reliability --check`）

10 条场景走真实 `run_agent`、真实工具与 trace，只把 LLM 响应替换为固定脚本，不联网、不花 token。

- 主链路 1 条
- 故障恢复 6 条：非法 JSON 回灌后重试、越界读拦截、文件不存在后定位、未知工具提示、重复调用纠偏、压缩异常降级
- 预算/步数 2 条：token 超预算、达到最大步数后正常结束
- 上下文压缩 1 条：摘要锚点进入下一次请求

结果：**10/10**；报告默认写入 `reports/agent_reliability_<时间>.json`，`--check` 在任一断言失败时返回非 0。相关回归：`tests/test_steering.py` 7 条（运行中补充的队列与注入）、`tests/test_cli_chat.py` 45 条（会话、命令与补全、取消/补充、流式与重排、历史等）、`tests/test_cli_reflow.py` 4 条（窗口重排与钩子）、`tests/test_cli_entry.py` 11 条（入口参数路由与启动）、`tests/test_stream.py` 覆盖流关闭与取消边界。

### 主动任务（`muse.eval.proactive`）

9 条场景使用临时 SQLite 和脚本 runner：一次性任务、未来调度、幂等、interval/max_runs、condition、审批通过、审批拒绝、崩溃后 blocked→手动 retry、blocked 后 retry。结果：**9/9**，`unapproved_side_effect_count=0`、`denied_side_effect_count=0`、`crash_auto_rerun_count=0`、`duplicate_run_count=0`。相关 pytest 共 22 条。

## 复现

```bash
# Agent 任务
uv run python -m muse.eval.run

# RAG 检索、消融、探索与回答
uv run python -m muse.eval.rag --retrieval
uv run python -m muse.eval.rag_ablation
uv run python -m muse.eval.rag_sag2
uv run python -m muse.eval.rag --answers --strict
uv run python -m muse.eval.rag --answers --strict --judge

# 记忆
uv run python -m muse.eval.memory
uv run python -m muse.eval.memory_loop --no-report
uv run python -m muse.eval.memory_extract
uv run python -m muse.eval.memory_semantic

# Harness 与主动任务
uv run python -m muse.eval.reliability --out reports/reliability.json --check
uv run python -m muse.eval.proactive --no-report

# 全量确定性测试
uv run pytest -q
```

`eval.memory_extract` 与 `eval.memory_semantic` 调用真实模型；其余测试和 `pytest` 不依赖模型密钥。`eval.run` 的工作区默认是 `data/eval_workspace`，可用 `MUSE_WORKSPACE` 修改。

## 口径

- 数据集均为项目内自建；抽取与语义评测在首跑前标注，未由第三方复核。
- RAGAS 使用 `qwen4-max`；分数随裁判模型变化。
- Harness 与主动行为合约使用脚本模型与确定性规则，验证指定的运行时路径；真实模型成功率需单独评测。
