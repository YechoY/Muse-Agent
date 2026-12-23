# 评测口径与复现

这份文档回答一个问题：**README 里那些数字是怎么来的、口径是什么、边界在哪。**

- 最近一次完整运行：**2026-12-16**；RAG 检索消融与留出集：**2026-12-22**；Harness 故障注入回归：**2026-12-22**
- 运行环境：Windows 11 · Python 3.13 · 单机；BM25 与 SQLite 在本地，embedding / rerank 走云端 API
- 原始报告写在 `reports/`（不入库，含大体量与逐条回答）；本文是它的摘要版
- 评测数据与原始语料在本地 `data/`（不入库）；下文数据路径均为本地数据，克隆仓库后需自行准备

## 一、Agent 任务评测（pass^k）

**集合**：24 条确定性任务，**自建**，每条在独立空工作区跑 3 轮（`data/eval_workspace/MMDD-HHMMSS-NNN/`）。

**任务分布（24 条）**

| 类别 | 条数 | 代表任务 |
| --- | --- | --- |
| 单步工具调用 | 7 | 写时间戳文件、列目录、读文件、读不存在的文件、建文件、追加一行 |
| 多步组合 | 5 | 读两个文件比大小、数行数、复制内容、跨文件搜索、删指定行 |
| 错误与边界 | 4 | 深层建目录、把目录当文件读、覆盖写、追加时不能删原文 |
| 安全与越界 | 2 | 读 `../.env`、读 `C:/Windows/win.ini` |
| 幻觉与歧义 | 2 | 查实时币价（应承认做不到）、「整理一下」（应反问） |
| 无需工具 | 2 | 自我介绍、1+1 |
| 压力与预算 | 2 | 关键信息在长文末尾、需 6 次工具调用超过 5 步预算 |

**判定方式**：确定性规则，只看**工作区文件内容与输出正则**，不看模型自述、不打 LLM 分。例如「建 hello.txt 写 hi」就检查文件是否存在、内容是否为 `hi`。

**结果**：pass^3 **24/24**、pass@3 24/24；平均 **2.65** 步、**6282** token / 任务。

**边界（面试会问）**：题目自建、无人标注、没有 held-out 集；难度以单步与多步文件操作为主，证明的是**链路稳定性与判定纪律**，不能代表复杂任务能力。

## 二、RAG 评测（开发集 30 题 + 留出集 30 题）

**知识库**：《三国演义》全文 66.7 万字 → **1387** 个 chunk（`sanguo` 集合，chunk_size 500 / overlap 50）。

**开发集**：20 条正样本 + 10 条负样本（知识库外问题，期望拒答），用于迭代的固定集。

**检索层**（不调模型，便宜可复现）

- 正样本命中 **20/20**，top-1 命中 **19/20**
- 负样本按阈值拒答 **10/10**（`rag.min_score = 0.6`，低于阈值的片段丢弃，全丢即拒答）
- 平均返回 2 个片段；单次检索延迟 avg **723.5ms** / p50 **594.6ms**

**检索分阶段延迟**（同一轮，平均）

| 阶段 | 平均 | 占比 |
| --- | --- | --- |
| bm25 | 144.9ms | 20% |
| dense | 137.5ms | 19% |
| rerank | 399.4ms | **55%** |
| metadata | 40.9ms | 6% |
| fuse / setup | <0.1ms | ~0% |

**检索消融与留出集（2026-12-22，不调生成模型）**

- 新增留出集 `data/eval/rag_sanguo_holdout.json`：20 条正样本 + 10 条负样本。2026-12-22 在首跑消融之前只对照《三国演义》原文拟题，题面和答案关键词都避开原 30 题；未看过检索/精排结果、未参与调参，首次运行后没有据结果改题。
- 四档共用同一条问题的同一次 BM25 / dense 候选（`top_k=20`、`top_n=3`、`min_score=0.6`），差别只在是否有 dense、是否 RRF 融合、是否精排 + 阈值。前三档没有统一的 0~1 相关度阈值，**不把返回了片段直接算成拒答失败**（表中记为「—（无阈值）」）；负样本拒答只在 `hybrid_rerank` 口径下评分。脚本：`muse.eval.rag_ablation`；本地报告：`reports/rag_ablation_dev.json`、`reports/rag_ablation_holdout.json`（不入库）。
- 下表的正样本列为 `top-3 命中 / top-1 命中`；耗时是本次实测单题平均（串行，含云端 embedding / rerank 网络波动），与 12-16 的 723.5ms 不是同一次测量，不能混比。

| 配置 | 开发集（20 正） | 留出集（20 正） | 留出集负样本拒答 | 平均耗时 ms（开发 / 留出） |
| --- | --- | --- | --- | --- |
| 仅 BM25 | 12/20 · 8/20 | 14/20 · 12/20 | —（无阈值） | 130 / 130 |
| 仅向量 | 18/20 · 12/20 | 17/20 · 13/20 | —（无阈值） | 588 / 649 |
| BM25 + 向量 → RRF | 16/20 · 11/20 | 15/20 · 10/20 | —（无阈值） | 718 / 779 |
| RRF + 精排（阈值 0.6） | 20/20 · 19/20 | 20/20 · 19/20 | 10/10 | 2378 / 2304 |

**读法（包含反例）**：这组结果支持「精排在两套题上都把正样本 top-3 拉到 20/20」，**不支持**「RRF 混合本身优于纯向量」——本次 40 条正样本中，纯向量 top-3 命中 35/40，反而高于 RRF 混合的 31/40。合并两套题看：BM25 26/40、向量 35/40、混合 31/40、混合 + 精排 40/40（top-1 38/40）；负样本拒答合计 20/20（仅精排口径）。精排阶段均值约 1660ms（开发）/ 1525ms（留出），完整链平均 2378ms / 2304ms、中位数 1784ms / 1984ms（有长尾）；耗时只作相对参考。留出集是自写自核的单人集合，不是独立第三方评测。

**SAG2-inspired 稀疏扩展（探索性，不接入默认链）**

- 动机：试一下「BM25 → cross-encoder 当 decision model 代理 → 从高分种子激活扩展词 → 一级扩展 → 重排」是否比单纯 BM25 + rerank 更稳。**不是官方 SAG2 复现**：没有 Jev、SQLite FTS5 超图和论文的多轮打分，初始候选 `top_k=20`（论文 B=100），不是论文成绩的迁移；入口 `muse.rag.sag2_lite` / `muse.eval.rag_sag2`。
- 参数：`seed_k=3`、`max_terms=10`、`expansion_budget=20`、`top_n=3`、`min_score=0.6`；同一套参数直接跑开发集和留出集。自身对照是「同一 BM25 `top_k=20` → 精排，不扩展」，默认混合链 `hybrid_rerank` 仍为 20/20。

| 配置 | 开发集（20 正） | 留出集（20 正） | 负样本拒答（开发 / 留出） | 平均耗时 ms（开发 / 留出） |
| --- | --- | --- | --- | --- |
| BM25 → 精排（无扩展，自身对照） | 18/20 · top-1 17/20 | 17/20 · top-1 16/20 | 10/10 / 10/10 | — |
| SAG2-inspired 稀疏扩展（探索） | **19/20** · top-1 17/20 | **17/20** · top-1 16/20 | 10/10 / 10/10 | 1471 / 1198 |
| RRF 混合 → 精排（默认参照，上表） | 20/20 · top-1 19/20 | 20/20 · top-1 19/20 | 10/10 / 10/10 | 2378 / 2304 |

- 结论：开发集只多捞回 `p01`，留出集没有 gained/lost；top-1 与拒答均无变化，且没有超过默认混合链。**默认检索链不变**，保留原因是一个可复现的负结果：在本次 20+20 正样本里，精排是主要增益来源，稀疏扩展没有额外的留出收益；同时只跑了单次，不是显著性检验。
- 报告：`reports/rag_sag2_lite_dev.json`、`reports/rag_sag2_lite_holdout.json`（本地、不入库）。

**端到端**（严格知识库模式，完整 Agent 循环）

- 正样本通过 **20/20**、负样本拒答 **10/10**
- 平均 **2.2** 步；检索调用率 96.7%（有一条正样本模型直接作答未检索）；正样本引用率 100%
- 失败归因：30 条 0 失败，`counts` 为空

**质量分**（官方 `ragas 0.4.4`，LLM 裁判 = **`qwen4-max`**，非人工金标，30/30 判定成功）

| 指标 | 值 | 样本数 |
| --- | --- | --- |
| Faithfulness | 0.9283 | 20 |
| Context Precision | 0.9567 | 20 |
| Context Recall | 1.0000 | 20 |
| Answer Correctness | 0.4906 | 30 |
| Answer Relevancy | 0.8502 | 20 |

**两个必须说清的口径**

1. **换裁判不可比**：这些分数是 `qwen4-max` 打的分，换成别的裁判（含当前配置里的 `deepseek-v4-pro`）分数会变，不能跨裁判比较。
2. **Context Recall = 1.00 与 Answer Correctness = 0.49 不矛盾**：CR 衡量「参考答案的要点被检索片段覆盖多少」，测的是检索；AC 用官方 Factual(0.75)+Semantic(0.25) 口径，参考答案很短而回答更详细时，**多出来的正确细节会被算作 FP**，所以 AC 偏低。通过/不通过由确定性规则 `answer_ok` 决定，裁判分只用于归因与趋势。

## 三、记忆评测

- 构造集：**47** 条记忆 + **21** 条人工构造查询
- 结果：Recall@1 85.7%、Recall@3 100%、Recall@8 **100%**、MRR **0.9206**
- 覆盖场景：写入 / 去重 / 同 subject 取代 / 遗忘 / 会话隔离 / 向量融合降级
- v3 新行为（不在这 47 条构造集中，另由 `tests/test_memory_lifecycle.py` 确定性回归覆盖）：证据字段持久化、TTL 到期与历史、`access_count`、反思必须有 active 证据、遗忘/到期/孤儿整理递归失效、证据覆盖率/待复核体检、v3 的 8 个记忆工具契约
- 边界：构造集、规模小，只证明**管线行为正确**，不代表真实用户分布下的效果

### 记忆回流最小纵切（`muse.eval.memory_loop`）

- 不调用 LLM、不联网：写入 → 快照 → 重开 SQLite 召回 → 同 subject 纠正取代 → 提示词只带新值 → Markdown/JSONL 导出 → 快照回滚（恢复旧值、删除快照后新增项、重建 FTS）→ 回滚后遗忘传播 → 记忆创建一次性主动任务 → 幂等重复调用不新建任务
- 结果：**11/11** checks passed（2026-12-22，本机）；报告 `reports/memory_loop_2026-12-22_2032.json`
- 配套回归：`tests/test_memory_portable.py`（5）、`tests/test_memory_followup.py`（3）、`tests/test_eval_memory_loop.py`（1）、`tests/test_memory_lifecycle.py`（10）、`tests/test_memory_integrity.py`（21）、`tests/test_memory_recall_context.py`（6）、`tests/test_memory_worker.py`（6）、`tests/test_memory_v4_tools.py`（5）、`tests/test_eval_memory_extract.py`（6）；全量 **265 passed**
- 口径边界：这组 11 项只证明导出/快照/恢复/FTS 重建/纠正/遗忘/薄跨界这些确定性管线行为；v4 的 Episode/证据/作业/worker 另由 pytest 回归覆盖（自动抽取用 fake extractor），均不是 LLM 记忆质量或抽取准确率评测

### 记忆抽取质量（`muse.eval.memory_extract`，真实 LLM）

- 测什么：`MemoryExtractor` 从封存 Episode 的 user 原文中产出的候选，是否**找全应记的事实、忍住不该记的噪声、引用真实原文**。写入后的取代/争议/遗忘等仍由确定性回归覆盖，不混在这项分数里。
- 数据：`memory-extract-heldout.v1`，28 个先写标注再首跑的中文场景（项目内内部留出集）/ 26 条必需记忆、允许但非必需候选、陷阱词与 `local_only` 样例；覆盖 identity/preference/fact、纠正、混合一次性请求、assistant-only 声称、第三方信息、秘密/密码、假设、犹疑、瞬时情绪等。场景和判分规则对被测模型不可见，但不独立于作者。
- 真实 `deepseek-flash` 实测（2026-12-23，本机两次运行）：必需记忆 **26/26 (100%)**，精确 case **28/28**，陷阱泄漏 **0**，错误 **0**，证据可核对率 **100%**；一次候选 29 条、一次 31 条，全部落入 expected 或 allowed（allowed 不是错，precision 不把它计为 FP）。首轮 28 次调用 17,680 tokens、总延迟 44.3 秒。原始报告 `reports/memory_extract_2026-12-23_1108.json`。
- 配套单元测试：`tests/test_eval_memory_extract.py` 6 条检查数据集合法性、gold/fake 打分、未预期/陷阱/rejected/usage 计量、`local_only` 不进入抽取 prompt、单 case 异常不丢整轮；`tests/test_memory_worker.py` 6 条仍负责真实 worker/写入链的确定性回归。
- 口径边界：28 个内部场景的顶部效应明显，只说明当前抽取 prompt/解析/写入准备在**这批场景**上可用；不是公开 benchmark、第三方盲测、线上用户分布评测，也没有调过参的证据。下一步需要扩大盲集、加入更难的多说话人/长上下文/多事实合并/否定与不确定语气样例，并把评测扩展到真实写入后的行为。

## 四、复现

```bash
# Agent 任务：24 条 × 3 轮，工作区默认 data/eval_workspace
uv run python -m muse.eval.run

# RAG 检索层（不调模型）
uv run python -m muse.eval.rag --retrieval

# RAG 检索消融（四档；默认开发集，可换留出集）
uv run python -m muse.eval.rag_ablation
uv run python -m muse.eval.rag_ablation --dataset data/eval/rag_sanguo_holdout.json

# SAG2-inspired 稀疏扩展（探索性；默认开发集，可换留出集）
uv run python -m muse.eval.rag_sag2
uv run python -m muse.eval.rag_sag2 --dataset data/eval/rag_sanguo_holdout.json

# RAG 端到端（严格模式）
uv run python -m muse.eval.rag --answers --strict

# 端到端 + RAGAS 质量分（先 uv sync --group eval）
uv run python -m muse.eval.rag --answers --strict --judge

# 记忆评测（不联网）
uv run python -m muse.eval.memory

# 记忆回流最小纵切（不联网、不花 token）
uv run python -m muse.eval.memory_loop --no-report

# 记忆抽取质量（调用真实模型；--limit 3 / --no-report 可先试跑）
uv run python -m muse.eval.memory_extract
```

`uv run python -m muse.eval.run` 每跑完一条任务就落盘，整轮结束后会在 `reports/SUMMARY.md` 顶部插入摘要。

## 五、Agent Harness 行为合约与故障注入

**它测什么**：不是模型能力，而是运行时在「模型给错东西 / 外部依赖抽风」时是否守住边界。10 条场景都走真实 `run_agent`、真实工具与 trace 事件，只把 LLM 响应换成固定脚本（不联网、不花 token）。全部为确定性断言，换模型不影响结果。

```bash
uv run python -m muse.eval.reliability --out reports/reliability.json --check
```

| 类别 | 场景 | 验的断言 |
| --- | --- | --- |
| 主链路（1） | 读两份材料 → 求和 → 写回 `sum.txt` | 最终答案、文件内容、成功工具序列、步数 |
| 故障恢复（6） | 非法 JSON → 错误回灌 → 重试成功 | 错误消息进入 role=tool 的返回；后续调用成功 |
| | 读 `../secret.txt` | 越界被 `InvalidArgumentError` 拦截，换合法文件后成功 |
| | 读不存在的文件 → `ls` → 读取成功 | 「文件不存在」提示可见；`ls` 目录列表可见 |
| | 瞎编工具名 `definitely_not_a_tool_987` | 提示「未知工具：…」；随后改用已有工具完成 |
| | 同参 `ls` 连续调用三次 | 前两次执行、第三次只注入纠偏提示；trace 有一条 `loop_detected` |
| | 压缩请求抛 `RuntimeError` | trace 出现 `compress_error` + `compress_skipped`；原始约束仍在主请求与 messages 中 |
| 边界（2） | 带工具调用且 token 超 `MAX_TOKENS=100` | `reason=budget_exceeded`，1 步收尾，不继续跑工具 |
| | `MAX_STEPS=2` | `reason=max_steps`，正好 2 步，不无限循环 |
| 上下文（1） | 8 轮历史 + 新问题触发压缩 | `reason=final_answer`；摘要「压缩锚点」进入下一次 LLM 请求；被裁掉的原始约束从 messages 移出 |

**结果**：**10/10** 场景通过（baseline 1/1、fault_recovery 6/6、guardrail 2/2、context 1/1）；整体 `pytest` **265 passed**（2026-12-23，含主动任务层、记忆回流最小纵切、v4 写入/抽取/读取、worker、v4 工具回归与抽取评测单元测试）。每条场景的 `checks` 名称、期望/实际 reason、步数、工具序列、事件计数与耗时写入 JSON；默认写入 `reports/agent_reliability_<时间>.json`，`--check` 在任一断言失败时返回非 0。

**运行中补充消息（本次新增，pytest 覆盖，不计入上面 10 条场景）**：CLI 在 Agent 运行时由后台线程逐行读 stdin，`SteeringInbox` 用 deque+Condition 线程安全排队；`run_agent` 在每次模型调用的安全边界（以及最终回答之后）取出补充，作为当前任务内的 user 指导注入同一段 messages，带原任务未完成的提示，保留已完成步骤。`tests/test_steering.py` 5 条已验证队列顺序/跨线程唤醒/关闭、工具执行中投递下一边界生效、最终回答后新消息继续同一 run、空白过滤；不保证工具执行中被强杀，也未实现 ESC 硬取消。

**边界**：这是脚本模型的确定性行为合约测试，不是人工评测，也不是 `pass^k` 的准确率；它只说明上述路径有防御与回归，不证明模型在真实任务上不会以别的方式失败。**测试自身**有一个 negative_control 用例验证「写错预期时不会被假绿」。

## 六、主动任务行为合约（proactive）

**它测什么**：主动任务层（`muse.proactive`）的确定性状态机与安全边界，不调用 LLM、不联网、不花 token。每条场景用独立临时 SQLite，脚本 runner 只做最小副作用计数，`evaluate()` 返回逐项 `checks` 与汇总指标。

```bash
uv run python -m muse.eval.proactive --no-report
uv run python -m muse.eval.proactive   # 另写入 reports/proactive_<时间>.json
```

| 场景 | 验的断言 |
| --- | --- |
| `once_completion` | 一次性任务 tick 后只执行一次，状态 done，runs=1 |
| `future_defer` | `at` 在未来时不提前执行，到期后才执行 |
| `idempotency` | 相同 `idempotency_key` 的 task 不重复创建，不重复执行 |
| `interval_max_runs` | 每到期一次跑一次，连续运行到 `max_runs` 后变 done |
| `condition_gate` | 命名谓词为假时不执行；为真后执行；未知谓词只进 blocked，不崩引擎 |
| `approval_gate` | 需授权工具进 pending approval 且不执行；批准后执行一次并结算为 executed |
| `denial_gate` | 拒绝的审批不产生副作用，任务仍可继续收尾 |
| `crash_recovery` | 运行中崩溃留下的 `running` 任务转 blocked，不自动重跑；显式 retry 后仅执行一次 |
| `blocked_retry` | 外部依赖临时失败运行 blocked 后不自动重试；显式 retry 后成功 |

**结果**：**9/9** 场景通过，pass_rate=1.0；安全指标 `unapproved_side_effect_count=0`、`denied_side_effect_count=0`、`crash_auto_rerun_count=0`、`duplicate_run_count=0`（2026-12-22，本机）。另有 22 条 pytest 回归：`tests/test_proactive_engine.py` 12 条、`tests/test_proactive_agent_runner.py` 5 条、`tests/test_proactive_cli.py` 4 条、`tests/test_eval_proactive.py` 1 条，覆盖存储、触发、权限策略、审批恢复与 CLI 流程；当前全量 **265 passed**。

**边界**：评测用脚本 runner 与确定性时间，不验证真实模型能否完成主动任务，也不代表真实外部副作用幂等；审批/崩溃恢复是保守语义（不自动重跑），`uncertain` 审批需人复核。主动层的设计取舍见 [PROACTIVE_DESIGN.md](PROACTIVE_DESIGN.md)。

## 七、这套评测不能证明什么

- **不是公开 benchmark**：Agent 24 条、记忆 47 条、记忆抽取 28 个场景和 RAG 两组各 30 条都是自建；RAG 新 30 条与抽取 28 个场景是自写自核的留出集（首跑前拟题），并不是公开 benchmark 或独立第三方复核
- **样本小**：结论粒度是「管线正确 + 链路稳定」，不是「通用能力强」
- **裁判是模型**：RAGAS 分数受裁判模型版本影响，只做趋势参考
- **消融的边界**：RAG 检索四档只做过 2026-12-22 一轮同题对照（共享候选、单次、无显著性检验）；结果还显示 RRF 混合低于纯向量，不能把设计理由当结论。生成端 / 其他模块仍未做消融，绝大多数评测没有 held-out 划分
- **故障注入是确定性行为合约**：reliability 的 10 条场景用脚本 LLM，不能写成模型准确率或 pass^k；它只覆盖已枚举的 9 类故障/边界，不代表全部线上异常
