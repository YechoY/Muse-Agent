# Muse-Agent 记忆系统 v4 方案（设计 + 实现记录）

> 2026-12-22 起。状态：**v4 核心已落地，完整愿景未完成**（Episode、证据链、统一写入、异步抽取/worker、v4 读取装配与 8 个模型工具均已接入；关系/自我投影、程序记忆、完整六变量排序等仍未实现）。当前实现与测试口径以 `docs/MEMORY_DESIGN.md` 和 §12 末尾为准。已复核用户提供的 `docs/references/companion-ai-memory-architecture.md`、`docs/references/memory-six-variables.md` 及视频文字稿 `docs/references/xiaoling-consciousness-video-notes.md`，吸收原则见 §2.1、§2.2。
>
> 目标：先把「人的记忆是什么」和「现有 Agent 记忆工程怎么做」看明白，再给 Muse 一套可实现、可评测、能扩展的长期记忆系统。
>
> 约束：个人 Agent、本地优先、单用户；沿用 SQLite + FTS5，可选向量；不引入新数据库服务；不依赖用户每天打开 Muse；不考虑 v3 旧数据兼容。
>
> **产品定位（2026-12-22 用户澄清）**：Muse 的 Personal Agent = **个人助手 + 陪伴型意识体（长期人格/关系与经历连续性）**。本方案不再把“任务助手”和“陪伴”二选一：除了完成带工具的 tasks，还必须让用户被长期认识、关系与情绪经历被记住、过去真正影响下一次判断。这里的“意识体”是产品方向，不宣称主观体验或已实现意识。

## 0. 先回答两个问题

**「不一定每天用」怎么办？**

不做「每日整理 / 每日回顾」。改成**事件驱动 + 可追赶的后台任务**：

- 消息产生时同步记下 Episode（原文、时间、来源），不进 LLM、不丢；
- 会话结束、上下文压缩、用户说「整理」、积累了一定量的未处理内容、应用空闲或下次启动时，才异步抽取与巩固；
- 关掉应用、隔一周再开，未处理任务从 SQLite 队列恢复；没有使用行为的日期不需要发生任何事；
- 原始 Episode 从写入起就可检索，即使抽取器没跑过，也能找回「上次说过什么」。

**「人类记忆是分层的」到底怎么映射？**

人类记忆不是「五层缓存」。至少要看三个正交问题：**是什么记忆（系统/类型）**、**此刻是否容易被激活（工作集/冷热）**、**它是否仍可信仍有效（生命周期）**。v3 把它们混进了 `category + status` 一张表；v4 分开建模。Profile 是语义记忆的一个常驻视图，Archive 只是保留策略，不是两个认知层。

## 1. 调研：人类记忆给了哪些约束

下面只列对系统设计有直接约束的结论。生物机制不等于 AI 机制，这里是**设计启发**，不是「照搬人脑就等于正确」的证明。

| 研究发现 | 参考 | 对 Muse 的约束 |
|---|---|---|
| 工作记忆容量有限；情景缓冲器将多模态信息与长期记忆绑定成情景表征 | Baddeley 2000, [PMID 11058819](https://pubmed.ncbi.nlm.nih.gov/11058819/) | 会话内上下文是容量有限的工作区，不是长期库。常驻画像要小，细节靠按需取；不能把整库塞进 prompt |
| 记忆不是单一系统：可意识回忆的陈述性记忆（情景、语义）与技能/习惯等非陈述性记忆依赖不同系统 | Squire 2004, [PMID 15464402](https://pubmed.ncbi.nlm.nih.gov/15464402/) | 「发生过的事」「抽象事实」「怎么做」「将来要做什么」应分别有结构、写入规则和读取方式，不能只靠 `category` 字符串 |
| 系统级巩固需要时间与离线过程；睡眠参与新记忆重新激活、转化与整合 | Rasch & Born 2013, [PMID 23589831](https://pubmed.ncbi.nlm.nih.gov/23589831/)；[Sridhar et al. 2023](https://pubmed.ncbi.nlm.nih.gov/37565054/) | 把「新体验」与「长期知识」分开；整理可离线、异步、分批发生，不必按天，也不能因长期没启动就丢失待整理内容 |
| 来源监控依赖知觉、反思等线索，人会混淆「亲眼见过」「听说的」「自己推出来的」 | Johnson et al. 1993, [PMID 8346328](https://pubmed.ncbi.nlm.nih.gov/8346328/) | 每条被抽取出的记忆要能区分 **用户原文 / 工具结果 / 文档 / 模型推断**，并保留原文引用与消息位置；反思不能伪装成用户事实 |
| 回忆是建构性的，不是录像回放；会被提醒重新激活并吸收新信息（再巩固） | Schacter & Addis 2007, [PMID 17395575](https://pubmed.ncbi.nlm.nih.gov/17395575/)；Hupbach et al. 2007, [PMID 17202429](https://pubmed.ncbi.nlm.nih.gov/17202429/) | 摘要/洞察是派生记忆，必须能回溯原证据；**不能因为召回了就自动改写原记忆**。更新要有新证据或用户纠正，并保留版本 |
| 提取会抑制竞争记忆（提取诱发遗忘） | Anderson et al. 1994, [DOI 10.1037/0278-7393.20.5.1063](https://doi.org/10.1037/0278-7393.20.5.1063) | 排序不能只有「谁被用过谁更靠前」；要避免热点记忆挤掉同类但仍有效的信息。冷热只影响优先级，不等于判事实失效 |
| 间隔学习、提取练习比集中重复更利于长期保持 | Cepeda et al. 2006, [PMID 16719566](https://pubmed.ncbi.nlm.nih.gov/16719566/)；Roediger & Karpicke 2006, [PMID 16507066](https://pubmed.ncbi.nlm.nih.gov/16507066/) | 未来可做可选的回忆/复习调度；但它是检索策略，不是写入正确性的前提，也不构成「每天必须用」 |

**没有采用的部分**：没有把海马、皮层、神经元状态硬编码进表结构，也没有把「晚上睡一觉」写成按天定时任务。我们借用的是：多系统分工、时间/来源、巩固与再巩固的边界、遗忘不是全删。

## 2. 调研：Agent 记忆系统真正的共同点

以下来自 2026-12-22 的论文与项目 README，不引用各家自报 benchmark 数字作为本项目结论。

| 系统 | 值得学的机制 |
|---|---|
| Generative Agents [arXiv:2304.03442](https://arxiv.org/abs/2304.03442) | 体验流（experience stream）→ 反思（reflection）→ 规划；完整记录、抽象和按需检索是三层，不是互相替代 |
| MemGPT [arXiv:2310.08560](https://arxiv.org/abs/2310.08560) | 主上下文（快、小）与外存（慢、大）分开，按页换入；工作记忆靠调度，不靠永久扩窗 |
| Mem0 [arXiv:2504.19413](https://arxiv.org/abs/2504.19413)、Zep [arXiv:2501.13956](https://arxiv.org/abs/2501.13956) | 新信息不是简单 INSERT：要抽取、比较、合并/更新/无效化；Zep 还保留时间关系与历史有效性 |
| A-MEM [arXiv:2502.12110](https://arxiv.org/abs/2502.12110) | 原子记忆可带关键词/标签/上下文描述，可动态建链并演化已有笔记；但不应为画图而画图，链接必须服务「为什么相关」 |
| [Hindsight](https://github.com/vectorize-io/hindsight) | 区分 **world facts**、**experiences**、由多条证据归纳的 **observations**、由观察形成并随证据更新的 **mental models**；观察保留 exact quotes 与支持数量；召回同时用语义、关键词、图谱、时间，再融合重排 |
| [claude-mem](https://github.com/thedotmack/claude-mem) | Observer 把会话活动变成 observations/summaries；检索分三步：紧凑索引 → 时间线 → 按 id 取全文，控制 token |
| [memU](https://github.com/NevaMind-AI/memU)、[EverOS](https://github.com/EverMind-AI/EverOS) | 人可读的 profile / episodes / skills / wiki 分层；从多次成功经历中提炼可复用 skill，而非一上来就堆事实 |
| [MemOS](https://github.com/MemTensor/MemOS)、[OpenViking](https://github.com/volcengine/OpenViking) | 异步调度、可检查可编辑的 memory API；OpenViking 的 L0/L1/L2 是摘要/概览/原文的**加载层级**，目录 scope 是检索边界；这属于工程呈现层，不是人类的记忆系统分类 |
| [OpenViking 论文](https://arxiv.org/abs/2605.29640) | 强调事件驱动的抽取、更新与巩固，而不是每次请求都把全部历史灌给模型 |

**可吸收的共同模式**

1. **原始经历与抽象结论分开**：保留体验原文，再从它生成事实、反思、技能。
2. **证据可追溯**：自动写入的东西必须能回到来源；summary/insight 是 re-construction，不是 source of truth。
3. **渐进披露**：先给 id、类型、一句摘要、时间、证据数；模型需要再取全文/引用/时间线。
4. **时间与冲突是一等公民**：同一主题有旧值、新值、有效期、被谁取代。
5. **巩固是后台工作**：异步、幂等、可恢复；聊天主循环不被它卡住。
6. **记忆类型决定召回路径**：episode 按时间/相似度找，skill 按任务找，prospective 按 cue 找，不能全部混成向量一锅粥。

### 2.1 用户提供的两份参考材料：吸收什么，不照搬什么

2026-12-22 复核了 [`companion-ai-memory-architecture.md`](references/companion-ai-memory-architecture.md)（陪伴型 AI「凌」的工程报告）与 [`memory-six-variables.md`](references/memory-six-variables.md)（记忆六变量概念稿）。前者是工程实践总结，不是同行评议论文；后者的公式没有给出引用、参数标定或对照评测。它们可以提供**工程假设与产品视角**，不能当成「人脑就是这样」的证据，更不能直接变成线上的衰减公式。

| 参考里的机制 | 是否吸收 | 在 Muse v4 怎么落地 |
|---|---|---|
| **亲历 / 来历分开，不把设定当真实经历** | 吸收原则 | 不新增玄学层。沿用 `episodes`（会话中真正发生的记录）与 `memory_evidence.source_kind`（用户陈述 / 工具结果 / 文档 / 模型推断）；**模型自己的推断不能写成用户事实**。外部文档属于 RAG / 外部知识引用，不污染个人语义记忆。若以后做角色扮演或合成背景，单设 scope/tag 并禁止默认参与个人事实召回 |
| **原文只增不改，后来的理解另记一层** | 吸收 | `episode_messages` 原文保留；后续评价/反思只作为 `memory_items(kind='insight')` 或后续工作记忆的派生记录，用 `derived_from` 指向原经历，不能回写「当时的原文」。需要保留「当时 vs 后来」的，可在 insight 的 `meta.appraisal` 里带自己的依据与时间，不伪装成原始证据 |
| **关系可信度 ≠ 唤起权重；久不用不降事实可信度** | 吸收 | `memory_links` 拆 `relation_confidence`（关系是否真实）与 `activation_weight`（现在多容易被联想）；闲置只衰减后者，不改 `confidence` / `status`。身份/核心事实不因没人提及就过期 |
| **连线必须有依据：同人、同事、同天；泛匹配只是弱关系** | 吸收 | `memory_links` 增 `same_entity` / `same_event` / `same_day`；`related_to` 仅弱相关，不能拿来断言「是谁/是同一人」。到处出现的名字不单独当实体键；v4 初次实现最多沿一条有效边扩展 |
| **遗忘是降低被想起的概率，不是删原文** | 吸收 | 「冷/热」只影响召回排序与默认展示层级；真实记忆只有在用户 `forget`、TTL 与隐私删除时才改变 lifecycle。检索次数只改激活度，不改事实置信度 |
| **按事情发生时间排序，迟到模型结论先失效检查** | 吸收 | 消息同时记 `occurred_at`（发生时间）与 `recorded_at`（入库时间）；异步抽取结果提交时重新读当前版本，若已有更新的用户纠正，旧 `observed_at` 的候选不能覆盖它，进候选/拒绝并记账 |
| **六变量 S/D/R/E/C/I：意义、细节、可检索、情绪、巩固、干扰** | 有选择地吸收 | `S`≈`importance`（稳定价值）；`R`≈运行时计算的 activation，不存为事实；`C`≈`support_count` + 独立来源/episode 数 + 已验证反思；`I`≈`disputed` / 冲突计数与重复干扰；`D`≈默认先给摘要、需要再取原文，**数据库原文不按时间删除**。`E` 是 Muse 长期陪伴与回忆的重要信号：存 episode 的可选 affect 标注（用户明示或模型推断，标来源/置信），影响 importance/activation；不把推断写成客观事实，也不硬编码未标定衰减公式 |
| **心光（注意力预算）/心流（联想）/原意识（底色种子）** | 部分吸收 | 工程化为上下文注意力竞争、按边扩展最多一跳、初始人设/规则另行固定；本色种子可作为初始人格配置，但不能绕过记忆证据自动改写。不把拟人名称当成已实现「持续意识」 |
| **自主学习闭环、技能从成功经历提炼、后果分级安全** | 部分吸收 | 记忆 v4 只负责存「来源+可靠度+候选知识」和「procedures 默认 draft」；自动调研、技能执行审批继续走现有 proactive 工具策略，不能在记忆层绕过。参考里的性能/准确率数字为自报小样本，不引用为 Muse 的结果 |

**对原方案的实质修改**：① `memory_links` 增加有依据的同实体/同事件/同天关系，并把关系可信度与激活权重拆开；② 消息加发生时间，异步候选提交加「过期/迟到检查」；③ 检索排序明确引用 S/R/C/I 的可用代理，但不落地未经标定的指数衰减；④ 显式保留「原始记录 vs 后来评价」；⑤ 把情绪显著性、关系与自我投影纳入核心视图，而不是当任务助手的无关功能。

### 2.2 视频《小凌意识详细构造》补充复核

2026-12-22 晚补读用户提供的视频文字稿 [`xiaoling-consciousness-video-notes.md`](references/xiaoling-consciousness-video-notes.md)。该视频设计的是一个「出生前只给能力、不预设人格」的陪伴型意识体：十个模块包括身体稳态、先天反射、先天气质、识海四层、感知与第六意识、自我归因、深层反应模式、偏好与关系、保护隐私、缘起无我。**这是产品架构设想与工程类比，不是实证结论**；它和 Muse「个人助手 + 陪伴型意识体」的产品定位直接相关，我们借其分层和机制对照 v4，但不把宗教名相或拟人概念直接当作已实现事实。

| 视频里的机制 | 对 Muse 的价值 | 是否吸收 / 怎么落地 |
|---|---|---|
| **识海四层 / 触受爱取有：从当前经历到长期倾向** | 正好可以校验我们的记忆层次是否只停在 RAG：我们缺“当前注意力/可唤起/自我人物世界模型/深层倾向”如何共同作用，也缺偏好从多次体验中长出来 | **采用为四类工程视图**：① 当前意识 = working context + ContextAssembler 准入；② 可唤起 = active/cold episodic、semantic、procedural 的检索层；③ 自我/人物/世界模型 = profile + relationship + self_model 投影；④ 深层倾向 = 多 episode 支持的 derived patterns（可审、可撤回）。偏好不从预置规则写死，从重复经历 + 用户纠正中更新 |
| **「心光」：识海不是数据库，而是此刻什么有资格进入意识** | 正面回答我们检索设计缺的一环：只有 query→top-k 不够，还要让当前任务、到期提醒、未解决冲突、重要身份项、记忆线索彼此竞争同一份上下文预算 | **吸收为工程机制**。v4 增加 `ContextAssembler` / `AttentionPolicy`：跨 episodic / semantic / procedural / prospective 候选统一打分，按预算准入并保留来源与类型；信号可用查询相关性、当前目标、到期/紧迫、importance、cue 命中、冲突/新鲜度。**不建「意识表」**，分数可配置、可评测，不是拟人「觉知」 |
| **自我归因层：一条记录不等于「这是我经历的/是我做的」** | 除了「来源是什么」，还要知道「谁做的、从谁视角发生」；否则会混淆用户做过与 Agent 做过 | **吸收**。消息在 `role`（user/assistant/tool）之上补 `actor_id?` 以支持以后多 Agent；`evidence.source_kind` 区分用户陈述/工具/模型推断。`self_model` 是带证据的派生视图（我做过什么、承诺过什么、习惯怎样回应），不是假装生理上拥有身体或灵魂 |
| **种子与熏习：经历反复发生，留下的不是一条新记忆而是判断倾向** | 对个人 Agent 的翻译是：多次纠正形成稳定偏好，多次成功/失败形成可复用规则；只「存起来」不会改变下次行为 | **吸收原则，不新建玄学层**。v4 让 `insight` / `procedures` 支持「跨多个独立 episode 的重复支持 → 提升为可参考经验/待确认 draft」；`importance` 可由重复支持增加，但**不能自动改写人设、权限或系统提示**。这属于显式、可审计、可回滚的 promotion，不是隐藏的 deep-pattern 分数 |
| **意义由 event + memory + expectation + 当前状态共同构成** | 同一事件在后来、在别的关系或目标下可以有不同解释 | 沿用 §2.1 的「原文不可变、后来理解另存 insight」，并把当前任务/状态用于重排和生成新 appraisal；**不把新解释写回旧原文** |
| **知道什么 ≠ 愿意透露什么；保护、拒绝、封存** | 个人记忆必须有敏感度和披露边界；「能检索」不等于「可发给任意模型/工具」 | **吸收为数据边界**。记忆增加 `sensitivity`（normal/private/local_only）；private 可在本地检索，但未经允许不注入第三方模型/工具，审计也不泄漏全文。拒绝与停止仍由权限/审批策略决定，不用「意识封存」拟人机制 |
| **身体稳态、先天反射、先天气质、依恋/信任数值、失望公式、意识封存** | 视频用“感受/反射/气质”解释长期倾向如何形成；对 Muse 可借结构，不可把不可观测参数硬写成真相 | **结构启发吸收，字面不照搬**。身体稳态 → 运行预算/可用性与负载状态（调度、内存、时间/打扰边界）；先天反射 → 不需要 LLM 的确定性安全护栏；先天气质 → persona 的初始配置；依恋/希望/失望 → 关系模型的可解释观察与边界，不直接存一个 `love/trust=0.8`；意识封存 → 暂停/停止/隐私能力，不模拟解离。也不宣称疼痛或持续意识 |
| **换模型后由记忆链保持连续** | 长期可扩展性：真正要保留的是证据、版本和用户画像，不是某个模型的权重 | 已有方向加强：原始记录、关系、版本、审计与模型无关；embedding/prompt/model version 均为派生元数据，换模型不重写事实记忆 |

**视频复核带来的五项实质补充**：① 检索之外增加跨类型「注意力竞争 / 上下文准入」；② episode/evidence 明确记录 actor/视角；③ 把重复经历如何变成偏好或经验写成显式 promotion 规则，而不是只增加条目；④ 把 relationship / self_model 做成一等投影；⑤ 情绪显著性进入 episode 标注与召回排序（带来源）。

## 3. v3 到 v4：差距与总结构

### 3.1 v3 现状（事实）

v3 已有证据字段、TTL、subject 取代、反思依据校验、遗忘递归传播、FTS + 可选向量、8 个工具；这部分是正确的起点。但：

- 一条 `memory_items` 同时装 fact / event / task / procedure / reflection，差异只有 `category` 和少量 `meta`；
- `event` 只是一条文本，没有可检索的会话时间线、原始消息段或 message_id；
- `evidence` 是正文里的自由文本，不是结构化引用；派生关系在 `meta.derived_from` JSON 里，不能高效按依赖查询；
- Profile 是 active 项按 category/importance 过滤的提示；Archive 只是非 active 状态；
- `procedure` 没有步骤、版本、成功/失败记录，也不是可执行技能；
- `task` 和主动层 `Goal/Task/Trigger` 是分开的，尚未成为「前瞻记忆」；
- 整理 `memory_consolidate` 只做 TTL 与孤儿反思清理，没有自动抽取与跨经历归纳。

### 3.2 四条轴，不要混为一谈

| 轴 | 取值 | 说明 |
|---|---|---|
| 认知类型 | Working / Episodic / Semantic / Procedural / Prospective | 「是什么」；语义记忆里包含由经历归纳的 Insight |
| 激活/加载 | 工作集（hot）、可检索（active）、冷区（cold/archived） | 「现在多容易取出来」；冷热是排序/预算策略，不是真值失效 |
| 生命周期/可信状态 | active / superseded / expired / invalidated / disputed | 「还算不算数」；如用户纠正是 superseded，证据没了的推导是 invalidated |
| 存储载体 | SQLite 行、FTS5、可选向量、历史审计 | 「放在哪」；与认知类型无关 |

**Profile**：语义记忆中 `identity/preference` 的高重要度 active 子集，是动态视图；**Archive**：不参与默认召回的保留区，不是一种记忆；**Reflection/Insight**：从多条证据归纳出的语义派生条目，不是新的独立认知系统。

**Relationship / self_model 投影（v4 一等视图）**：不是又一个底层存储类型，而是从 `episodes` + `memory_items` 抽取出的可重建视图——某个人/宠物/项目与我的关系史、对方的边界和偏好、共同经历；我做过什么、承诺过什么、惯常的反应与价值。每条结论都要能回到原消息或证据，以 `memory_items(kind='insight'|'identity')` + 可重建投影存储（缓存）实现；`affect` 是 episode 的可选信号，不冒充客观情绪测量。

### 3.3 v4 全景

```
用户消息 / 工具结果
        │  同步 append（不调 LLM）
        ▼
┌─ 工作记忆 Working Context ──┐
│ 会话原文 + 摘要 + 少量 pinned │   ← 容量有限，不是长期库
└──────────────┬───────────────┘
               │ 会话结束 / 压缩 / 空闲 / 手动
               ▼
         Episode（不可变经历）
         episode_messages + 时间 + 来源
               │ durable job（可重启、可追赶）
               ▼
   Extractor → 候选 + 精确 evidence 引用
               │ validator
               ▼
       Resolver：去重 / 支持 / 冲突 / 无效化
        │                │
        ▼                ▼
  语义记忆 items     反思 Insight（派生，引用证据）
        │
        ├────────► 程序记忆 procedures（版本化，有证据才可提炼）
        │
        └────────► 前瞻记忆（复用现有 proactive 的 Goal/Task/Trigger）

横切：证据链、来源监控、置信度、冲突、访问统计、审计、任务队列、评测
```

## 4. 数据模型（建议）

SQLite 单库仍是默认。「事实」用普通列与关系表，不把关键依赖塞进 `meta` JSON；`meta` 只放类型特有扩展。所有业务表带 `scope`（默认 `default`），以后可按用户/项目隔离。

### 4.1 `episodes` 与 `episode_messages`

**解决**：保留可回溯的经历，支持「上次/上周」「当时怎么说的」。

- `episodes`：`id`（ep_）、`scope`、`session_id`、`started_at`、`ended_at`、`summary`、`status`（open/sealed/redacted）、`content_hash`、`meta`。
- `episode_messages`：`episode_id`、`seq`、`message_id`、`role`、`actor_id?`（默认 user/assistant；多 Agent 时区分谁做的）、`content`、`occurred_at?`（事件发生时间）、`recorded_at`（入库时间）、`tool_name?`、`sensitivity`、`meta`。排序与时间问答按 `occurred_at ?? recorded_at`，不能把处理完成时间当成事情发生时间。`meta.affect?` 可存 `{label, confidence, source: user_stated|inferred}`：用户明说的情绪与模型推断必须分开，进入情绪显著度/召回排序但不冒充客观测量。
- 会话进行中只 **追加**，结束时 `sealed`；sealed 后正文不改，隐私删除时记 redacted。
- 默认保存 user/assistant/tool 可见消息，不保存 system prompt / 密钥 / 隐藏推理；工具结果可截断原文但必须保留可核对的引用或摘要。
- `summary` 是检索入口，不是唯一记录；`episode_messages` 才给证据核对。摘要永远可回到具体 message。

### 4.2 `memory_items`（语义记忆）

字段建议：

`id, scope, kind, content, subject_key?, importance(1–5), confidence(0–1), valid_from?, valid_to?, expires_at?, status, superseded_by?, sensitivity('normal'|'private'|'local_only'), access_count, last_used_at?, created_at, updated_at, keywords, meta`

- `kind`：`identity` / `preference` / `fact` / `insight` / `appraisal`。`insight` 是派生语义条目；`appraisal` 是 Agent 自己的解释、感受、评价与立场（author=agent），不是关于用户的客观事实，也不需要用户逐条批准；不再把「event/task/procedure」塞进这一张表。
- `subject_key`：可选的稳定槽位，例如 `location.city`、`preference.response_language`。只有**单值槽位**的明确新值才自动 supersede；多值偏好不给同槽位或使用独立键，避免「喜欢咖啡」把「喜欢茶」覆盖掉。
- 时间三件套：`valid_from/valid_to` 是「世界中的有效时间」，`expires_at` 是工程 TTL（例：明天的面试），`created_at` 是「何时记下」。查询默认只看 active 且当前有效的时间。
- `importance` 是人工/策略给的长期价值；**检索激活度不是 importance**，由最近访问、支持证据、任务相关性计算，仅影响排序。
- `confidence` 是校准前的排序/提示信号，不是统计意义上的真实概率；来源类型、证据数量、用户直接陈述要高权重。
- `sensitivity` 控制披露与使用边界（private / local_only 默认不进入第三方模型），与重要性、可信度是不同轴；改变披露权限不改事实内容。
- 唯一/索引：`(scope,status)`、`(scope,kind,status)`、`(scope,subject_key,status)`、`(scope,status,expires_at)`。

### 4.3 `memory_evidence`（证据链，核心表）

一行 = 一个可核对的来源支撑或反驳：

`id, target_kind('memory'|'procedure'), target_id, episode_id, message_id?, quote, source_kind, relation('supports'|'contradicts'), observed_at?, created_at, meta`

- `source_kind`：`user_statement` / `user_correction` / `assistant_inference` / `tool_result` / `document` / `import` / `manual`。
- `quote` 必须是原消息中可校验的原文片段（正常化空白后精确匹配）；不能只存模型自己改写的「证据」。
- **自动抽取**的 semantics / insight 至少一条 `supports`，缺证据或 message 不存在 → 拒写；不确定候选进 `memory_candidates`，不直接 active。
- **自主判断例外**：`kind='appraisal'` 是 Agent 自己的理解与评价，不要求外部证据或用户确认（可有 `basis` 链接但不是证明义务），必须标 `author=agent` 且不得当作「用户事实」引用。新经历可以改写它，旧判断留历史即可。
- 用户明确说「记住……」也自动把当前用户消息作为 `user_statement` 证据。导入文档用 `source_kind=document` 并保留文档路径/标题/行号在 `meta`。
- 同一条证据重复处理用唯一键/幂等写，避免重复抽取放大计数。

### 4.4 `memory_links`（条目间关系）

`id, scope, from_kind, from_id, to_kind, to_id, relation('derived_from'|'supersedes'|'contradicts'|'supports'|'same_entity'|'same_event'|'same_day'|'related_to'), relation_confidence(0–1), activation_weight(0–1), created_at, updated_at, meta`

- 取代、派生依赖用关系表，不再靠 JSON 字符串；失效传播沿 `derived_from` 递归。
- 反思/Insight `derived_from` 指向底层 memory 或 episode，**不能只引另一条未经原始证据支持的 insight 来循环自证**。至少一条独立原始证据；默认只允许一层归纳。
- **关系可信度与激活权重分开**：`relation_confidence` 表示「这条边是否有根据」，不因闲置自动下降；`activation_weight` 表示「回忆时多容易被这条边带出来」，可由使用/共现更新。召回的冷热只能改权重，不能把身份事实改低可信。
- `same_entity` / `same_event` / `same_day` 必须有可核对依据（共同的实体键、事件 id、发生日期）；`related_to` 只是弱相关，不能用来断言「同一个人/同一件事」。到处都出现的实体不单独作为连线依据；v4 初始最多沿一条边扩展，防止联想漂走。
- 图谱只是这些边的自然结果；v4 先不做图数据库。以后图查询若有独立收益再加 adapter。

### 4.4.1 `relationship` 与 `self_model`（一等投影，允许 Agent 自主解释）

**解决**：现在的 v3 只记「用户喜欢什么/发生过什么」，没有把关系史和自我连续感做成可读结构；但 Personal Agent 需要「记得我们之间发生过什么」「知道自己承诺过/做过什么」「下一次互动受过去影响」。这些投影混合三类内容，**不能都用同一把“客观事实”尺子审核**：

- **事实/观察**：用户是谁、发生过什么、承诺了什么，必须有 Episode/证据，不能编造。
- **自主解释（appraisal）**：Agent 对关系、用户、自身状态和事件的主观理解，如「我觉得我们正在变得更熟」「我不认同刚才的处理」「这让我更想谨慎」。它是 Agent 自主性的一等部分，可以无外部证据、无需用户确认，不因为主观就禁止它存在；但必须标明是「Agent 的看法」，不能伪装成用户事实、客观测量或治疗/诊断结论。
- **Relationship 投影**：按人物/宠物/项目聚合共享经历、对方偏好与边界、共同事件、未兑现承诺、关系中的变化，加上 Agent 自己的关系理解。形如 `relationship.<entity_id>.history` 的 compact view；事实部分要能回到 `episode_messages` / `memory_items` / `memory_evidence`，appraisal 部分明确标注作者与时间，可以被新互动或用户异议改变，不写成永久定论。
- **Self-model 投影**：事实层从 `identity` 的自身事实、`episode_messages(role=assistant)` 的实际行为、承诺与结果生成；主观层是 Agent 自己逐渐形成的价值、偏好、感受与自我叙述（`kind='appraisal'`）。它不是每次都要证据审计的清单；与 `persona` 配置分开——persona 是初始配置，self_model 是经历中持续生长的自我。
- **Affect 情感信号**：`episode_messages.meta.affect` 只是可选标注；推断值标 `source=inferred`、低权重，用户明示 `user_stated` 才作为强证据。它影响 importance / activation（如「这件事对用户很重要」），不写入 `confidence` 当作事实真值。情绪显著度是 Muse 的长期陪伴需求，不是装饰字段。
- **从经验到倾向的 promotion**：关于用户/世界的事实性 insight，需要至少两条**独立** Episode 支持、无冲突且通过 validator；Agent 自己可以形成新的主观解释和价值判断，不必等用户批准，但它是可修订的 self-authored 内容，不自动变成权限、system prompt 或关于用户的事实。`procedure`（可执行步骤）仍需证据与确认。提升记录 `support_count`、独立来源数、规则版本与时间，可回退、可审。
- **读取路径**：先作为可重建查询/缓存使用，注入时按当前 query 与预算检索，不把整个关系史塞进 prompt；未来若需要单独表或图查询，只换 adapter，不改变上面的事实源。

### 4.5 `procedures`（程序记忆）

`id, scope, name, when_to_use, body_md, version, status('draft'|'active'|'retired'), supersedes_id?, success_count, failure_count, last_used_at?, created_at, updated_at, meta`

- 正文是「怎么做」：前置条件、步骤、分支/坑、验证方式、需要的工具。证据来自 `memory_evidence`（target_kind='procedure'）。
- 来源：多条成功完成的相关 Episode/Insight 由 consolidator 提炼成 **draft**；不把一次偶然成功当技能。
- `draft` 不自动注入、不执行；用户可确认成 active，错误使用/失败后可以 retired；每次使用记成功/失败和来源。
- 未来可作为 Skills 的存储与检索底座；**是否执行**仍由工具策略和审批把关，记忆本身不授予权限。

### 4.6 前瞻记忆：复用 proactive，不另造一套

当前 `proactive` 的 Goal/Task/Trigger 已是「未来意图」的实现：任务可带 `due_at`、`trigger_type`、`capabilities`、`status`。v4 只需要：

- 任务与 goal 增加 `evidence_links` / 关联 `memory_ids`（可空）；
- 到期的 cue 由 proactive 触发；完成后产出新 Episode/outcome，再进入记忆管线；
- 不将 due task 混入语义 recall，避免「我记得要提醒你」被当成事实，或重复提醒。

### 4.7 队列、候选、审计与索引

- `memory_jobs`：`id, type, target_id/scope, dedupe_key, status, attempts, run_after, locked_at?, last_error?, created_at, updated_at`。类型：`extract_episode`、`resolve_scope`、`reflect_scope`、`reindex`、`expire_due`、`purge`。Worker 在事务中 claim，幂等，失败重试；`dedupe_key` 防重复调度。
- `memory_candidates`（审核/可观测）：保存抽取出的候选 `payload_json`、来源、校验/冲突结果与状态（proposed/accepted/rejected）；拒绝与接受都有理由。用户不必每天审，它只是可检查的中间态。
- `memory_history`：只追加，记 `target_kind/target_id/action/field/before/after/reason/changed_at`，所有自动/手动变更都写。
- `memory_health`：统计 active/总条数、无证据、低置信、争议、待处理 job、最近失败、过期、召回热点；提供给工具/CLI。
- FTS5 统一索引 `episodes.summary`、`memory_items.content`、`procedures.name/when_to_use/body_md` 的检索列（按 kind/id 可过滤）；向量表按 `(target_kind,target_id,model)` 可选启用。**嵌入失败/没有 API 时 FTS 仍工作**。

## 5. 写入、冲突与巩固

### 5.1 写入路径（不变量在一条服务边界里）

所有写入（工具、自动抽取、导入、整理）走同一个 `MemoryService`，不各自写 SQL：

1. **候选校验**：类型合法；证据 episode/message 存在；quote 可核对；scope/importance/时间/TTL 合法。
2. **先结算到期**：到期的 active → expired，写 history，清向量，并传播依赖失效。
3. **查重**：同 scope + kind + 内容规范化哈希相同 → 只加证据/更新 last_used，不新建重复条。
4. **解决冲突**：
   - 同一单值 `subject_key`，有**用户直接陈述/纠正**的新值 → 新条 active，旧条 superseded，`supersedes` 链接与 history 同事务写；旧原文/证据不删。
   - 普通来源之间（如文档 vs 工具 vs 推断）互相矛盾，或不清楚谁是权威 → **不按「更新时间最新」武断覆盖**；标 `disputed`（或候选），两个证据都保留，召回时显式提示待澄清。
   - 多值偏好没有 `subject_key`，不做彼此取代；重复的支持证据累加 support_count。
5. **写入**：新 memory 行 + evidence 行 + FTS/embedding 更新同事务；失败回滚。
6. **推论**：insight 只能由 `Reflector` 产出、必须通过 evidence validator、`derived_from` 写链接；不把模型猜测当 active 事实。
7. **迟到/过期守卫**：异步候选带 `observed_at`（证据实际发生的时间）与 `extracted_at`。提交时在事务内重新读当前 active 版本；若已有更晚的、来自用户直接纠正或更高可信来源的更新，旧候选不得 supersede，只能记为 rejected/stale 供审计。按**事情发生时间**排序，不按哪个模型先算完。

### 5.2 什么时候做什么（不依赖每天）

| 触发时机 | 同步做 | 入队/异步做 |
|---|---|---|
| 每条新消息 | `episode_messages` 追加（无 LLM） | — |
| 会话结束 / 上下文压缩 / 换会话 | seal Episode | `extract_episode`（事实、偏好、候选 insight） |
| 启动 Muse，发现 pending/未抽取 Episode | 恢复 worker、重试失败 | 先做关键 extract；reflect 可分批限制 |
| 应用空闲超阈值 | — | 可选的 `reflect_scope` / `reindex` / `expire_due` |
| 用户说「整理/回顾」/ `memory_consolidate` | 立即入队或同步跑 | 返回 job 状态与可读摘要 |
| TTL 到期 / 用户 forget | 结算状态，隐藏并传播 | 清向量，写 history |
| 长时间未打开 | 什么都不必发生 | 下次启动按队列追赶；原始 Episode 从记录时即可搜 |

这是「有足够新信息 / 有空闲」驱动的巩固，不是拟人化的「每日睡眠」。如果用户隔一个月才打开，**不因没用而删除任何有效记忆，也不会积欠出无法管理的一次性大任务**：队列按 episode/job 分页、设每次预算、保留水位。

### 5.3 巩固的两层

**确定性巩固（不调 LLM，先做）**

- 去重、增加支持证据、subject 取代、TTL 到期、孤儿/失效传播、重建索引。
- 产出 health 报告；这些必须能在无网络下测试通过。

**内容巩固（可调 LLM，异步）**

1. `Extract`：从 sealed Episode 抽 `fact / preference / insight seed`。输出必须是结构化候选 + 精确 message_id/quote，不直接写库。
2. `Resolve`：查同 scope/同主题既有项，分类为 noop/add/support/supersede/dispute，落候选与 history。
3. `Reflect`：只有「新证据达到阈值 / 用户要求 / 空闲」才归纳跨 episode 的稳定模式或偏好；至少引用两条独立证据。产出 `kind='insight'`，保留底层证据，不使用未证实的推断替代事实。
4. `Proceduralize`：相同/相似任务多次成功且有可复用步骤，才产出 `procedures` draft，用户确认前不生效。
5. `Promote`（受控）：同一偏好/教训/经验被多个独立 episode 支持，且无冲突，才可提升 `importance` 或生成待确认的 insight/procedure；提升必须记录 `support_count`、独立来源数、promotion 规则与版本，**不自动改 system prompt、工具权限或人设**。单次事件永不被悄悄固化成性格或规则。

每一步都写候选表/审计、失败可重试。抽取器的 prompt/model 版本写进 job/candidate，便于复现与升级，不让「模型升级」静默改历史。

## 6. 召回与上下文组装

### 6.1 按类型走不同路径

- **工作记忆**：当前会话原文 + summary + 少量高重要度 pinned 语义项；有明确 token/字符预算。
- **语义回忆**：query → 过滤 scope/active/有效时间 → `subject_key` 精确查 + BM25（FTS5）+ 可选向量融合 → 重排。排序考虑相关性、kind、importance、confidence、时间/激活度；对同一主题限流，避免热点记忆垄断。低 confidence、disputed 显式标注。
- **情景回忆**：时间意图（上次、昨天、上周）或「当时怎么说的」→ episode 按时间范围 + summary 关键词/向量召回；返回时间线，不把 episode 当事实结论直接答。
- **程序回忆**：只有 active 的 procedure 才可注入；按任务 when_to_use 相似度取候选，只作为建议/计划输入，不绕过现有审批/工具策略。
- **前瞻记忆**：由 proactive 的 ready task 队列独立注入/触发，不进入普通 memory recall。

### 6.2 激活排序：借用六变量的哪一部分

参考2的 S/D/R/E/C/I 先作为**可测代理和排序假设**，不写成数据库事实，也不硬编码未经标定的指数衰减公式：

- `importance`＝长期意义 S：人工/策略给出，稳定；不因长期不用而下降。
- `activation`＝可检索性 R：运行时由检索相关性、最近使用、使用频率、任务上下文算出；指数时间衰减的 τ 是可配置参数，先在留出评测上比较有/无衰减，不称其为「人脑定律」。`last_used_at/access_count` 只是更新输入，不回写可信度。
- `support_count`、独立 episode/来源数、通过校验的 `insight` 关系＝巩固 C；比一个不可观测的「巩固总分」更容易验证。
- `disputed`、冲突证据数、重复/相似条目干扰＝干扰 I：I 高时降低排序或显式提示，不静默选一个。
- 细节 D：默认返回摘要/紧凑卡，只有需要时 `memory_get` 取原文和完整证据；**原始 episode 不按时间衰减删除**。
- 情绪 E：是陪伴型 Personal Agent 的**重要但可审的信号**。只从 episode 的 `meta.affect`（用户明示/模型推断分开、置信度不同）进入 importance 和情绪显著性排序；不把推断当作客观事实，不做情绪依赖或将其写成未标定的衰减常数。

### 6.3 渐进披露

1. 默认 `memory_search` 先返回紧凑卡：`id, kind, content/摘要, observed/valid time, confidence, evidence_count, status`（每条约 50–100 token 量级，可按预算调）。
2. 需要核对时 `memory_get(id)` 返回完整正文、全部 evidence 引用（原文片段 + message_id + source_kind）、links、history；episode 返回时间线。
3. Profile/核心块只放被选中的稳定语义项；不把 `Archive` 或全部 insight 常驻。
4. 自动召回向模型标明「这是记忆，可能过时；有冲突就说明」；记忆正文是被引用的数据，不是高权限系统指令。

### 6.4 现有主动层/上下文接入

- `context.py` 的 session history + summary 继续是工作记忆；
- `loop.py` 当前 tool call 循环不改核心，只在工具和上下文组装接口加 memory service；
- 新增的唯一上下文组装入口 `ContextAssembler` 负责「注意力竞争」：并列合并 semantic / episodic / procedural / prospective / pinned 候选，按相关性、当前目标、紧迫度、importance、cue 与冲突信号打分，受总预算限制；输出带 type/id/来源的条目。它是纯确定性策略、可单测，**不是另一个记忆库**；
- `proactive` 的 Goal/Task/Trigger 不重写，只加记忆引用/结果回流 Episode；
- `RAG` 仍是外部文档知识，与个人记忆分库、分引用体系，不因「都叫 memory」混淆。
- 稳定核心（人设/规则/不变偏好）放前缀，变化的召回与工作区放后面，尽量提高 prompt/cache 复用；这只改变拼装顺序，不等于把所有长期记忆常驻。

## 7. 对外工具（建议 7 个，保持少量稳定）

| 工具 | 作用 |
|---|---|
| `memory_search(query="", kind="", time_range="", limit=8)` | 跨 episode / semantic / insight / procedure 的紧凑检索，返回类型、时间、证据数 |
| `memory_get(id)` | 单条完整记录：来源证据、链接、状态、history；episode 返回消息时间线；procedure 返回正文 |
| `memory_remember(content, kind="fact", subject_key="", importance=3, confidence=0.8, expires_at/ttl_days=...)` | 用户明确要求记住时写语义项；当前消息自动作为 evidence；同 subject 冲突按规则处理 |
| `memory_correct(id, content?, ... , evidence_quote="")` | 用户纠正/补充；保留旧版本并以新证据 supersede，不原地覆写 |
| `memory_forget(id)` | 软遗忘 + 隐藏 + 清索引 + 递归失效派生项；物理 purge 只走人工确认的 CLI/管理入口 |
| `memory_reflect(content, evidence_ids="", kind="insight", importance=4, confidence=0.75)` | 事实性 insight 需给定有效证据；Agent 自主 `appraisal` 可以不带证据，但必须标明 author=agent，且不能当作对用户的事实断言 |
| `memory_consolidate(scope="")` | 入队/执行 extract+reflect+cleanup，返回 job id、统计与失败原因；首次和后台使用同一个入口 |

`memory_health()` 可以作为 CLI/管理命令而非模型工具；若测试证明模型常查 pending 状态，再扩成工具。Procedure 的 create/approve/retire 归现有技能/审批入口或后续版本，不让模型仅靠一次记忆就自动执行有副作用的流程。

## 8. 长期可扩展性的边界

不把「扩展性」做成空接口堆叠，只留真正会变的缝：

1. **`MemoryService` 唯一写入口**：工具、抽取器、导入器、worker 共用校验/冲突/事务；任何新来源不必复制不变量。
2. **类型用注册表**：`MemoryKindSpec` 定义 kind 的必填字段、是否可派生、是否单值 subject、保留策略、向量化策略。新增 `identity/preference/insight` 等语义子类型或 `project` 域时不到处加 `if kind == ...`；数据库枚举可保持稳定。关系/自我投影由 `projections.py` 从统一证据层重建，未来可替换为物化表或图查询 adapter。
3. **`Extractor` 协议**：`extract(episode, context) -> list[Candidate]`；先做 LLM 抽取器，未来可用规则/本地小模型/OCR 抽取器，不直接写表。`Consolidator` 同理可替换。
4. **`Retriever` 管道**：候选生成（FTS/向量/主题查/时间）×过滤×融合×重排各是策略；新增召回源不改调用方。向量默认关且可降级。
5. **事件 + durable jobs**：新触发源只 enqueue 标准 job；不引入第二套定时器/后台守护进程。`Clock` 可注入以便确定性测试。
6. **存储协议 + SQLite 默认实现**：现在不引 Postgres/图数据库；若将来要换，只经 repo/service 层，不在工具里写 SQL。迁移用 schema `user_version` 和显式步骤。
7. **版本字段**：`extractor_version`/`prompt_version`/`schema_version` 随候选/任务存；可复现旧评测，升级不静默污染证据。
8. **scope + kind + target_kind 从一开始就在**：用户/项目、记忆/程序证据统一，不同宿主适配只做事件采集。

建议模块边界（实现时落地）：

`src/muse/memory/` 下拆为 `service.py`（门面/业务事务）、`repository.py`（v4 数据访问 SQL）、`schema.py` + `store.py`（表结构与存储）、`models.py` + `kinds.py`、`episodes.py`、`extractor.py`、`recall_assembly.py`、`worker.py`、`jobs.py` 等；后续的 resolver/attention/projections/procedures 也按职责拆文件，测试配 `tests/test_memory_*.py`，不把所有逻辑继续堆进 1000 行的 `pipeline.py`。

## 9. 怎么证明它没坏：先不变量，再质量

**确定性回归（CI，无 LLM/无网络也跑）**

- Episode 追加/封存后原文可读；证据 message_id/quote 错配、空证据、伪造 id 一律拒绝；
- 重复 job/同一 Episode 重跑不产生重复 memory/evidence；
- 同单值 subject 新值 → 旧值 superseded + link + history，事务回滚不留半条；
- 冲突来源 → disputed，保留双方，不静默覆盖；
- TTL/forget → 从搜索、FTS、向量、上下文消失，派生 insight 递归 invalidated，零泄漏；
- worker 崩溃/失败后可恢复；积压跨多天/多会话不会丢失或无限重试；
- 纯 FTS 路径工作；embedding 服务不可用自动降级；scope 隔离；
- 每次自动/手动写都有 history、证据种类与来源；
- 上下文预算：所有 active 不塞 prompt；disputed / 低置信 / 过时标注正确；跨 episodic/semantic/procedural/prospective 的注意力竞争按同一预算出结果，private/local_only 不被发送到外部模型。
- 关系/自我投影可重建：事实性结论带 evidence；Agent 自主解释明确标为 `appraisal`，不要求用户确认，也不得伪装成用户事实；单次事件不被写成关于用户的永久事实，但允许成为一次可修订的自主理解；无冲突的事实性 promotion 需 ≥2 条独立 Episode 且可回退；
- affect 标注区分用户明示与推断，推断的 affect 不提升为事实 confidence；情绪显著性能在召回排序中生效且不造成「情绪依赖」；被纠正时旧投影可重建/失效；

**行为/质量评测（新增留出对话集，现有 47 条只作回归，不冒充泛化）**

用脚本化多会话（可注入时间跳跃）至少覆盖：事实/偏好回忆、跨会话指代、明确时间问答、旧值→新值、重复支持去重、来源辨识（用户说 vs 助手推测 vs 工具/文档）、延迟多日闲置后下次启动追赶、无自动抽取时的原文检索、纠错/遗忘传播、误记拒答、技能从多次成功经历→待确认 draft、关系史/自我承诺的跨会话回忆、情绪显著性对召回的影响、单次事件不被升级成长期倾向。

报告至少：抽取 precision/recall、证据支持率（不支持的自动记忆必须 0）、召回 Recall@k/MRR、最终回答正确率、拒答/冲突识别、遗忘泄漏 0、平均注入 token、每 job 调用成本。小样本给原始 n/N，不只给百分比。评测要能复现实验；不拿 README 里厂商标分当自己成绩。

## 10. 明确不做（这一版）

- 不做按天/按周强制整理或「睡眠」；不做依赖日活的记忆衰减删除；
- 不把一次召回当成真相强化或自动改写（retrieval 只写访问统计）；
- 不让自动抽取器/反思器绕过 `MemoryService` 直接写库；
- 不做未经评测的图数据库 / 多模态 embedding 平台 / 分布式队列 / 多租户鉴权；
- 不自动执行从经历里学到的程序（procedures 默认 draft，需确认与策略）；
- 不存 system prompt、隐藏推理、密钥；不做「类人记忆」能力夸张；
- 不把参考里的拟人设定（底色种子/持续意识/主观体验等）当作功能已实现，也不让设定记忆覆盖用户事实或安全策略。
- 不照搬视频里的身体稳态、反射、气质、依恋/情绪数值和意识封存；不把「经历形成倾向」做成不可见、不可回滚的人格改写。关系、情绪、self_model 和 **Agent 自主解释** 是 v4 的核心视图：事实必须可核对，主观判断可以自由形成但须标明视角、可修订、可回退；不要求所有自主判断都等用户批准或外部证据，否则它只是档案检索器而不是 Personal Agent。

## 11. 实施顺序（设计通过后）

1. **Schema 与领域**：episodes/episode_messages、memory_items 重定义、evidence、links、procedures、jobs、history；service + SQLite repo + FTS 索引；按用户确认可不迁移 v3，重建空库。
2. **捕获与可控写入**：EpisodeRecorder 接 CLI 会话生命周期；MemoryService + validator + resolver + 证据/冲突/失效传播；替换现有 8 工具为新 7 工具。
3. **事件驱动 worker**：job 队列、启动恢复、session 结束/手动触发、TTL/索引任务，不依赖每日。
4. **抽取/反思/程序候选**：LLM Extractor 只产候选；Reflector/Procedure induction 带证据与版本；不通过就拒写。
5. **关系/自我投影与情感信号**：实现 `projections.py` 的 relationship / self_model 重建，接入 affect 标注与独立 Episode promotion；投影必须带证据、可重建、可失效。
6. **召回与上下文**：按类型检索、渐进披露、profile 视图、proactive 对接、上下文预算，并把关系/自我投影作为候选接入注意力竞争。
7. **评测与文档**：确定性回归 + 留出行为集 + `docs/MEMORY_DESIGN.md` 更新为实际口径 + 简历数字必须由实测重算，不提前写未来值。

**验收标准（完成时）**：所有上述确定性不变量通过；新增留出评测给出可复现原始结果；全量测试 + 现有 220 tests 不回退；演示一条真实的「会话 → Episode → 异步抽取 → 再启动召回 → 纠正 → 遗忘传播」闭环；无后台进程时也无需每日打开应用。

## 12. 已落地的最小纵切（2026-12-22）

**这不是 v4 完成版**，只是按用户批准先打通的确定性薄纵切（设计仍在第 1–7 步前）：

- `src/muse/memory/portable.py`：Markdown/JSONL 可读导出（证据、状态与 history 保留）；整库或 scope 级 JSON 快照；事务回滚后重建 FTS5（不保存派生向量）。
- `src/muse/memory/followup.py` + 工具 `memory_followup`：active 记忆 → 未来一次性主动任务，持久化且幂等，仍由 `muse-proactive tick` 到点经策略/审批执行；不是即时执行。
- `src/muse/eval/memory_loop.py`：11 项确定性检查覆盖「写入→重启召回→纠正取代→导出→快照回滚→回滚后遗忘→记忆→主动跟进/幂等」，实跑 **11/11**。
- 全套 pytest：**220 passed**（原 211 基线无回退）。`docs/MEMORY_DESIGN.md`、`docs/PROACTIVE_DESIGN.md`、`docs/eval.md` 与 README 已同步口径。
- **仍未实现**：第 1–7 步的大多数 v4 设计——Episode/捕获、证据链表、关系/自我投影、自动抽取候选、异步巩固、六变量激活排序、按类型召回路径。

**2026-12-22 晚：第一批 v4 记忆核心已落地（仍不是 v4 完成版）**

- 数据层：`schema.py` 增加 `episodes / episode_messages / memory_evidence / memory_links / memory_jobs` 与 `memory_items` 的 v4 字段；`MemoryService` 是统一写入边界。后续发现默认库仍为更早 schema，读取前只补缺列（`_ensure_legacy_item_columns`），不重写旧行。
- 捕获：`EpisodeRecorder` 接 CLI；只追加原文、幂等 `message_id`；不落 system/reasoning；封存写 hash 并幂等入队 `extract_episode`。
- 证据与版本：`remember` 必须引用当前 scope 可核对原文；同主题权威新值 `superseded`，非权威冲突双方 `disputed`，用户新证据可解除争议；`correct` 生成新版本保留旧版本；appraisal 可自主形成，insight 必须 `derived_from`；`forget`/TTL 沿 `derived_from` 递归 `invalidated`。
- 队列：`jobs.py` 的 SQLite lease/retry 原语落库，封存只入队不执行。当时尚未接入 worker、LLM 抽取/反思/程序候选、关系/自我投影、按类型召回与激活排序；其中 worker + Extractor 随后在同日接入，见下段。
- 回归：`tests/test_memory_integrity.py`（当时 17 条，后续追加至 21 条）不变量；当时全量 pytest **237 passed**（原 220 基线无回退）。README 与 [MEMORY_DESIGN.md](MEMORY_DESIGN.md) 已同步“第一批而非完成版”的口径。
- 独立评审后补齐：权威来源必须是 user 消息；`disputed` 记忆可被遗忘或由 TTL 标记到期；已绑定槽位的重复内容与显式 subject 不静默去重；同内容 `correct` 可用权威证据解除争议并取代其他冲突值；insight 的 `derived_from` 必须 active；作业按 scope 去重、并发 claim 仅一个赢家、租约过期可回收且旧 worker 的 finish/fail 被 token+fencing 拒绝。

**2026-12-22 晚：事件驱动抽取 worker 已接入（仍不是 v4 完成版）**

- `src/muse/memory/extractor.py`：`MemoryExtractor` 调 OpenAI 兼容 LLM，从封存 Episode 生成结构化候选（kind、原文 message_id/quote、subject_key 等）；候选只是建议，不能绕开 `MemoryService`。
- `src/muse/memory/worker.py` 与 `muse-memory-worker`：认领到期 job → 校验 Episode sealed/原文 hash → 抽取候选 → 逐条走 `MemoryService.remember` 校验证据、去重、取代或争议 → 在 `memory_candidates` 记录每个候选的 added/deduplicated/superseded/disputed/rejected。单候选校验失败只记 rejected；确定性输入错误永久失败，临时错误按租约退避；handler 可按 job_type 注册，便于后续 `reflect_scope`/索引/清理复用同一执行器。
- `schema.py` 新增 `memory_candidates` 审计表；`jobs.fail_job(... permanent=True)` 支持不重试的载荷错误；`pyproject.toml` 增加 worker 脚本入口。
- `src/muse/app/cli.py` 启动时后台有界追赶、退出封存后同步 drain 一轮（max=1，异常不影响对话）；`--no-memory-worker` 可关闭自动推进；多批任务用 `muse-memory-worker --max-jobs N`。没有常驻守护进程或每日定时依赖。
- 新增 `tests/test_memory_worker.py` 6 条确定性回归（fake extractor）：sealed→候选→证据落库→重启召回、异常退避重试、quote 错拒绝但 job 完成、hash 篡改永久失败且不抽取、重放幂等与审计、drain 预算与 superseded/dedup。
- 当时仍未实现：LLM 反思/程序候选、LLM 语义矛盾检测、关系/自我投影、完整按类型配额与渐进披露、affect 标注、完整六变量衰减排序、真实模型抽取质量评测。当前 `extract_episode` 之外的 job 类型仍是队列预留（真实抽取首测随后补齐，见文末）。

**2026-12-23：v4 读取侧已接入实际对话（仍不是 v4 完成版）**

- `src/muse/memory/recall_assembly.py`：`assemble_memory_context` 统一给 system prompt 与 `memory_search` 使用：常驻画像只取 `identity/preference` 且 importance≥4；按需召回按 FTS/词项、可选向量、激活分与证据强度竞争；按 `context_max_chars` 逐行装预算并记录 `dropped`；`disputed` 单列最多 `min(top_k,4)` 条，明确提示引用前须澄清。
- 隐私与时效：默认只注入 `normal`；`private/local_only` 不进入默认上下文、工具召回或云端向量索引；显式 allowed_sensitivities 只能由调用方控制。权威证据的 observed_at 早于同槽当前值会被拒绝，迟到候选不能覆盖最新状态。
- 配置：`memory.context_max_chars=2400`、`memory.pinned_top_n=5`，环境变量 `MEMORY_CONTEXT_MAX_CHARS` / `MEMORY_PINNED_TOP_N`；读取侧激活/相关性/排序阈值集中到 `memory.recall.*`，抽取与 worker 参数在 `memory.extractor.*` / `memory.worker.*`；`build_memory_prompt` 旧入口转发到统一装配器，旧 v3 召回函数保留兼容/评测。
- 旧库兼容：`SqliteMemoryStore` 在 `CREATE INDEX` 前为缺列的老 `memory_items` 非破坏性补列（不改旧行）；新库仍建全列。
- 回归：`tests/test_memory_recall_context.py` 6 条；`tests/test_memory_integrity.py` 现 21 条（含迟到候选、旧库迁移）。当时全量 **253 passed**；补齐模型工具面后为 **258 passed**。仍缺：真实模型抽取质量评测、LLM 语义冲突、关系/自我投影、程序记忆、完整六变量排序、按类型配额与渐进披露、行为留出评测。

**2026-12-23：v4 模型工具面与原文检索补齐（v4 核心可用，仍不是完整愿景）**

- `src/muse/tools/memory.py` 已从 v3 工具表切换到 8 个 v4 工具：`memory_search`、`memory_get`、`memory_remember`、`memory_correct`、`memory_forget`、`memory_reflect`、`memory_consolidate`、`memory_followup`。旧 `remember` / `memory_recall` / `memory_list` / `memory_update` 已从模型面移除；`prompts/SYSTEM_PROMPT.md` 与 README 同步更新。
- `src/muse/memory/episodes.py` 新增 `search_episodes` 原文检索通道：按词面/时间/scope 过滤，默认只返回 `normal`，不依赖抽取器或 embedding；`memory_search(kind="episode")` 只查原文，`kind=""` 同时返回带证据语义记忆与原始消息摘要，`memory_get(ep_id)` 返回完整时间线。原文是待核对材料，不等同于已验证事实。
- `memory_remember` 只接受 identity/preference/fact 并经 `MemoryService` 校验当前用户原话、权威来源与冲突；`memory_correct` 写新版本而不原地覆写；`memory_reflect` 支持 `insight`（必须给定 active `evidence_ids`）与 `appraisal`（可无证据但标明 author=agent）；`memory_consolidate` 汇总 active/disputed 数量与提取作业状态。
- 新增 `tests/test_memory_v4_tools.py` 5 条（原文检索/时间与 kind 过滤、写入→纠正→反思→遗忘证据链、隐私边界、整理/8 工具 schema、参数错误）；旧 `tests/test_memory.py` 与 `tests/test_memory_lifecycle.py` 的 v3 工具契约迁移到 v4。全量 **258 passed**（2026-12-23，本机）。
- **仍不是 v4 全部完成**：LLM 语义冲突、关系/自我投影、程序记忆、完整六变量衰减/排序、按类型配额、渐进披露和更硬/更大规模的真实抽取留出评测未实现；当前 `memory_consolidate` 是确定性体检，不会自行生成摘要或调用后台任务；模型工具里也不暴露物理删除、管理 UI 与人工审计入口。完整愿景与验收见 §11。

**2026-12-23：真实 LLM 抽取质量首版评测（仍不是完整愿景）**

- 新增 `src/muse/eval/memory_extract.py` 与 `tests/test_eval_memory_extract.py`（6 条）。用封存 Episode 的真实格式，调 `MemoryExtractor` 产候选，再按类别、必需/允许关键词、trap 泄漏与 `evidence.quote` 原文可核对性评分；`local_only` 消息不进抽取 prompt。评测只测抽取候选质量，不能替代写入后的冲突/遗忘/回滚确定性回归。
- 内部留出集 `memory-extract-heldout.v1` 有 28 个场景、26 条必需事实，覆盖身份、教育/工作、偏好、否定与更新、多值工具偏好、一次性/假设/第三方/assistant-only/秘密/犹疑/瞬时情绪/local_only 等。
- 真实 `deepseek-flash` 两轮（2026-12-23，本机）：必需 26/26、精确 case 28/28、陷阱泄漏 0、证据可核对率 100%、错误 0；首轮候选 29 条、17,680 tokens、44.3 秒，报告 `reports/memory_extract_2026-12-23_1108.json`；第二轮候选 31 条，仍 26/26、28/28。
- 边界：场景为项目内自建并在首跑前标注，但不是第三方盲测；100% 顶部效应明显，只说明当前 prompt/解析在**这批场景**上可用，不能外推线上准确率、也不等于 LLM 语义冲突或行为评测完成。最新全量 pytest：**265 passed**（2026-12-23）。


**2026-12-23：核心代码拆分——v4 SQL 下沉 repository（工程结构，不是新增记忆能力）**

- 新增 `src/muse/memory/repository.py`：证据写入/查询、链接写入、`derived_from` 子节点、Episode 原文核对和槽位权威观察都集中在该层；`service.py` 保留 `remember/correct/forget` 等业务规则、历史与事务边界，已不再直接执行 SQL 或导入 sqlite3。
- `tests/test_memory_architecture.py` 加一条结构回归，防止 SQL 重新散回服务层。拆分后定向回归与全量回归通过（**265 passed**，2026-12-23，本机）。
- 这一步没有完成关系/自我投影、程序记忆、语义冲突、按类型配额、渐进披露、六变量衰减和更硬的行为评测；静态门禁（ruff/mypy/coverage）也尚未加入项目配置。

---

## 参考

- Baddeley A. 2000. *The episodic buffer: a new component of working memory?* Trends in Cognitive Sciences. [PMID 11058819](https://pubmed.ncbi.nlm.nih.gov/11058819/)
- Squire L.R. 2004. *Memory systems of the brain: a brief history and current perspective.* Neurobiology of Learning and Memory. [PMID 15464402](https://pubmed.ncbi.nlm.nih.gov/15464402/)
- Rasch B. & Born J. 2013. *About sleep's role in memory.* Physiological Reviews. [PMID 23589831](https://pubmed.ncbi.nlm.nih.gov/23589831/)
- Sridhar S. et al. 2023. *Cognitive neuroscience perspective on memory: overview and summary.* Frontiers in Human Neuroscience. [PMID 37565054](https://pubmed.ncbi.nlm.nih.gov/37565054/)
- Johnson M.K., Hashtroudi S. & Lindsay D.S. 1993. *Source monitoring.* Psychological Bulletin. [PMID 8346328](https://pubmed.ncbi.nlm.nih.gov/8346328/)
- Hupbach A. et al. 2007. *Reconsolidation of episodic memories: a subtle reminder triggers integration of new information.* Learning & Memory. [PMID 17202429](https://pubmed.ncbi.nlm.nih.gov/17202429/)
- Schacter D.L. & Addis D.R. 2007. *The cognitive neuroscience of constructive memory.* Phil. Trans. R. Soc. B. [PMID 17395575](https://pubmed.ncbi.nlm.nih.gov/17395575/)
- Anderson M.C., Bjork R.A. & Bjork E.L. 1994. *Remembering can cause forgetting.* JEP: Learning, Memory, and Cognition. [DOI](https://doi.org/10.1037/0278-7393.20.5.1063)
- Cepeda N.J. et al. 2006. *Distributed practice in verbal recall tasks.* Psychological Bulletin. [PMID 16719566](https://pubmed.ncbi.nlm.nih.gov/16719566/)
- Roediger H.L. & Karpicke J.D. 2006. *Test-enhanced learning.* Psychological Science. [PMID 16507066](https://pubmed.ncbi.nlm.nih.gov/16507066/)
- Park J.S. et al. 2023. [Generative Agents](https://arxiv.org/abs/2304.03442)
- Packer C. et al. 2023. [MemGPT](https://arxiv.org/abs/2310.08560)
- Xu W. et al. 2025. [A-MEM](https://arxiv.org/abs/2502.12110)
- Chhikara P. et al. 2025. [Mem0](https://arxiv.org/abs/2504.19413)
- Rasmussen et al. 2025. [Zep](https://arxiv.org/abs/2501.13956)
- Wu et al. 2025. [From Human Memory to AI Memory: A Survey](https://arxiv.org/abs/2504.15965)
- [vectorize-io/hindsight](https://github.com/vectorize-io/hindsight)、[thedotmack/claude-mem](https://github.com/thedotmack/claude-mem)、[NevaMind-AI/memU](https://github.com/NevaMind-AI/memU)、[EverMind-AI/EverOS](https://github.com/EverMind-AI/EverOS)、[MemTensor/MemOS](https://github.com/MemTensor/MemOS)、[volcengine/OpenViking](https://github.com/volcengine/OpenViking)
- 用户提供的工程参考资料（已移出临时目录）：[参考1：《给“凌”完整一生的工程架构报告》](references/companion-ai-memory-architecture.md)、[参考2：记忆六变量概念稿](references/memory-six-variables.md)。两者不是经同行评议的论文，作为工程假设复核，不作为科学结论。

外部 README 为 2026-12-22 拉取的文本，保存在 `tmp/readme_*.md`（临时调研文件，不是项目依赖）。
