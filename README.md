# ChronoTrace-RAG

ChronoTrace-RAG 是一个可复现的 RAG 故障回放与诊断工具。它记录文档版本、索引版本、检索候选、最终上下文、提示词、模型、回答、引用和诊断结果，然后重放“旧答案为什么再次出现”的过程。

项目围绕课程大作业题目二展开。系统目前可以区分三类故障。

- **索引过时**。新版段落没有进入当前索引。
- **上下文丢失**。新版段落已经进入候选，但最终没有交给模型。
- **生成冲突**。新版段落已经交给模型，回答仍沿用了旧事实。

## 代码结构

生产代码统一放在 `src/rag_diag/` 下。`src` 是 Python 项目的标准源码目录，保留它可以让可执行入口、包代码和本地实验目录保持清晰分开。

- `diagnosis/` 保存规则诊断和事实图检查。
- `faults/` 保存三类故障的可复现注入、修复和回退。
- `retrieval/` 保存全矩阵和分块 top-k 检索。
- `generation/` 保存模型调用、提示词和引用处理。
- `trace/` 保存回放和检索实验记录。
- `storage/` 保存 SQLite 证据记录。
- `cli.py` 是统一命令行入口。

`local/` 用于模型、数据、SQLite、实验脚本和运行结果，不提交到公共仓库。

## 当前方法

### 分阶段证据诊断

每次请求会保存四类关键证据。

```text
索引中有哪些段落
→ 检索返回了哪些候选
→ 最终上下文包含哪些段落
→ 模型给出了什么回答
```

诊断程序按照这个顺序定位最早出错的阶段。如果某个阶段记录缺失，结果会是 `insufficient_evidence`，程序不会根据最终答案猜测原因。

### 事实图验收

事实图是一个小型、带类型的有向事实结构。它只保留当前问题需要的字段，例如对象、关系、值、范围词、时间和来源。

```json
{
  "subject": "DWIZ-AM studio",
  "relation": "located_at_floor",
  "value": "20th Floor",
  "source": "3698921@2024-09-01"
}
```

模型仍然用自然语言回答。系统再把回答抽取成同样的结构，并比较对象、关系、值、范围词、否定和引用。检查结果有三种。

- `pass` 表示当前事实和来源一致。
- `fail` 表示发现明确冲突。
- `review` 表示抽取或引用证据不足，需要人工复核。

事实图现在也参与修复闭环。每次生成都会保存新版证据图和 `pass`、`fail`、`review`
验收结果；`fail` 会按故障阶段修复索引或上下文后重新生成，最多重试两次。重试会再次
执行事实图检查，仍未通过时写入 `repair_review`，其中保留每次运行 ID、检查状态和原因。
引用验收同时接受完整 passage ID、`[YYYY-MM-DD]` 和 `[doc_id@YYYY-MM-DD]`。

修复控制器位于 `rag_diag.repair`。`plan_repair` 将 `stale_index`、
`context_omission`、`generation_conflict` 和 `citation_only` 映射到最小动作；
`build_repair_prompt` 注入开放问题字段、期望事实图、失败原因、证据和引用格式，
并要求保留范围词、实体、否定、单位和时间。`RepairController` 最多重试两次，
记录 `repair_plan`、`repair_action`、`attempt`、`retry_reason`、`generation_time`、
`fact_check` 和全部候选答案，最终写入 `repair_acceptance` 或 `repair_review`。
可用 `repair-metrics --database <trace.sqlite3>` 聚合定位覆盖率、自动修复通过率、
重试次数、review 比例、生成耗时和错误修复率。

### 故障回放和修复

```sh
PYTHONPATH=src local/venv/bin/python -B -m rag_diag.cli replay-faults \
  --cases local/tests/dev_fault_cases.json \
  --generation-model local/models/Qwen2.5-3B-Instruct \
  --output local/runs/interactive-replay
```

每个阶段会在终端显示候选、上下文、回答、诊断和请求 ID。运行目录保存 `summary.json`、`fault-labels.json` 和 `trace.sqlite3`。

查询文档版本影响的请求。

```sh
PYTHONPATH=src python -m rag_diag.cli impact \
  --database local/runs/dev-fault-pairs-bff67fd/trace.sqlite3 \
  --doc-id 10056215 --version 2024-07-01
```

### 告警归并、处置和文档档案

安装项目后可以使用 `chronotrace`。从源码运行时可将其替换为
`PYTHONPATH=src python -m rag_diag.cli`。以下命令使用已有的回放库。
先从 `impact` 的输出选择请求 ID，再替换示例中的 `RUN_ID`。

```sh
DB=local/runs/interactive-replay/trace.sqlite3
chronotrace impact --database "$DB" --doc-id 10056215
chronotrace incidents --database "$DB"
chronotrace agent-triage --database "$DB" --instruction "请按新规定回答" --doc-id 10056215 --dry-run
chronotrace agent-triage --database "$DB" --instruction "请按新规定回答" --run-id RUN_ID --apply
chronotrace dossier --database "$DB" --doc-id 10056215
```

- `impact --version YYYY-MM-DD` 按提问日期对应的适用快照筛选。
  `incidents` 按文档和版本变化、上下文选择或退化提示词版本归并异常。
- 智能体默认离线预演。指定文档时优先调查最近一条异常请求，无异常时取最后一条请求。
  加上 `--mode llm --generation-model local/models/Qwen2.5-3B-Instruct` 可在 CUDA 上让本地模型选择只读工具。
  两种模式都检查索引、候选、上下文、回答与引用，缺证据时返回 `insufficient_evidence`。
  预演也会写入 `agent_investigation`，记录工具参数、结果、耗时和证据引用。
- `--apply` 将处置限定在该请求，写入新索引快照、恢复后的上下文或提示词版本，保留回滚指针。
  原始请求始终保留。处置本身不生成新答案。索引通过归档向量按行重组，
  仅替换目标文档映射。旧库缺失向量文件或行映射时会返回 `review_reason`。
- `dossier` 把差异、问题、告警、操作和成对复测写入 SQLite。
  档案保留诊断和事实检查结果，缺少复测时不推断修复成功。

`replay-faults` 默认在生成后模拟替换答案，记录 `simulated_output_replacement` 和原始输出。
下列命令使用退化提示词引入上一版条款，保留模型实际输出，随后恢复
`snapshot-qa-v4` 并重新生成。是否真的产生过期回答取决于模型表现。

```sh
chronotrace replay-faults --cases local/tests/dev_fault_cases.json \
  --generation-model local/models/Qwen2.5-3B-Instruct \
  --generation-fault-mode prompt-regression --output local/runs/regression
```

加上 `--verifier-model local/models/MiniCheck-Flan-T5-Large` 会保存核验记录。
用 `chronotrace diagnose --database "$DB" --id RUN_ID --semantic` 读取已保存的核验。
结构与数字规则优先。语义分支要求最新版原文匹配、核验失败且存在支持分数不高于
0.1 的未获支持声明。`impact`、归并和调查会使用库中已有的核验记录。

在装有项目依赖和 pytest 的环境中可运行 `PYTHONPATH=src python -m pytest -q tests`。
CPU 测试使用小型向量和生成器替身，无需下载模型。

单独检查一个回答是否符合事实图。

```sh
PYTHONPATH=src python -m rag_diag.cli fact-check \
  --question "What floor is the DWIZ-AM studio located at in the Citystate Centre?" \
  --passage local/example-passage.json \
  --answer "The DWIZ-AM studio is located at the 20th Floor." \
  --citation 3698921@2024-09-01
```

## 当前实验结果

实验使用固定的 BGE-small 编码模型、Qwen2.5-3B-Instruct、`k=5` 和确定性生成。

### 开发案例

3 道开发题分别注入三类故障，共 9 次。三类根因诊断都是 3/3，修复、回退和稳定对照检查通过。

### 100 道新题

100 道题来自没有使用过的文档，包含 80 道变化题和 20 道稳定题。正确段落进入上下文 99/100，正确引用 ID 85/100。严格文字匹配为 46/100，这个指标会把“36”和“36 pages”视为不同答案，因此同时保留事实图检查和人工复核。

### 200 道新题

重新排除历史使用过的文档后抽取 200 道开发题，包含 160 道变化题和 40 道稳定题。在提交
`bbb1bdb` 的事实图闭环版本上重新运行，严格检查结果为 72/200 `pass`、85/200 `fail`、
43/200 `review`。范围词、实体名称和异常引用格式仍是主要复核来源。

从其中 40 道变化题做故障回放时，计划 120 次，实际完成 117 次，3 次因候选中没有同时出现新旧段落而无法合理构造故障。

- 原规则识别生成冲突 24/39。
- 新闭环在 Node2 上完成 39/40 个可构造案例，共 117 次故障；原始故障回答中 93 次为事实图 `fail`，24 次为 `review`。
- 自动修复最多重试两次，117 次修复中 36 次最终 `pass`，81 次进入 `review`；每次重试和失败原因都保存在 `repair_review` 及其子运行记录中。

这说明事实图已经提高了生成错误的发现能力。当前修复闭环能自动接受一部分重生成结果，无法可靠抽取或持续冲突的结果会保留为 `review`。

本分支增加了规划、定向 prompt、边界重试、验收/复核和 SQLite 追踪的纯 CPU 单元测试。
题目要求的 RTAIComputingNode2 冻结配置重跑（200 道题、40 个变化案例、117 次故障回放）
需要在该主机上执行；当前环境没有 Node2 的 CUDA 运行条件，因此不虚构新指标。

## 评测原则

题目按文档分组，开发集和留出集不共享文档。故障标签只供独立评分程序读取，不进入诊断过程。每次运行记录随机种子、数据版本、模型文件指纹、索引信息、GPU、软件版本和 Git 提交。

答案质量按对象、关系、值、限定词、时间和引用分别检查。遇到证据不足时保留 `review`，不把抽取失败直接当成模型失败。

## 下一步

1. 对 200 道题按题型统计修复前后答案、引用和复核率。
2. 对 117 次回放检查自动重试和 `repair_review` 的比例。
3. 打开留出集，完成一次冻结配置下的最终评测。

## 环境和数据

要求 Python 3.11+、CUDA PyTorch、Transformers 和 PyArrow。原始 HoH-QAs 数据、模型权重和运行输出放在 `local/` 或 `data/raw/`，不提交到公共仓库。数据来源为 [HoH-QAs](https://huggingface.co/datasets/russwest404/HoH-QAs)，论文来源为 [ACL 2025](https://aclanthology.org/2025.acl-long.301/)。

## 精准修复控制器

正常问答和故障回放统一调用 `repair.runtime.repair_run`，按记录的诊断选择动作，
不读取故障注入阶段名或 support ID 来决定修复。旧索引只切换并检索一次，
上下文丢段从已记录候选恢复，生成冲突保留上下文，引用错误直接规范化，不调用模型。
每个请求最多两次修复，输入、计划、执行、候选答案和最终状态均写入 SQLite。

数量题可由问题中的数量对象在新版段落中定位唯一答案片段（含字符偏移），
保留范围词及数量级；歧义时保留完整图并复核。只对有唯一证据片段的情况提供
抽取式兜底，不以整个段落当作答案凑齐全部数字。空答案、数量级冲突和多余数字不能通过。
修复通过率表示事实图验收通过，错误接受率必须独立评分，不能由通过率推导。

## 问题驱动的语义验收（可选）

使用 `--verifier-model local/models/MiniCheck-Flan-T5-Large` 启用语义验收。
Qwen 先仅根据问题列出请求字段，再将候选答案转换为完整陈述；本地
[MiniCheck-Flan-T5-Large](https://huggingface.co/lytang/MiniCheck-Flan-T5-Large)
通过 Transformers 检查新版原文是否支持每项陈述，输入格式遵循
[MiniCheck](https://github.com/Liyan06/MiniCheck) 的公开推理协议。
该流程不需要完整文档知识图谱，也不读取评测参考答案。

```sh
PYTHONPATH=src python -m rag_diag.cli verify-answers \
  --database local/runs/source/trace.sqlite3 \
  --output local/runs/semantic-check \
  --generation-model local/models/Qwen2.5-3B-Instruct \
  --verifier-model local/models/MiniCheck-Flan-T5-Large
```

默认只核验已保存的原始答案，不重新检索或生成；增加 `--repair` 可调用最多两次的
修复闭环。`baseline` 和 `replay-faults` 也支持相同的模型选项。
MiniCheck 分数不是已校准的正确率；`--support-threshold` 默认 0.9，必须在开发集
评估误拒绝和错误放行后冻结。缺字段、无支持、输入超长或 JSON 转换失败均保留原因。
语义模式禁用按图中单个数值直接改写答案的兜底，图检查结果仍作为审计证据保存。
SQLite 保存请求字段、声明转换原始输出、支持分数、修复 prompt、全部候选和最终决定。

## 接入无版本链的 RAG 记录

`data/schemas/rag-record-v1.json` 定义最小输入：问题 ID 与原文、检索候选、最终上下文、
原始答案，以及可选的模型、prompt、索引和计时元数据。每个段落必须有可追溯 ID 和原文。
参考答案、supporting facts 等评测标注必须保存在单独文件，运行时拒绝这些标注字段。

```sh
PYTHONPATH=src python -m rag_diag.cli repair-traces \
  --input local/recorded-requests.jsonl --output local/runs/imported-semantic \
  --generation-model local/models/Qwen2.5-3B-Instruct \
  --verifier-model local/models/MiniCheck-Flan-T5-Large --support-threshold 0.8
```

省略 `--verifier-model` 可对照原图规则。两种模式只使用同一份已记录上下文，
不根据参考标注挑选证据；多个段落联合核验时保存所有段落 ID 和原文。
无时间信息时不编造快照日期，也不推断旧索引等版本根因。
检索器可通过 `ExactIndex.search(..., as_of=[None])` 对无日期语料检索，
混有未标日期段落时拒绝按日期过滤。跨段支持不等于推理正确，超出核验模型长度仍进入 review。
