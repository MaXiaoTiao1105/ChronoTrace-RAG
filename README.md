# ChronoTrace-RAG

ChronoTrace-RAG 回放时效性问答中的版本故障。它把索引成员、检索候选、实际上下文、答案与引用连成可追溯的证据链，定位旧答案最早出现的阶段，保存定向处置、回滚与复测的结果。适用于需要解释「为什么系统仍在引用旧条款」的知识库。

```mermaid
flowchart LR
  A["文档修订与版本目录"] --> I["索引快照"]
  I --> R["Top-k 候选"]
  R --> C["最终上下文"]
  C --> G["答案、引用与可选 MiniCheck"]
  I --> T["SQLite 证据链"]
  R --> T
  C --> T
  G --> T
  T --> D["诊断与告警归并"]
  D --> P["Agent 调查、定向修复及复测"]
  P --> T
  T --> H["交互式离线 HTML 报告"]
```

- **阶段级定位**。区分新版缺于索引、候选缺失、上下文丢段与生成冲突。缺字段时保留 `insufficient_evidence`。
- **预算内精确检索**。用分块 top-k 归并控制设备驻留量，以复制流和计算流重叠传输。日期过滤和段落 ID tie-breaking 均纳入基准。
- **有记录的处置**。Agent 先查证据、归并告警，再按请求执行局部索引重建、上下文恢复或 Prompt 回退。档案保存回滚指针、受影响请求与稳定对照复测。

## 30 秒无 GPU Quickstart

在克隆的仓库根目录用 Python 3.10 或 3.11 运行。

```bash
python -m venv local/.venv
source local/.venv/bin/activate
python -m pip install .
chronotrace demo-offline --sample data/sample/policy_revisions_v1.json --output local/offline-demo
```

演示回放 16 道变化题、8 道稳定对照和 48 次合成故障，通常用时不到 5 秒。它使用确定性模拟轨迹和合成支持分，无需模型下载，报告可离线打开。

### 2 分钟演练

1. 浏览器打开 `local/offline-demo/report.html`。在默认的「过程演练」保留首个案例和「上下文丢段」，先看故障回答与仅看最终输出的检查结果。
2. 按 `→` 或点「下一步」，检查四阶段中高亮的最早出错环节。到「根因与对照」比较只换索引与直接提供新版段落的结果。
3. 在「调查与处置」展开只读工具时间轴，再到「修复与复测」比较前后答案与引用。「对照与回滚」可查看稳定题复测。切换到「生成冲突」可查看已记录的 Prompt 回滚指针。
4. 可点「自动演示」每 2.6 秒前进一步，或点任一步直接跳转。真实冻结报告默认案例的「对照与回滚」还可对比撤销索引修复前后的故障记录。

## CUDA 复现

完整安装使用 CUDA 版 PyTorch、Transformers 与 PyArrow。先在对应 CUDA 环境安装 PyTorch，再启用项目的 GPU 依赖组。Node2 冻结实验环境、指纹和人工复核步骤见 [复现指南](docs/reproducibility.md)。

```bash
python -m venv local/.venv-gpu
source local/.venv-gpu/bin/activate
python -m pip install '.[gpu,dev]'
python -c 'import torch; assert torch.cuda.is_available()'
```

### 入库、基准与故障回放

将数据和模型放在 `local/` 中。重跑冻结结果时，使用已有实验归档的样本和案例。新抽样命令用于生成新的开发及留出划分。

```bash
MODELS=local/models
RUN=local/phase3-repro
FROZEN=local/final-eval-55023a4
mkdir -p "$RUN"
chronotrace prepare-benchmark --raw local/raw/hoh_qas_240601_241201.parquet --output "$RUN/split" \
  --embedding-model "$MODELS/bge-small-en-v1.5" --seed 42
SAMPLE="$FROZEN/sample.json"
chronotrace benchmark-retrieval --sample "$SAMPLE" --output "$RUN/retrieval" \
  --embedding-model "$MODELS/bge-small-en-v1.5" --k 5 --seed 42 \
  --query-batches 8 32 --blocks 8192 32768 65536 --stress-rows 64000 240000 --budget-mib 256 --repeats 30
chronotrace baseline --sample "$SAMPLE" --output "$RUN/baseline" \
  --embedding-model "$MODELS/bge-small-en-v1.5" --generation-model "$MODELS/Qwen2.5-3B-Instruct" \
  --k 5 --seed 42 --verifier-model "$MODELS/MiniCheck-Flan-T5-Large" --support-threshold 0.8
python - "$FROZEN" "$RUN" <<'PY'
import json
import sys
from pathlib import Path
frozen, run = map(Path, sys.argv[1:])
for label in ("simulated-0", "simulated-1", "prompt"):
    name = f"cases-{label}.json"
    cases = json.loads((frozen / name).read_text())
    for case in cases:
        case.update(source=str(run / "baseline"), sample=str(frozen / "sample.json"))
    (run / name).write_text(json.dumps(cases))
PY
for label in simulated-0 simulated-1 prompt; do
  mode=simulated
  if [ "$label" = prompt ]; then mode=prompt-regression; fi
  chronotrace replay-faults --cases "$RUN/cases-$label.json" --output "$RUN/$label" \
    --generation-fault-mode "$mode" --generation-model "$MODELS/Qwen2.5-3B-Instruct" \
    --verifier-model "$MODELS/MiniCheck-Flan-T5-Large" --support-threshold 0.8
done
```

### 调查、评测与报告

从故障运行的 `summary.json` 取得 `DOC_ID` 和 `RUN_ID`。用同一个请求分别查看末端基线和带核验的阶段诊断。

```bash
DB="$RUN/simulated-0/trace.sqlite3"
chronotrace inspect --database "$DB" --id "$RUN_ID"
chronotrace diagnose --database "$DB" --id "$RUN_ID" --final-only
chronotrace diagnose --database "$DB" --id "$RUN_ID" --semantic
chronotrace impact --database "$DB" --doc-id "$DOC_ID"
chronotrace incidents --database "$DB"
chronotrace agent-triage --database "$DB" --run-id "$RUN_ID" --instruction '恢复适用版本' --dry-run
chronotrace agent-triage --database "$DB" --run-id "$RUN_ID" --instruction '恢复适用版本' --apply
chronotrace dossier --database "$DB" --doc-id "$DOC_ID"
chronotrace repair-metrics --database "$DB"
chronotrace report --database "$DB" --database "$RUN/simulated-1/trace.sqlite3" \
  --database "$RUN/prompt/trace.sqlite3" --database "$RUN/baseline/trace.sqlite3" \
  --retrieval-summary "$RUN/retrieval/summary.json" --output "$RUN/report.html"
```

用冻结评测归档生成完整五面板报告。

```bash
chronotrace report --database "$FROZEN/baseline/trace.sqlite3" \
  --database "$FROZEN/simulated-0/trace.sqlite3" --database "$FROZEN/simulated-1/trace.sqlite3" \
  --database "$FROZEN/prompt/trace.sqlite3" --database "$FROZEN/e2e/trace.sqlite3" \
  --retrieval-summary "$FROZEN/retrieval-summary.json" --metrics "$FROZEN/report-metrics.json" \
  --dossiers-dir "$FROZEN/dossiers" --triage-dir "$FROZEN/triage" --output "$FROZEN/report.html"
```

清理上面新生成的演示和重跑目录。

```bash
rm -r -- local/offline-demo local/phase3-repro
```

## 冻结实验核心结果

数据取自 Phase 2 的本地 `local/final-eval-55023a4/report-metrics.json`，冻结提交为 `55023a4`。检索表固定 RTX 3090、batch 32、压力语料 240,000 行，分块方法统一使用 32,768 行。全矩阵按 256 MiB 预算预估跳过，该行保留真实状态。FP32 的全组严格有序 ID 与分数比较为 24,000/24,000。

| 实验 A 方法 | 峰值已分配显存 | QPS | P95 批延迟 | 与 CPU FP64 有序 top-k 一致 |
|---|---:|---:|---:|---:|
| 全矩阵 FP32 | 预算预估跳过 | — | — | — |
| 串行分块 FP32 | 65.84 MiB | 794.17 | 41.05 ms | 960/960 |
| 双流重叠 FP32 | 113.97 MiB | 1495.91 | 22.72 ms | 960/960 |
| 分块 FP16 | 40.73 MiB | 960.57 | 37.19 ms | 902/960 |

实验 B 的 150 题 HoH 留出集包含 120 道变化题和 30 道稳定题。常规问答新版答案严格匹配从 80/150 到 82/150，答案与引用共同匹配从 77/150 到 72/150。三类模拟故障各实际完成 57 次。

| 171 次模拟故障 | 旧索引 | 上下文丢段 | 生成冲突 | 合计 |
|---|---:|---:|---:|---:|
| 仅看输出，异常信号 | 6/57 | 6/57 | 1/57 | 13/171 |
| 仅看输出，根因命中 | 0/57 | 0/57 | 0/57 | 0/171 |
| 结构＋数字，根因命中 | 57/57 | 57/57 | 18/57 | 132/171 |
| 结构＋MiniCheck，根因命中 | 57/57 | 57/57 | 46/57 | 160/171 |
| 缺索引成员或缺候选，分别返回证据不足 | 57/57 | 57/57 | 57/57 | 各 171/171 |

| 干预与复测 | 冻结结果 |
|---|---|
| 双来源 | 57 组中 29 对产生相同旧答案。仅换索引时，旧索引组新版答案匹配 24/29，上下文丢段组 0/29。直接给新版段落时两组均为 24/29 |
| 局部重建与索引回滚 | 重建恢复 30/57 个错误回答。回滚后 29/57 重现旧答案 |
| 稳定对照 | 30 道题参与 57 次成对复测，37 次初始正确的对照保持正确（37/37） |
| Prompt 退化与回滚 | 30 次真实生成经人工复核有 2 次给出旧值。结构＋MiniCheck 命中 2/2，另外 28 次零误报。回滚使其中 1/2 恢复新版答案 |

模拟替换控制输出差异，真实 Prompt 退化由模型实际生成。严格字符串评分对真实 Prompt 批次给出旧值 0/30，人工复核确认为 2/30，因此保留两个口径。缺字段消融衡量的是证据缺失时的拒判。历史 `codex/evidence-chain-verifier` 的 BoolQ/HotpotQA 400 题实验增益为零，故保留为独立分支。当前冻结结果对应经检索资格筛选的文档版本案例，外推到其他问答形式需另行验证。

## 源码入口

| 模块 | 入口 |
|---|---|
| GPU 分块、双流、tie-breaking | [retrieval/exact.py](src/rag_diag/retrieval/exact.py) |
| 全矩阵、上下文选择 | [retrieval/full_matrix.py](src/rag_diag/retrieval/full_matrix.py) |
| 故障注入和干预重放 | [faults/replay.py](src/rag_diag/faults/replay.py) |
| 分阶段诊断与 MiniCheck | [diagnosis/root_cause.py](src/rag_diag/diagnosis/root_cause.py)、[diagnosis/semantic.py](src/rag_diag/diagnosis/semantic.py) |
| Agent 工具接口与文档档案 | [diagnosis/agent.py](src/rag_diag/diagnosis/agent.py)、[diagnosis/dossier.py](src/rag_diag/diagnosis/dossier.py) |
| 局部索引重建、Prompt 回退 | [repair/index_ops.py](src/rag_diag/repair/index_ops.py)、[repair/prompt.py](src/rag_diag/repair/prompt.py) |
| 评测汇总、基准计时 | [evaluation/repair_metrics.py](src/rag_diag/evaluation/repair_metrics.py)、[trace/retrieval_benchmark.py](src/rag_diag/trace/retrieval_benchmark.py) |
| 离线演示和 HTML 报告 | [trace/offline_demo.py](src/rag_diag/trace/offline_demo.py)、[report/html.py](src/rag_diag/report/html.py) |

## 数据与许可

- 代码及公开的 24 题高校培养与开源治理样本采用 MIT 许可。全部条款和机构均为项目自编。 [样本 JSON](data/sample/policy_revisions_v1.json) · [MIT 许可证](LICENSE)
- Phase 2 时效性实验使用 HoH-QAs。获取和再使用原始数据请查阅发行方的许可和派生资料条款。 [数据卡](https://huggingface.co/datasets/russwest404/HoH-QAs) · [ACL 2025 论文](https://aclanthology.org/2025.acl-long.301/)
- 历史跨数据集实验使用 BoolQ 与 HotpotQA。原始数据遵循各自发行条款。 [BoolQ 论文](https://aclanthology.org/N19-1300/) · [HotpotQA 论文](https://aclanthology.org/D18-1259/)

[架构及字段隔离](docs/architecture.md) · [复现、测试与人工复核](docs/reproducibility.md)
