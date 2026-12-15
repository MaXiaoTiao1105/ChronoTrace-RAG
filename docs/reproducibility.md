# 复现指南

## 纯 CPU 演示与测试

在仓库根目录用 Python 3.10 或 3.11 运行。基础安装和演示无需 CUDA、PyTorch 或模型文件。

```bash
python -m venv local/.venv
source local/.venv/bin/activate
python -m pip install .
chronotrace demo-offline --sample data/sample/policy_revisions_v1.json --output local/offline-demo
```

用浏览器打开 `local/offline-demo/report.html`。演示使用确定性模拟轨迹和合成支持分，在 GPU 面板将基准显示为缺失。它输出 SQLite 明细、`impact.json`、`incidents.json` 和评测汇总。要运行包含真实 CPU 张量操作的测试，在 Linux CI 上使用 CPU PyTorch wheel。

```bash
python -m pip install '.[dev]'
python -m pip install 'torch==2.6.0' --index-url https://download.pytorch.org/whl/cpu
python -m pytest -q
```

## RTAIComputingNode2 环境

在 Node2 的现有执行检出上，仅使用已通过 Git 同步的提交。精确复现 Phase 2 使用 `55023a491f8d9f6553ca14740c85b797137ab833`。对等环境为 Ubuntu 20.04、RTX 3090、Python 3.13.12、PyTorch 2.11.0+cu128、CUDA 12.8、Transformers 5.4.0。Phase 3 的可视化在 CPU 上读取冻结结果。

```bash
ssh RTAIComputingNode2
cd "$CHRONOTRACE_CHECKOUT"
git status --short
git rev-parse HEAD
nvidia-smi
python -m venv local/.venv-gpu
source local/.venv-gpu/bin/activate
python -m pip install 'torch==2.11.0' --index-url https://download.pytorch.org/whl/cu128
python -m pip install '.[gpu,dev]' 'transformers==5.4.0' 'pyarrow==24.0.0'
python -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda)'
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
```

`CHRONOTRACE_CHECKOUT` 由使用者设为自己的 Node2 检出路径。冻结环境从 Miniforge 环境加载 C++ 运行库。如复现时遇到 `GLIBCXX` 错误，使用该 Python 环境配套的 libstdc++。请依 Node2 实际空闲 GPU 设置 `CUDA_VISIBLE_DEVICES`。[版本化参数示例](../configs/default.json)。

## 确认冻结指纹

使用冻结目录中的 `sample.json`、独立 `references.json`、三份 `cases-*.json`、`case-freeze.json` 及 `model-fingerprints.json`。保持样本原有字节内容，重采样将产生不同评测结果。课程提交时可用报告记录关联样本、运行和人工判断。

| 对象 | 冻结值 |
|---|---|
| HoH-QAs revision | `8f12fd356240fa9386d20346fe1e1f9b928d1b64` |
| HoH 原始 Parquet SHA-256 | `73f7169ceda6d548c27be7803d44a7a050d7067d969476ba06481eebfc20342f` |
| `sample.json` SHA-256 | `073f8e90ec52827e5b78bfe114a9e3e3a89469cc0598e7d47a6c01afd5260ca6` |
| `references.json` SHA-256 | `2746973064aed0353669b0a93c0b8df236a76d0874ec5295b494c2a213913444` |
| BGE-small-en-v1.5 模型身份 | `27c1364ec66c0910f62adeff9b7c39bc9f87227f744600ef6eb368e456768ca4` |
| Qwen2.5-3B-Instruct 模型身份 | `12da7e36c8010c6d344613bd63c9213e7e9157383b91541c6e93e875c484322e` |
| MiniCheck-Flan-T5-Large 模型身份 | `e861b8a9e75d947be33e52f6ab717a031f783886d3aca12d70a257db733ac91b` |

```bash
FROZEN=local/final-eval-55023a4
MODELS=local/models
sha256sum "$FROZEN/sample.json" "$FROZEN/references.json" "$FROZEN"/cases-*.json
python - "$MODELS" <<'PY'
import sys
from pathlib import Path
from rag_diag.trace.replay import fingerprint
for name in ("bge-small-en-v1.5", "Qwen2.5-3B-Instruct", "MiniCheck-Flan-T5-Large"):
    print(name, fingerprint(str(Path(sys.argv[1]) / name))["identity"])
PY
```

`case-freeze.json` 保存案例 SHA-256 和资格，`freeze.json` 保存样本文件指纹与历史排除来源。冻结种子为 `20261215`，生成和检索种子为 `42`，`k=5`，语义支持阈值 `0.8`，正常提示词 `snapshot-qa-v4`。留出集为 120 道变化题和 30 道稳定题，与历史开发文档的交集为空。60 个变化候选按候选证据可构造性选出，分为两个模拟分片，另取前 30 个运行真实 Prompt 退化。检索压力集在 300 个真实留出段落后追加合成向量。

## 运行和复查

README 中的命令覆盖入库、检索基准、基线、故障回放和报告生成。复现冻结队列时使用原冻结目录的样本和案例。若把输出写到新目录，复制各 `cases-*.json` 并把每条的 `source` 改成新 baseline 目录，保留 case ID、`support_id`、`control_id` 和顺序。冻结目录的本地实验入口 `start.sh`、`faults.sh`、`evidence.sh` 和 `report.py` 可用于查阅原执行参数和独立评分逻辑。公共仓库提供 24 题可运行样本。精确重放原冻结队列需要课程实验归档中的历史排除列表、案例、参考答案和模型文件。

1. 核对 `report-metrics.json` 的 `experiment_b.diagnoses.*.records`；按 `run_id` 查 `trace.sqlite3`，对照 `fault-labels.json` 以及缺字段消融结果。
2. 查一个误判或证据不足的请求。先核对候选栈是否包含适用段落，再看上下文是否保留它；生成阶段优先检查引用映射与核验绑定的原文和逐声明支持分。
3. 复核人先遮盖自动诊断，在旧版和新版原文中分别定位答案，标注「新版」「旧版」「仅提到历史值」「无法回答」或「待定」，再核对修复生成与回滚输出。保留问题、请求 ID、原文、理由和结论。严格评分与人工复核分别报告。
4. 归档每次独立实验的提交、运行清单、数据和模型指纹、GPU 配置、原始计数、SQLite 请求、Agent 工具记录和人工复核。需要合并查看多个分片时重复传入 `--database`。

清理自己在 README 创建的演示和临时重跑目录。

```bash
rm -r -- local/offline-demo local/phase3-repro
```
