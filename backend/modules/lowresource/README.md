# 低资源语言对比式 RAG 实验——代码说明

本目录是课程实验的代码和数据，报告与课堂汇报单独提交。实验用 Swahili 作为低资源语言、English 作为高资源参照，在 Belebele 上做小规模跨语言 RAG 对比。所有推理均在本地单机完成。

## 1. 运行条件

- Python 3.10+
- 本机 Ollama，已安装 `bge-m3` 和 `aya-expanse:8b`
- Python 依赖见 `requirements.txt`；主要用到 numpy 和标准库。报告/PPT 生成不在这份代码里。

启动 Ollama 后，先确认两个模型可用：

```powershell
ollama list
```

## 2. 目录结构

```text
02_代码/
├─ README.md
├─ requirements.txt
├─ data/
│  ├─ belebele/
│  │  ├─ swh_Latn.jsonl
│  │  └─ eng_Latn.jsonl
│  └─ processed/
│     ├─ qa_sw_en_train.jsonl
│     ├─ qa_sw_en_dev.jsonl
│     ├─ qa_sw_en_test.jsonl
│     ├─ kb_en.jsonl
│     ├─ kb_sw.jsonl
│     ├─ sample_10.jsonl
│     └─ stats.json
├─ results/
│  ├─ bge_m3_retrieval.json
│  ├─ aya_test_baseline_summary.json
│  ├─ aya_test_mono_summary.json
│  ├─ aya_test_upper_summary.json
│  ├─ aya_dev_baseline_summary.json
│  ├─ contrastive_reranker.json
│  ├─ fact_consistency_dev_summary.json
│  ├─ aya_dev_selfcheck_summary.json
│  ├─ aya_dev_parallel_summary.json
│  └─ ...（逐题结果和中间文件）
└─ src/
   ├─ prepare_belebele.py         # 原始 jsonl → RAG 数据
   ├─ retrieve_bge_m3.py          # bge-m3 跨语言/单语检索
   ├─ embed_queries_all.py        # 查询向量缓存
   ├─ embed_options.py            # 选项向量
   ├─ embed_train_options.py
   ├─ train_contrastive_reranker.py  # 对角对比重排
   ├─ train_fact_consistency.py      # 选项—证据对比打分
   ├─ run_llm_test.py             # 测试集 native / cross RAG
   ├─ run_llm_mono.py             # 测试集单语 RAG
   ├─ run_llm_test_upper.py       # 高资源 English 上界
   ├─ run_llm_dev.py              # 验证集三种系统
   ├─ run_llm_dev_variants.py     # top1、English 上界
   ├─ run_llm_dev_selfcheck.py    # 自检修正
   ├─ run_llm_dev_parallel.py     # 平行 Swahili 证据
   ├─ run_llm_dev_explicit_translate.py
   └─ analyze_support.py          # 支持度与正确性分析
```

## 3. 数据来源与切分

原始数据来自 Belebele 的 `swh_Latn` 和 `eng_Latn`：

- 每种语言 900 题、488 篇文章、4 个选项；
- 按文章 link 做 70%/15%/15% 切分：341/73/74 篇文章，624/135/141 道题；
- 两侧 `link + question_number` 全部对齐，正确选项下标不一致 0 条。

Belebele 官方定位是测试集，没有官方 Swahili 训练集。这里的 train/dev/test 是课程小规模重新切分，不能和官方榜单结果直接比较。

## 4. 运行顺序

```powershell
# 1. 整理数据
python src/prepare_belebele.py

# 2. 检索
python src/retrieve_bge_m3.py

# 3. 缓存查询/选项向量
python src/embed_queries_all.py
python src/embed_options.py
python src/embed_train_options.py

# 4. 训练轻量对比重排、事实对比打分
python src/train_contrastive_reranker.py
python src/train_fact_consistency.py

# 5. 测试集基线
python src/run_llm_test.py
python src/run_llm_mono.py
python src/run_llm_test_upper.py

# 6. 验证集消融
python src/run_llm_dev.py
python src/run_llm_dev_variants.py
python src/run_llm_dev_selfcheck.py
python src/run_llm_dev_parallel.py
python src/run_llm_dev_explicit_translate.py
python src/analyze_support.py
```

## 5. 主要结果

测试集 141 题：

| 系统 | 准确率 | 事实错误率（1−准确率） |
|---|---:|---:|
| 原生 LLM | 22.7% | 77.3% |
| 跨语言 RAG | 29.8% | 70.2% |
| 单语 RAG | 33.3% | 66.7% |
| English 高资源上界 | 76.6% | 23.4% |

检索：

| 检索 | R@1 | R@5 |
|---|---:|---:|
| Swahili → English | 78.0% | 92.2% |
| Swahili → Swahili | 87.2% | 97.2% |

验证集 135 题：

- 跨语言 RAG 32.6%；
- 单语 RAG 28.9%；
- Aya 自检 31.1%；
- 显式翻译 28.9%；
- English 高资源上界 69.6%；
- 对比重排前后 R@1 均为 64.4%（测试集均为 78.0%），没有增益。

结论：检索召回已经较高，主要瓶颈在生成器对 Swahili 问题和选项的理解；轻量对比重排和事实一致性分支没有带来稳定提升。

## 6. 需要说明的地方

- Belebele 没有人工幻觉标签，报告用“1 − 准确率”作为事实错误率的保守代理，并另外分析选项—证据支持度。
- 只做了 Swahili 一种低资源语言、只用了 Aya Expanse 8B；不能外推到所有低资源语言或所有 LLM。
- 编码器采用对角对比权重，未做全参数微调；事实校验未训练完整 NLI 模型。
- 测试集只在最后跑一次；调参和消融都在验证集上完成。
