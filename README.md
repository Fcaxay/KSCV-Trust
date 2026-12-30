# KSCV-Trust

**资源受限场景下可信知识增强推理平台**  
Knowledge · Search & Reasoning · Calibration · Verification

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

![KSCV-Trust 系统总览](docs/screenshots/overview.png)

KSCV-Trust 把课程前期的五组实验组织成 **K-S-C-V** 四层能力，用一个本地 Web 工作台统一呈现。它不是五个独立脚本的集合，而是一个可运行、可复现、可讲解的系统：故障诊断、医疗混合推理、知识图谱多跳问答为实时计算；小样本校准与低资源 RAG 读取已经跑好的实验结果，保证课堂演示稳定。

## 1. 五个模块

| 层 | 模块 | 任务 | 核心方法 | 默认模式 |
|---|---|---|---|---|
| K | 自动驾驶感知故障诊断 | 从故障现象定位故障，追溯受影响模块与功能 | 产生式规则 + 依赖知识图谱反向 BFS | 实时计算 |
| S | 医疗症状混合诊断 | 症状 → 疾病，并给出可信区间 | 规则演绎 + 贝叶斯后验 + D-S 证据融合 | 实时计算 |
| S | AI 学术图谱多跳问答 | 2–4 跳知识图谱问答 | BFS / A* / MCTS / GA / LLM / 专家规则 | 实时计算 |
| C | 小样本图像分类校准 | 5-way 1-shot / 5-shot | ResNet12 + CalUnit + Tukey/DC/APU | 结果回放 |
| V | 低资源语言对比式 RAG | Swahili 问题 + English 证据 | bge-m3 / 对比重排 / 事实一致性诊断 | 结果回放 |

## 2. 主要结果

| 模块 | 关键结果 |
|---|---|
| 自动驾驶故障诊断 | 规则与图谱测试 15/15，单次诊断约 0.08 ms |
| 医疗混合诊断 | 发热 + 咳嗽示例：呼吸道感染，综合可信度 0.94，冲突 K=0.345；INT8 量化体积下降约 75% |
| 图谱多跳问答 | 测试集 8 题：BFS 平均扩展 66.4 → 混合架构 4.5（−93.2%），准确率保持 100%；MCTS 87.5%；5% LLM 幻觉下 87.5% |
| 小样本校准 | 5-way 5-shot 75.98%，5-way 1-shot 63.91%；APU 单独带来 1-shot +6.53；耗时 47.19 ms/episode |
| 低资源 RAG | 测试集 141 题：原生 LLM 22.7%，跨语言 RAG 29.8%，单语 RAG 33.3%，English 上界 76.6%；跨语言 Recall@5 92.2% |

低资源模块的核心诊断结论：**检索强不等于生成可靠**。跨语言检索 Recall@5 已达 92.2%，但端到端准确率只有 29.8%；同一模型在 English 上界达到 76.6%，说明主要瓶颈在低资源语言理解与选项对齐，而不是“找不找得到证据”。

## 3. 快速开始

```powershell
# 1) 进入项目目录
cd KSCV-Trust

# 2) 建议创建虚拟环境
python -m venv .venv
.venv\Scripts\Activate.ps1

# 3) 安装依赖（默认模式只需要 numpy）
pip install -r requirements.txt

# 4) 启动
python app.py
```

打开 <http://127.0.0.1:8000>。也可以运行 `python app.py --open` 自动打开浏览器。

默认模式不需要数据库、外部 API 或浏览器构建工具；知识图谱搜索、故障诊断和医疗混合推理实时计算，小样本与低资源 RAG 读取仓库内的实验结果。

## 4. 目录结构

```text
KSCV-Trust/
├─ app.py                         # 标准库 HTTP 服务 + JSON API + 静态文件
├─ backend/
│  ├─ services.py                 # 五个模块的统一服务层
│  └─ modules/
│     ├─ auto_drive/              # K：规则 + 依赖图谱（标准库重构）
│     ├─ medical/                 # S：规则 / 贝叶斯 / D-S
│     ├─ kg_search/               # S：BFS / A* / MCTS / GA / LLM / 专家
│     ├─ fewshot/                 # C：ResNet12 + CalUnit + APU（代码与结果）
│     └─ lowresource/             # V：bge-m3 / 对比重排 / 事实校验
├─ static/
│  ├─ index.html
│  ├─ css/styles.css
│  ├─ js/app.js
│  └─ img/                        # 小样本实验图
├─ docs/
│  ├─ screenshots/                # 系统界面图
│  ├─ demo/                       # 1 分钟系统演示视频
│  ├─ ARCHITECTURE.md
│  ├─ RESULTS.md
│  ├─ REPRODUCE.md
│  ├─ DATA_LICENSE.md
│  └─ DEMO_SCRIPT.md
├─ tests/test_api.py              # 服务层冒烟测试
├─ requirements.txt
├─ run.bat
├─ run.ps1
├─ LICENSE
└─ README.md
```

## 5. 结果索引

论文中的关键表图可以在仓库内找到对应来源：

| 论文内容 | 仓库位置 |
|---|---|
| 五个模块与 KSCV 对应关系 | `README.md` 第 1 节；`docs/ARCHITECTURE.md` |
| 图谱搜索主结果 | `backend/modules/kg_search/experiments/results.json` |
| 小样本主对比 / 消融 / 超参 | `backend/modules/fewshot/results/metrics/` |
| 低资源检索 / 生成 / 消融 | `backend/modules/lowresource/results/` |
| 医疗诊断与轻量化 | `backend/modules/medical/results/` |
| 系统截图 | `docs/screenshots/` |
| 1 分钟演示视频 | `docs/demo/KSCV-Trust_系统演示.mp4` |

## 6. 复现说明

- 默认系统：`python app.py`，见 `docs/REPRODUCE.md`。
- 图谱搜索复现：`cd backend/modules/kg_search`，按模块 README 运行 `python src/evaluate.py`。
- 医疗混合推理：`cd backend/modules/medical`，运行 `python run_all.py`。
- 小样本训练：见 `backend/modules/fewshot/code/README.md`，需要 PyTorch 与 mini-ImageNet。
- 低资源 RAG：见 `backend/modules/lowresource/README.md`，需要本地 Ollama、bge-m3 与 aya-expanse:8b；系统默认直接使用仓库内的实验结果，不要求现场跑模型。

## 7. 数据与边界

| 数据 | 说明 |
|---|---|
| 自动驾驶感知故障 | 课程自建半合成数据：8 条规则、33 条三元组 |
| 医疗症状 | 模拟知识库与模拟生成数据，仅用于算法演示 |
| AI 学术图谱 | 147 个实体、369 条三元组、30 道 2–4 跳题，半合成教学数据 |
| mini-ImageNet | 公开小样本基准；仓库不重新分发原始图像 |
| Belebele | Swahili / English 平行阅读理解；仓库包含本次切分后的数据与结果 |

系统把“可信”拆成**准确、可解释、可校准、可校验**四个视角，但不声称五个模块已经端到端联合训练。它更像一个“可信推理工作台”：把不同来源的证据、区间、路径和失效模式放在同一个界面里，便于比较与复核。医疗模块不作为临床决策依据。

## 8. 课程与前期实验说明

本项目为 2026 秋《人工智能》期末课程论文的系统实现，作者：吴浩骏（202425310717）。部分模块算法来自课程前期五组实验；本文在此基础上完成统一平台、接口、可信评估、系统测试、演示视频与论文撰写。数据来源与使用边界见 `docs/DATA_LICENSE.md`。

## 9. License

代码采用 MIT License，见 `LICENSE`。数据与第三方模型的许可另行说明，见 `docs/DATA_LICENSE.md`。
