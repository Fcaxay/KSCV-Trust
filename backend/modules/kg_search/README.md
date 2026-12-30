# 人工智能学术知识图谱多跳问答搜索——代码说明

本项目把 2–4 跳知识图谱问答看成状态空间搜索，比较 BFS、A*、MCTS，并用遗传算法、LLM 动作校验、路径分类器和专家规则做混合增强。

## 1 运行环境

需要 Python 3.10 以上。安装依赖：

```bash
pip install -r requirements.txt
```

## 2 目录结构

```text
SouceCode/
├─ README.md
├─ requirements.txt
├─ run_all.ps1
├─ data/
│  ├─ kg.json                     # 实体与三元组
│  └─ questions.json              # 30 道题、gold 路径、划分
├─ src/
│  ├─ kg_data.py                  # 原始实体/关系/论文/奖项记录
│  ├─ build_data.py               # 构图 + 问题唯一性校验
│  ├─ kg.py                       # 图加载、邻接表、主题画像
│  ├─ state.py                    # 状态、动作、转移、目标判定
│  ├─ heuristic.py                # 7 维特征与 h(n)
│  ├─ search/bfs.py               # BFS
│  ├─ search/astar.py             # A* 与混合搜索骨架
│  ├─ search/mcts.py              # UCT + rollout
│  ├─ ga.py                       # 遗传算法优化 h(n)
│  ├─ llm_assist.py               # LLM 动作校验 / reward / 解释
│  ├─ classifier.py               # 逻辑回归路径价值分类器
│  ├─ expert.py                   # 6 条专家规则
│  ├─ hybrid.py                   # 规则 + 学习 + 搜索
│  ├─ evaluate.py                 # 全量实验与结果
│  └─ demo.py                     # 单题演示
├─ experiments/
│  ├─ results.json                # 指标与逐题结果
│  ├─ per_question.csv            # 逐题明细
│  └─ classifier.json             # 分类器参数
└─ tests/
   └─ test_smoke.py               # 数据 / 搜索 / 模型检查
```

## 3 运行方法

先进入代码目录：

```bash
cd SouceCode
```

构建数据并校验题目：

```bash
python src/build_data.py
```

重新跑实验：

```bash
python src/evaluate.py
```

单题演示：

```bash
python src/demo.py --compare --q q29 --explain
python src/demo.py --q q02 --algo hybrid
```

也可以直接运行：

```powershell
powershell -ExecutionPolicy Bypass -File run_all.ps1
```

## 4 结果速览

测试集 8 道 2–4 跳问题：

| 算法            | 准确率   | 平均扩展节点 | 冗余路径占比 |
| ------------- | -----:| ------:| ------:|
| BFS           | 100%  | 66.38  | 87.2%  |
| A*（手工 h）      | 100%  | 26.88  | 78.8%  |
| A*（GA h）      | 100%  | 7.12   | 32.7%  |
| MCTS（300 次模拟） | 87.5% | 58.75  | 63.8%  |
| A*+LLM        | 100%  | 4.50   | 8.8%   |
| A*+专家         | 100%  | 5.62   | 23.5%  |
| 混合架构          | 100%  | 4.50   | 8.8%   |
| 混合 + 5% 幻觉    | 87.5% | 4.50   | 19.2%  |

从 BFS 到混合架构，平均扩展节点下降 93.2%，冗余路径占比从 87.2% 降到 8.8%，准确率保持 100%。

## 5 需要说明的地方

- 数据是半合成的模拟数据，部分作者、机构和获奖信息做过简化，不能用于真实事实查询。
- LLM 实验使用离线语义代理，没有调用外部 API；报告里的 LLM 结论是机制验证，不是评测某个具体大模型。
- 测试集只有 8 道题，统计波动比较大；GA 也只在 8 道验证题上优化，没有做嵌套交叉验证。
- 分类器标签使用了离线可达性，真实使用时需要换成搜索成功/失败记录或人工标注。
