# 医疗症状辅助诊断 · 混合推理与轻量化代码
---

## 一、环境配置教程

### 方式 A：仅运行核心算法
核心推理模块（`knowledge_base.py`、`rule_reasoning.py`、`bayesian_network.py`、
`ds_evidence.py`、`hybrid_reasoner.py`、`lightweight.py`）**仅使用 Python 标准库**，
Python 3.8+ 均可直接运行。

```bash
# 任意 Python 3.8+ 解释器
python hybrid_reasoner.py     # 查看混合推理诊断演示
python run_all.py             # 诊断演示 + 轻量化对比 + 生成图表
```

### 方式 B：运行量化实验并生成对比图（可选依赖）
`experiment.py` 默认会绘制对比柱状图，需要 `numpy` 与 `matplotlib`。

```bash
# 1) 建议使用虚拟环境（可选）
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 2) 安装可选依赖
pip install -r requirements.txt

# 3) 运行实验
python experiment.py
```
---

## 二、运行说明（各文件职责）

| 文件 | 职责 | 运行方式 |
|---|---|---|
| `knowledge_base.py` | 医疗症状→疾病知识库：规则集、先验 `P(D)`、似然 `P(S\|D)`、多源证据 | 被其他模块导入 |
| `rule_reasoning.py` | 确定性推理：正向链 + 反向链规则演绎，假言推理与确定因子合成 | 被 `hybrid_reasoner.py` 导入 |
| `bayesian_network.py` | 不确定性推理①：朴素贝叶斯（链式法则 + 贝叶斯定理后验） | 被 `hybrid_reasoner.py` 导入 |
| `ds_evidence.py` | 不确定性推理②：D-S 证据理论（mass / Bel / Pl / Dempster 合成 + 冲突 K） | 被 `hybrid_reasoner.py` 导入 |
| `hybrid_reasoner.py` | 混合推理框架：规则锁定 → 贝叶斯后验 → D-S 融合（五步流水线） | `python hybrid_reasoner.py` |
| `lightweight.py` | 轻量化三招：结构化剪枝 / INT8 量化 / 知识蒸馏 | 被 `experiment.py` 导入 |
| `experiment.py` | 进阶量化实验：体积/计算量/准确率/后验MAE 对比 + 柱状图 | `python experiment.py` |
| `run_all.py` | 一键演示入口：诊断样例 + 轻量化对比 + 图表 | `python run_all.py` |

### 典型调用示例
```python
from hybrid_reasoner import diagnose

# 输入患者症状集合，输出带可信度与解释的诊断结论
res = diagnose({"发热", "咳嗽", "乏力"})
print(res["final_disease"], res["final_belief"], res["explain"])
```

---

## 三、结果解读文档

### 1. 混合推理诊断（`hybrid_reasoner.py`）
- **Step 1 规则锁定**：基于医学规则库做确定性推理，快速得到候选疾病集合与确定因子 `cf`。
- **Step 2 贝叶斯后验**：以 `P(D|S) = P(S|D)P(D)/P(S)` 计算各疾病后验概率。
- **Step 3 D-S 融合**：将两个独立证据源（规则证据 + 贝叶斯证据）经 Dempster 规则合成，
  输出信任函数 `Bel`、似然函数 `Pl` 与冲突系数 `K`。当 `K` 较高时提示证据冲突，需人工复核。
- **Step 4–5 合成与解释**：取 `Bel` 最高者为最终结论，并附逐步推理路径，保证可解释、可追溯。

### 2. 量化实验结论（`results/metrics.csv` + `results/comparison.png`）
固定随机种子（`seed=42`），数据集由贝叶斯网络作为"真实生成模型"合成 2000 条样本，
对比 教师(浮点BN) / INT8量化BN / 剪枝BN / 蒸馏学生 四类模型：

| 模型 | 体积(bytes) | 计算量(MAC) | Top-1(%) | 后验MAE |
|---|---|---|---|---|
| 原始(浮点BN) | 112 | 28 | 75.55 | 0.0000 |
| INT8 量化 BN | **28（↓75%）** | 28 | 75.55 | 0.0032 |
| 剪枝 BN | 112 | 25 | 76.00 | 0.0482 |
| 蒸馏 | 112 | 24 | 75.55 | ≈0.0000 |

**解读**：
- **INT8 量化**将参数字节从 4B 压到 1B，模型体积下降 **75%**，Top-1 准确率几乎无损（后验 MAE 仅 0.0032），
  最符合"移动端/嵌入式端侧实时推理"的轻量化目标。
- **结构化剪枝**在保持（略升）准确率的同时把单次推理计算量由 28 降至 25 MAC。
- **知识蒸馏**把"乘积—归一化"的贝叶斯结构压缩为单层线性 softmax，计算量降至 24 MAC，推理图极简。
- 规则剪枝：规则集由 5 条降至 3 条（规则体积 25B→15B），确定性推理搜索空间同步缩小。

> 注：本实验以贝叶斯网络自身为近似最优基准，量化/剪枝/蒸馏均在不显著损失精度的前提下实现压缩，
---

## 四、目录结构

```
code/
├── knowledge_base.py      # 知识库
├── rule_reasoning.py      # 确定性推理（规则演绎）
├── bayesian_network.py    # 不确定性推理①（贝叶斯）
├── ds_evidence.py         # 不确定性推理②（D-S 证据理论）
├── hybrid_reasoner.py     # 混合推理框架
├── lightweight.py         # 轻量化：剪枝 / 量化 / 蒸馏
├── experiment.py          # 进阶量化实验 + 图表
├── run_all.py             # 一键演示入口
├── requirements.txt       # 可选依赖
├── README.md              # 本文件
└── results/
    ├── metrics.csv        # 实验数值（可复现）
    └── comparison.png     # 对比柱状图（需 matplotlib）
```
