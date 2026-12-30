# KSCV-Trust 架构说明

## 1. 设计目标

把“可信”拆成四个可验证的环节：

- **K（Knowledge）**：知识怎样表示，才能被检查、被追溯。
- **S（Search & Reasoning）**：怎样在规则、概率网络与知识图谱上搜索，输出路径与不确定性。
- **C（Calibration）**：标注稀缺时，怎样校准特征分布与原型。
- **V（Verification）**：检索到证据后，怎样检查生成结果与证据是否一致。

五个前期实验被组织进四层能力：

```mermaid
flowchart LR
    K["K 知识表示<br/>自动驾驶故障诊断"] --> S["S 搜索与推理<br/>医疗混合诊断 / 图谱多跳问答"]
    S --> C["C 表征校准<br/>小样本图像分类"]
    C --> V["V 检索与校验<br/>低资源对比式 RAG"]
```

## 2. 技术架构

```mermaid
flowchart TB
    UI["Web 工作台<br/>总览 / 故障 / 医疗 / 图谱 / 小样本 / RAG"] --> API["统一 JSON API<br/>Python http.server"]
    API --> SVC["服务层<br/>backend/services.py"]
    SVC --> AUTO["K：auto_drive"]
    SVC --> MED["S：medical"]
    SVC --> KG["S：kg_search"]
    SVC --> FEW["C：fewshot"]
    SVC --> RAG["V：lowresource"]
    AUTO --> D1["规则 + 三元组"]
    MED --> D2["规则 / 先验 / 似然"]
    KG --> D3["kg.json / questions.json / results.json"]
    FEW --> D4["metrics / figures / logs"]
    RAG --> D5["qa / kb / retrieval / predictions"]
```

- **前端**：原生 HTML / CSS / JavaScript，无构建步骤；`static/js/app.js` 负责路由、页面渲染与交互。
- **后端**：`app.py` 使用 Python 标准库 `ThreadingHTTPServer` 提供静态文件与 JSON API；`backend/services.py` 把五个模块封装成统一服务。
- **模块适配**：`backend/modules/` 下保留各模块原始代码与结果。`KGSearchService` 复用图谱搜索代码；`MedicalService` 复用混合推理代码；`AutoDriveService` 是标准库重构版；`FewShotService` 与 `LowResourceService` 读取实验结果。
- **数据**：使用 JSON / JSONL / CSV，不依赖数据库；结果文件与代码一起版本管理。

## 3. API 一览

| 方法 | 路径 | 作用 |
|---|---|---|
| GET | `/api/health` | 服务状态 |
| GET | `/api/overview` | 总览指标与模块信息 |
| GET | `/api/kg/questions` | 30 道多跳题与算法对比 |
| POST | `/api/kg/search` | 运行指定题目与算法 |
| GET | `/api/medical/meta` | 症状、疾病、规则 |
| POST | `/api/medical/diagnose` | 规则 + 贝叶斯 + D-S 诊断 |
| GET | `/api/auto/meta` | 预设场景与图谱规模 |
| POST | `/api/auto/diagnose` | 规则 + 依赖图谱诊断 |
| GET | `/api/fewshot/summary` | 小样本主对比 / 消融 / 超参 |
| GET | `/api/rag/summary` | 低资源整体指标与案例类型统计 |
| GET | `/api/rag/cases` | 141 道测试题列表 |
| GET | `/api/rag/case/<qid>` | 单题题面、四个系统、Top-5 证据、诊断 |

## 4. 请求流程

以图谱问答为例：

1. 前端读取 `/api/kg/questions`，展示题目与算法选项。
2. 用户点击“运行搜索”，POST `/api/kg/search`。
3. `KGSearchService` 调用 BFS / A* / MCTS / 混合搜索，返回答案、路径、扩展节点、冗余率、耗时与轨迹。
4. 前端用 SVG 路径链、指标卡和对比表渲染结果。
5. 用户切换算法时，只重新请求当前题目，不刷新页面。

## 5. 设计取舍

- **默认离线回放**：小样本训练与低资源模型生成依赖较大的环境，系统默认读取已经保存的结果，保证课堂演示稳定；知识图谱、故障诊断、医疗混合推理为实时计算。
- **不跨模块强行联合训练**：五个模块的任务、数据和指标不同，系统选择“统一工作台 + 统一证据表”，而不是声称一个未验证的端到端模型。论文中将其作为可信性评估框架，而不是单一算法的性能比较。
- **可解释优先**：每个模块都保留中间结果：规则轨迹、贝叶斯后验、D-S 区间、搜索路径、检索证据、Top-5 排名。
- **可复现优先**：数据、结果、图表与代码一起存放；`docs/RESULTS.md` 给出指标来源，`docs/REPRODUCE.md` 给出运行方式。

## 6. 已知边界

- 低资源模块当前为结果回放与证据诊断，默认不在前端重新调用生成模型。
- 小样本模块的交互层读取实验指标与图表，不在前端重新训练 ResNet12。
- 五个模块没有共享训练目标；系统层面的“可信”是证据组合与展示，不是端到端联合优化。
- 医疗与故障诊断数据为课程模拟/半合成数据，不能用于真实医疗或车辆决策。
