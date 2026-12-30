# -*- coding: utf-8 -*-
"""自动驾驶感知故障诊断：产生式规则 + 依赖知识图谱。

本模块是前期课堂实验的轻量重构版本，只使用 Python 标准库，
便于统一平台在任意 Python 3.10+ 环境中启动。
"""
from __future__ import annotations

import time
from collections import deque
from typing import Dict, List, Tuple

# ---------------------------------------------------------------------------
# 1. 知识图谱（38 个节点、33 条三元组）
# ---------------------------------------------------------------------------
TRIPLES: List[Tuple[str, str, str]] = [
    # 传感器采集数据
    ("摄像头", "采集", "图像"),
    ("激光雷达", "采集", "点云"),
    ("毫米波雷达", "采集", "雷达目标"),
    ("GPS", "提供", "定位"),
    ("IMU", "提供", "姿态"),
    # 感知模块依赖传感器
    ("目标检测", "依赖", "摄像头"),
    ("目标检测", "依赖", "激光雷达"),
    ("车道线检测", "依赖", "摄像头"),
    ("障碍物跟踪", "依赖", "毫米波雷达"),
    ("多传感器融合", "依赖", "目标检测"),
    ("多传感器融合", "依赖", "车道线检测"),
    ("多传感器融合", "依赖", "障碍物跟踪"),
    ("定位模块", "依赖", "GPS"),
    ("定位模块", "依赖", "IMU"),
    # 自动驾驶功能依赖感知模块
    ("AEB", "依赖", "多传感器融合"),
    ("ACC", "依赖", "障碍物跟踪"),
    ("车道保持", "依赖", "车道线检测"),
    ("高速NOA", "依赖", "多传感器融合"),
    ("高速NOA", "依赖", "定位模块"),
    ("城市NOA", "依赖", "多传感器融合"),
    ("城市NOA", "依赖", "目标检测"),
    # 故障现象
    ("摄像头", "故障现象", "图像模糊"),
    ("激光雷达", "故障现象", "点云缺失"),
    ("毫米波雷达", "故障现象", "雷达误检"),
    ("GPS", "故障现象", "定位漂移"),
    ("多传感器融合", "故障现象", "时间戳不同步"),
    ("多传感器融合", "故障现象", "目标漏检"),
    # 维修措施
    ("清洁镜头", "处理", "摄像头镜头污渍/雨雪遮挡"),
    ("散热", "处理", "激光雷达过热保护"),
    ("时间同步校准", "处理", "时间同步异常"),
    ("滤波融合", "处理", "毫米波雷达多径干扰"),
    ("模型回滚", "处理", "融合算法异常"),
    ("惯导切换", "处理", "GPS信号遮挡"),
]

# 节点类型（用于前端着色）
NODE_TYPES: Dict[str, str] = {}
for _h, _r, _t in TRIPLES:
    if _h not in NODE_TYPES:
        NODE_TYPES[_h] = "未知"
    if _t not in NODE_TYPES:
        NODE_TYPES[_t] = "未知"

for _n in ["摄像头", "激光雷达", "毫米波雷达", "GPS", "IMU", "图像", "点云", "雷达目标", "定位", "姿态"]:
    NODE_TYPES[_n] = "传感器"
for _n in ["目标检测", "车道线检测", "障碍物跟踪", "多传感器融合", "定位模块"]:
    NODE_TYPES[_n] = "模块"
for _n in ["AEB", "ACC", "车道保持", "高速NOA", "城市NOA"]:
    NODE_TYPES[_n] = "功能"
for _n in [
    "图像模糊", "点云缺失", "雷达误检", "定位漂移", "时间戳不同步", "目标漏检",
    "摄像头镜头污渍/雨雪遮挡", "激光雷达过热保护", "时间同步异常",
    "毫米波雷达多径干扰", "融合算法异常", "GPS信号遮挡",
]:
    NODE_TYPES[_n] = "故障"
for _n in ["清洁镜头", "散热", "时间同步校准", "滤波融合", "模型回滚", "惯导切换"]:
    NODE_TYPES[_n] = "措施"


class RuleEngine:
    """正向链产生式规则引擎。"""

    def __init__(self) -> None:
        self.rules: List[Dict] = []

    def add_rule(self, conditions: Dict[str, str], conclusion: Dict[str, str], name: str) -> None:
        self.rules.append({"name": name, "conditions": conditions, "conclusion": conclusion})

    def forward_chain(self, facts: Dict[str, str], max_iter: int = 10):
        facts = dict(facts)
        derived: List[Tuple[str, str, str]] = []
        for _ in range(max_iter):
            changed = False
            for rule in self.rules:
                if all(facts.get(k) == v for k, v in rule["conditions"].items()):
                    for k, v in rule["conclusion"].items():
                        if facts.get(k) != v:
                            facts[k] = v
                            derived.append((rule["name"], k, v))
                            changed = True
            if not changed:
                break
        return facts, derived


def build_rule_engine() -> RuleEngine:
    engine = RuleEngine()
    engine.add_rule(
        {"感知现象": "图像模糊", "天气": "雨天"},
        {"故障": "摄像头镜头污渍/雨雪遮挡", "故障等级": "中", "建议": "清洁镜头并切换雷达融合"},
        "R1",
    )
    engine.add_rule(
        {"感知现象": "点云缺失", "传感器温度": "高"},
        {"故障": "激光雷达过热保护", "故障等级": "高", "建议": "降低采集频率并散热"},
        "R2",
    )
    engine.add_rule(
        {"感知现象": "时间戳不同步", "模块": "多传感器融合"},
        {"故障": "时间同步异常", "故障等级": "高", "建议": "重启时间同步服务并校准"},
        "R3",
    )
    engine.add_rule(
        {"感知现象": "定位漂移", "卫星信号": "弱"},
        {"故障": "GPS信号遮挡", "故障等级": "中", "建议": "切换惯导+视觉里程计"},
        "R4",
    )
    engine.add_rule(
        {"感知现象": "雷达误检", "天气": "雨雾"},
        {"故障": "毫米波雷达多径干扰", "故障等级": "中", "建议": "滤波并融合视觉"},
        "R5",
    )
    engine.add_rule(
        {"感知现象": "目标漏检", "摄像头": "正常", "激光雷达": "正常", "融合模块": "异常"},
        {"故障": "融合算法异常", "故障等级": "高", "建议": "回滚融合模型并检查标定"},
        "R6",
    )
    engine.add_rule(
        {"故障": "摄像头镜头污渍/雨雪遮挡", "自动驾驶功能": "高速NOA"},
        {"风险": "车道保持降级", "风险等级": "中"},
        "R7",
    )
    engine.add_rule(
        {"故障": "激光雷达过热保护", "自动驾驶功能": "城市NOA"},
        {"风险": "紧急制动并退出自动驾驶", "风险等级": "高"},
        "R8",
    )
    return engine


SENSOR_MAP = {
    "摄像头镜头污渍/雨雪遮挡": "摄像头",
    "激光雷达过热保护": "激光雷达",
    "时间同步异常": "多传感器融合",
    "GPS信号遮挡": "GPS",
    "毫米波雷达多径干扰": "毫米波雷达",
    "融合算法异常": "多传感器融合",
}

_MODULE_KEYWORDS = ["检测", "跟踪", "融合", "定位模块"]


def reverse_dependency_bfs(start: str, max_depth: int = 6):
    """从故障实体出发，沿“依赖”边反向追溯受影响的上游模块和功能。"""
    reverse_adj: Dict[str, List[str]] = {}
    for head, relation, tail in TRIPLES:
        if relation == "依赖":
            reverse_adj.setdefault(tail, []).append(head)

    visited = {start}
    queue = deque([(start, 0)])
    layers: Dict[int, List[str]] = {0: [start]}
    while queue:
        node, depth = queue.popleft()
        if depth >= max_depth:
            continue
        for head in reverse_adj.get(node, []):
            if head not in visited:
                visited.add(head)
                queue.append((head, depth + 1))
                layers.setdefault(depth + 1, []).append(head)
    return layers


def query_fault_effects(entity: str):
    layers = reverse_dependency_bfs(entity)
    modules: List[str] = []
    functions: List[str] = []
    for depth, nodes in layers.items():
        if depth == 0:
            continue
        for node in nodes:
            if any(k in node for k in _MODULE_KEYWORDS):
                modules.append(node)
            else:
                functions.append(node)
    return modules, functions, layers


# 预设场景：每个场景对应一个事实字典，前端可一键切换
SCENARIOS = [
    {
        "id": "lidar_overheat",
        "label": "激光雷达过热：点云缺失 + 温度高 + 城市NOA",
        "facts": {"感知现象": "点云缺失", "传感器温度": "高", "自动驾驶功能": "城市NOA"},
    },
    {
        "id": "camera_rain",
        "label": "摄像头雨雪遮挡：图像模糊 + 雨天 + 高速NOA",
        "facts": {"感知现象": "图像模糊", "天气": "雨天", "自动驾驶功能": "高速NOA"},
    },
    {
        "id": "fusion_fault",
        "label": "融合算法异常：目标漏检 + 摄像头/激光雷达正常 + 融合模块异常",
        "facts": {"感知现象": "目标漏检", "摄像头": "正常", "激光雷达": "正常", "融合模块": "异常"},
    },
]


def diagnose(facts: Dict[str, str]) -> Dict:
    """规则诊断 → 图谱依赖查询 → 风险规则，返回可解释结果。"""
    t0 = time.perf_counter()
    engine = build_rule_engine()
    enriched, derived = engine.forward_chain(facts)

    fault = enriched.get("故障")
    entity = SENSOR_MAP.get(fault)  # type: ignore[arg-type]
    modules: List[str] = []
    functions: List[str] = []
    layers: Dict[int, List[str]] = {}
    if entity:
        modules, functions, layers = query_fault_effects(entity)

    return {
        "input_facts": facts,
        "enriched_facts": enriched,
        "rule_trace": [
            {"rule": name, "key": key, "value": value} for name, key, value in derived
        ],
        "fault": fault,
        "fault_level": enriched.get("故障等级"),
        "advice": enriched.get("建议"),
        "fault_entity": entity,
        "affected_modules": modules,
        "affected_functions": functions,
        "dependency_layers": layers,
        "risk": enriched.get("风险"),
        "risk_level": enriched.get("风险等级"),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 3),
        "rules": [
            {
                "id": r["name"],
                "conditions": r["conditions"],
                "conclusion": r["conclusion"],
            }
            for r in engine.rules
        ],
        "graph": {
            "nodes": [
                {"id": node, "type": NODE_TYPES.get(node, "未知")}
                for node in sorted(NODE_TYPES)
            ],
            "edges": [
                {"source": head, "relation": relation, "target": tail}
                for head, relation, tail in TRIPLES
            ],
        },
    }
