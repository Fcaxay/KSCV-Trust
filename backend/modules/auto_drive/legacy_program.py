

import time
from collections import deque
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib import font_manager


# ============ 中文字体设置 ============
def setup_chinese_font():
    candidates = [
        "SimHei", "Microsoft YaHei", "PingFang SC",
        "Heiti SC", "WenQuanYi Micro Hei", "Noto Sans CJK SC",
        "Source Han Sans CN", "Arial Unicode MS"
    ]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name]
            plt.rcParams["axes.unicode_minus"] = False
            print(f"[字体] 使用中文字体: {name}")
            return
    print("[字体] 未找到常见中文字体，图中中文可能显示为方块")
    plt.rcParams["axes.unicode_minus"] = False


setup_chinese_font()


# ============ 产生式规则引擎 ============
class RuleEngine:
    def __init__(self):
        self.rules = []

    def add_rule(self, conditions, conclusion, name=None):
        if name is None:
            name = f"R{len(self.rules) + 1}"
        self.rules.append({"name": name, "conditions": conditions, "conclusion": conclusion})

    def forward_chain(self, facts, max_iter=10):
        facts = dict(facts)
        derived = []
        for _ in range(max_iter):
            new = False
            for rule in self.rules:
                if all(facts.get(k) == v for k, v in rule["conditions"].items()):
                    for k, v in rule["conclusion"].items():
                        if facts.get(k) != v:
                            facts[k] = v
                            derived.append((rule["name"], k, v))
                            new = True
            if not new:
                break
        return facts, derived


# ============ 知识图谱构建 ============
def add_triple(G, h, r, t):
    G.add_edge(h, t, relation=r)


def build_graph():
    G = nx.MultiDiGraph()
    triples = [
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
    for h, r, t in triples:
        add_triple(G, h, r, t)
    return G


# ============ 可视化：只弹出一张图（已缩小） ============
RELATION_COLOR = {
    "采集": "#1f77b4",
    "提供": "#17becf",
    "依赖": "#d62728",
    "故障现象": "#ff7f0e",
    "处理": "#2ca02c",
}

NODE_TYPE_COLOR = {
    "传感器": "#8ecae6",
    "模块": "#ffb703",
    "功能": "#fb8500",
    "故障": "#ef476f",
    "措施": "#06d6a0",
    "未知": "#cccccc",
}


def classify_node(node):
    sensors = {"摄像头", "激光雷达", "毫米波雷达", "GPS", "IMU", "图像", "点云", "雷达目标", "定位", "姿态"}
    modules = {"目标检测", "车道线检测", "障碍物跟踪", "多传感器融合", "定位模块"}
    functions = {"AEB", "ACC", "车道保持", "高速NOA", "城市NOA"}
    faults = {
        "图像模糊", "点云缺失", "雷达误检", "定位漂移",
        "时间戳不同步", "目标漏检",
        "摄像头镜头污渍/雨雪遮挡", "激光雷达过热保护",
        "时间同步异常", "毫米波雷达多径干扰",
        "融合算法异常", "GPS信号遮挡"
    }
    measures = {"清洁镜头", "散热", "时间同步校准", "滤波融合", "模型回滚", "惯导切换"}

    if node in sensors:
        return "传感器"
    if node in modules:
        return "模块"
    if node in functions:
        return "功能"
    if node in faults:
        return "故障"
    if node in measures:
        return "措施"
    return "未知"


def show_graph(G):
    # 尺寸缩小为原来的二分之一（面积缩小为四分之一）
    plt.figure(figsize=(7.5, 5.5))

    # 调整布局参数，让节点稍微分散一点
    pos = nx.spring_layout(G, seed=42, k=0.6)

    # 调小节点尺寸
    node_colors = [NODE_TYPE_COLOR[classify_node(n)] for n in G.nodes()]
    nx.draw_networkx_nodes(G, pos, node_color=node_colors,
                           node_size=600, alpha=0.95,
                           edgecolors="black", linewidths=0.4)

    # 按关系类型画边，线变细、箭头变小
    for rel, color in RELATION_COLOR.items():
        edges = [(u, v) for u, v, d in G.edges(data=True) if d.get("relation") == rel]
        if not edges:
            continue
        nx.draw_networkx_edges(
            G, pos, edgelist=edges,
            edge_color=color, width=1.0,
            arrows=True, arrowsize=10,
            connectionstyle="arc3,rad=0.08"
        )

    # 边标签字体调小
    edge_labels = {(u, v): d.get("relation", "") for u, v, d in G.edges(data=True)}
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels,
                                 font_size=5, font_color="#333333", rotate=False)

    # 节点标签字体调小
    nx.draw_networkx_labels(G, pos, font_size=7)

    # 图例字体调小
    legend_rel = [
        plt.Line2D([0], [0], color=c, lw=2, label=f"关系: {r}")
        for r, c in RELATION_COLOR.items()
    ]
    legend_node = [
        plt.Line2D([0], [0], marker="o", color="w",
                   markerfacecolor=c, markersize=8, label=f"节点: {t}")
        for t, c in NODE_TYPE_COLOR.items() if t != "未知"
    ]
    l1 = plt.legend(handles=legend_rel, loc="upper left",
                    fontsize=7, title="关系类型", framealpha=0.9)
    plt.gca().add_artist(l1)
    plt.legend(handles=legend_node, loc="upper right",
               fontsize=7, title="节点类型", framealpha=0.9)

    plt.title("自动驾驶感知故障诊断知识图谱", fontsize=12)
    plt.axis("off")
    plt.tight_layout()
    plt.show()   # 运行后弹出窗口


# ============ 图谱查询 ============
def reverse_dependency_bfs(G, start, max_depth=6):
    visited = {start}
    q = deque([(start, 0)])
    layers = {0: [start]}
    while q:
        node, depth = q.popleft()
        if depth >= max_depth:
            continue
        for h, t, data in G.edges(data=True):
            if data.get("relation") == "依赖" and t == node and h not in visited:
                visited.add(h)
                q.append((h, depth + 1))
                layers.setdefault(depth + 1, []).append(h)
    return layers


def query_fault_effects(G, entity):
    layers = reverse_dependency_bfs(G, entity)
    modules, functions = [], []
    module_keywords = ["检测", "跟踪", "融合", "定位模块"]
    for depth, nodes in layers.items():
        if depth == 0:
            continue
        for n in nodes:
            if any(k in n for k in module_keywords):
                modules.append(n)
            else:
                functions.append(n)
    return modules, functions, layers


# ============ 规则库 ============
def build_rule_engine():
    engine = RuleEngine()
    engine.add_rule({"感知现象": "图像模糊", "天气": "雨天"},
                    {"故障": "摄像头镜头污渍/雨雪遮挡", "故障等级": "中",
                     "建议": "清洁镜头并切换雷达融合"}, "R1")
    engine.add_rule({"感知现象": "点云缺失", "传感器温度": "高"},
                    {"故障": "激光雷达过热保护", "故障等级": "高",
                     "建议": "降低采集频率并散热"}, "R2")
    engine.add_rule({"感知现象": "时间戳不同步", "模块": "多传感器融合"},
                    {"故障": "时间同步异常", "故障等级": "高",
                     "建议": "重启时间同步服务并校准"}, "R3")
    engine.add_rule({"感知现象": "定位漂移", "卫星信号": "弱"},
                    {"故障": "GPS信号遮挡", "故障等级": "中",
                     "建议": "切换惯导+视觉里程计"}, "R4")
    engine.add_rule({"感知现象": "雷达误检", "天气": "雨雾"},
                    {"故障": "毫米波雷达多径干扰", "故障等级": "中",
                     "建议": "滤波并融合视觉"}, "R5")
    engine.add_rule({"感知现象": "目标漏检", "摄像头": "正常",
                     "激光雷达": "正常", "融合模块": "异常"},
                    {"故障": "融合算法异常", "故障等级": "高",
                     "建议": "回滚融合模型并检查标定"}, "R6")
    engine.add_rule({"故障": "摄像头镜头污渍/雨雪遮挡", "自动驾驶功能": "高速NOA"},
                    {"风险": "车道保持降级", "风险等级": "中"}, "R7")
    engine.add_rule({"故障": "激光雷达过热保护", "自动驾驶功能": "城市NOA"},
                    {"风险": "紧急制动并退出自动驾驶", "风险等级": "高"}, "R8")
    return engine


# ============ 组合推理 ============
def diagnose(facts, G, engine):
    t0 = time.perf_counter()
    enriched, derived = engine.forward_chain(facts)

    fault = enriched.get("故障")
    sensor_map = {
        "摄像头镜头污渍/雨雪遮挡": "摄像头",
        "激光雷达过热保护": "激光雷达",
        "时间同步异常": "多传感器融合",
        "GPS信号遮挡": "GPS",
        "毫米波雷达多径干扰": "毫米波雷达",
        "融合算法异常": "多传感器融合",
    }
    entity = sensor_map.get(fault)
    modules, functions, layers = [], [], {}
    if entity:
        modules, functions, layers = query_fault_effects(G, entity)

    elapsed = (time.perf_counter() - t0) * 1000
    return {
        "输入事实": facts,
        "增强后事实": enriched,
        "触发规则": derived,
        "故障实体": entity,
        "影响感知模块": modules,
        "影响自动驾驶功能": functions,
        "依赖影响层次": layers,
        "耗时ms": round(elapsed, 3),
    }


# ============ 主程序 ============
if __name__ == "__main__":
    G = build_graph()
    engine = build_rule_engine()

    # 先跑一个诊断案例，结果打印到终端
    print("=" * 70)
    print("诊断案例：点云缺失 + 传感器温度高 + 城市NOA")
    result = diagnose(
        {"感知现象": "点云缺失", "传感器温度": "高", "自动驾驶功能": "城市NOA"},
        G, engine
    )
    for k, v in result.items():
        print(f"{k}: {v}")

    print("=" * 70)
    print("正在弹出知识图谱窗口...")
    show_graph(G)