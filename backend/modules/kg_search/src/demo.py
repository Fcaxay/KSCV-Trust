# -*- coding: utf-8 -*-
"""课堂现场演示 CLI：单题搜索 / 多算法对比 / 解释生成。"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from classifier import PathClassifier  # noqa: E402
from heuristic import HANDCRAFTED_WEIGHTS  # noqa: E402
from hybrid import run_hybrid  # noqa: E402
from kg import KnowledgeGraph  # noqa: E402
from llm_assist import LLMAdvisor  # noqa: E402
from search.astar import astar  # noqa: E402
from search.bfs import bfs  # noqa: E402
from search.mcts import mcts  # noqa: E402
from state import Question, relation_text  # noqa: E402


def run_one(algo, q, kg, clf, ga_weights):
    if algo == "bfs":
        return bfs(q, kg, max_expansions=3000)
    if algo == "astar_hand":
        return astar(q, kg, HANDCRAFTED_WEIGHTS, max_expansions=3000)
    if algo == "astar_ga":
        return astar(q, kg, ga_weights, max_expansions=3000)
    if algo == "mcts":
        return mcts(q, kg, ga_weights, iterations=300, seed=42,
                    heuristic_rollout=False)
    if algo == "llm":
        return run_hybrid(q, kg, ga_weights, clf, "astar_llm", hallucination=0.0)
    if algo == "expert":
        return run_hybrid(q, kg, ga_weights, clf, "astar_expert")
    if algo == "hybrid":
        return run_hybrid(q, kg, ga_weights, clf, "hybrid", hallucination=0.0)
    raise ValueError(algo)


def print_result(name, q, kg, r):
    print("-" * 78)
    print("%-12s success=%s  expanded=%d  generated=%d  time=%.2fms" % (
        name, "YES" if r.success else "NO", r.expanded, r.generated, r.time_ms))
    if r.success:
        chain = " → ".join(kg.name(x) for x in r.path)
        rels = " / ".join(relation_text(x) for x in r.relations)
        print("  answer :", kg.name(r.answer))
        print("  path   :", chain)
        print("  rels   :", rels)
        print("  steps  :", r.steps, " redundant:", round(r.redundant_ratio, 3))
    extra = r.extra or {}
    if extra.get("llm"):
        st = extra["llm"]["stats"]
        print("  LLM    : calls=%d rejects=%d false_reject=%d false_accept=%d" % (
            st["calls"], st["rejects"], st["false_reject"], st["false_accept"]))
    if extra.get("classifier_calls"):
        print("  CLF    : calls=%d" % extra["classifier_calls"])


def main():
    ap = argparse.ArgumentParser(description="AI 学术图谱多跳问答现场演示")
    ap.add_argument("--q", default="q29", help="题目 ID，例如 q02 / q29")
    ap.add_argument("--algo", default="hybrid",
                    choices=["bfs", "astar_hand", "astar_ga", "mcts",
                             "llm", "expert", "hybrid"])
    ap.add_argument("--compare", action="store_true",
                    help="对同一题依次运行 BFS / A* 手工 / A* GA / 混合")
    ap.add_argument("--explain", action="store_true", help="输出自然语言解释")
    args = ap.parse_args()

    kg = KnowledgeGraph.load()
    qs = {q.id: q for q in Question.load_all()}
    if args.q not in qs:
        print("未知题目，可选：", ", ".join(sorted(qs)))
        return
    q = qs[args.q]
    clf = PathClassifier.load(ROOT / "experiments" / "classifier.json")
    import json
    results_path = ROOT / "experiments" / "results.json"
    if results_path.exists():
        payload = json.loads(results_path.read_text(encoding="utf-8"))
        ga_weights = payload["ga"]["weights"]
    else:
        ga_weights = HANDCRAFTED_WEIGHTS

    print("=" * 78)
    print("题目 %s（%d 跳，%s）：%s" % (q.id, q.hops, q.split, q.text))
    print("起点：%s   答案类型：%s" % (kg.name(q.start), q.answer_type))
    print("=" * 78)

    if args.compare:
        for name, algo in [("BFS", "bfs"), ("A* 手工", "astar_hand"),
                           ("A* GA", "astar_ga"), ("混合", "hybrid")]:
            print_result(name, q, kg, run_one(algo, q, kg, clf, ga_weights))
    else:
        r = run_one(args.algo, q, kg, clf, ga_weights)
        print_result(args.algo, q, kg, r)
        if args.explain and r.success:
            print("\n解释：")
            print(LLMAdvisor().explain(q, r.path, r.relations, kg))


if __name__ == "__main__":
    main()
