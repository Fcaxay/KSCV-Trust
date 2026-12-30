# -*- coding: utf-8 -*-
"""统一实验入口：搜索内核、GA、LLM、分类器、专家系统与混合架构对比。"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from classifier import train_classifier  # noqa: E402
from ga import run_ga  # noqa: E402
from heuristic import HANDCRAFTED_WEIGHTS, describe_weights  # noqa: E402
from hybrid import run_hybrid  # noqa: E402
from kg import KnowledgeGraph  # noqa: E402
from search.astar import astar  # noqa: E402
from search.bfs import bfs  # noqa: E402
from search.mcts import mcts  # noqa: E402
from state import Question  # noqa: E402

EXP = ROOT / "experiments"
MAX_EXP = 3000


def _fill(r, kg):
    if r.success and r.answer:
        r.answer_name = kg.name(r.answer)
    return r


def aggregate(results, questions) -> Dict:
    by_id = {q.id: q for q in questions}
    n = len(results)
    correct = sum(1 for r in results if r.success and r.answer == by_id[r.qid].answer)
    expanded = sum(r.expanded for r in results)
    generated = sum(r.generated for r in results)
    steps = sum((r.steps if r.success else by_id[r.qid].hops) for r in results)
    red = sum(r.redundant_ratio for r in results)
    times = sum(r.time_ms for r in results)
    return {
        "n": n,
        "accuracy": correct / n,
        "avg_expanded": expanded / n,
        "avg_generated": generated / n,
        "avg_steps": steps / n,
        "avg_redundant": red / n,
        "avg_time_ms": times / n,
        "failures": [r.qid for r in results if not (r.success and r.answer == by_id[r.qid].answer)],
    }


def per_level(results, questions) -> Dict:
    by_id = {q.id: q for q in questions}
    out = {}
    for level in (2, 3, 4):
        rs = [r for r in results if by_id[r.qid].level == level]
        if rs:
            out[str(level)] = aggregate(rs, questions)
    return out


def run_all_configs(kg: KnowledgeGraph, test_qs: List[Question],
                    ga_weights, clf) -> Dict:
    configs = {}

    def add(name, fn, kind):
        t0 = time.perf_counter()
        results = [_fill(fn(q), kg) for q in test_qs]
        configs[name] = {
            "kind": kind,
            "results": results,
            "aggregate": aggregate(results, test_qs),
            "per_level": per_level(results, test_qs),
            "elapsed_s": round(time.perf_counter() - t0, 3),
        }

    add("BFS", lambda q: bfs(q, kg, max_expansions=MAX_EXP), "blind")
    add("A*_hand", lambda q: astar(q, kg, HANDCRAFTED_WEIGHTS, max_expansions=MAX_EXP), "heuristic")
    add("A*_GA", lambda q: astar(q, kg, ga_weights, max_expansions=MAX_EXP), "heuristic")
    add("MCTS", lambda q: mcts(q, kg, ga_weights, iterations=300, seed=42,
                               heuristic_rollout=False), "sample")
    add("A*_LLM", lambda q: run_hybrid(q, kg, ga_weights, clf, "astar_llm",
                                       hallucination=0.0, seed=7,
                                       max_expansions=MAX_EXP), "llm")
    add("A*_Expert", lambda q: run_hybrid(q, kg, ga_weights, clf, "astar_expert",
                                          hallucination=0.0, seed=7,
                                          max_expansions=MAX_EXP), "expert")
    add("Hybrid", lambda q: run_hybrid(q, kg, ga_weights, clf, "hybrid",
                                       hallucination=0.0, seed=7,
                                       max_expansions=MAX_EXP), "hybrid")
    add("Hybrid_halluc05", lambda q: run_hybrid(q, kg, ga_weights, clf, "hybrid_halluc",
                                                hallucination=0.05, seed=7,
                                                max_expansions=MAX_EXP), "hybrid")

    # 汇总 LLM 调用统计
    for name, c in configs.items():
        llm_calls = rejects = false_reject = false_accept = 0
        for r in c["results"]:
            st = (r.extra or {}).get("llm", {}).get("stats", {})
            llm_calls += st.get("calls", 0)
            rejects += st.get("rejects", 0)
            false_reject += st.get("false_reject", 0)
            false_accept += st.get("false_accept", 0)
        c["llm_stats"] = {"calls": llm_calls, "rejects": rejects,
                          "false_reject": false_reject,
                          "false_accept": false_accept}
    return configs


def hallucination_sweep(kg, test_qs, ga_weights, clf) -> List[Dict]:
    out = []
    for rate in (0.02, 0.05, 0.08, 0.10, 0.15):
        rs = [_fill(run_hybrid(q, kg, ga_weights, clf, "hybrid_halluc",
                               hallucination=rate, seed=7,
                               max_expansions=MAX_EXP), kg) for q in test_qs]
        agg = aggregate(rs, test_qs)
        out.append({"rate": rate, "accuracy": agg["accuracy"],
                    "avg_expanded": agg["avg_expanded"],
                    "avg_redundant": agg["avg_redundant"],
                    "false_reject": sum((r.extra or {}).get("llm", {}).get("stats", {}).get("false_reject", 0) for r in rs)})
    return out


def sample_traces(kg, qs, ga_weights, clf) -> Dict:
    by_id = {q.id: q for q in qs}
    out = {}
    for qid in ("q02", "q29"):
        q = by_id[qid]
        traces = {}
        for name, r in [
            ("BFS", bfs(q, kg, max_expansions=MAX_EXP, keep_trace=True)),
            ("A*_hand", astar(q, kg, HANDCRAFTED_WEIGHTS, max_expansions=MAX_EXP,
                              keep_trace=True)),
            ("Hybrid", run_hybrid(q, kg, ga_weights, clf, "hybrid",
                                  hallucination=0.0, max_expansions=MAX_EXP,
                                  keep_trace=True)),
        ]:
            d = r.to_dict(include_trace=True)
            d["explanation"] = ""
            traces[name] = d
        out[qid] = {"question": q.__dict__, "traces": traces}
    return out


def main():
    EXP.mkdir(exist_ok=True)
    kg = KnowledgeGraph.load()
    qs = Question.load_all()
    train = [q for q in qs if q.split == "train"]
    val = [q for q in qs if q.split == "val"]
    test = [q for q in qs if q.split == "test"]

    print("训练路径分类器 ...", flush=True)
    clf = train_classifier(train, val, kg)
    print("classifier:", clf.metrics.to_dict(), flush=True)

    print("遗传算法优化 h(n) ...", flush=True)
    ga_weights, ga_hist = run_ga(val, kg, population_size=24, generations=30,
                                 verbose=True, include_peaks=False)
    print("GA weights:", np.round(ga_weights, 4), flush=True)

    print("运行测试集对比实验 ...", flush=True)
    configs = run_all_configs(kg, test, ga_weights, clf)

    for name, c in configs.items():
        a = c["aggregate"]
        print("%-16s acc=%.3f exp=%6.2f steps=%.2f red=%.3f time=%.1fms" % (
            name, a["accuracy"], a["avg_expanded"], a["avg_steps"],
            a["avg_redundant"], a["avg_time_ms"]), flush=True)

    traces = sample_traces(kg, qs, ga_weights, clf)

    payload = {
        "dataset": kg.stats(),
        "splits": {s: len([q for q in qs if q.split == s]) for s in ("train", "val", "test")},
        "levels": {str(k): len([q for q in qs if q.level == k]) for k in (2, 3, 4)},
        "ga": {"weights": [float(x) for x in ga_weights],
               "weight_description": describe_weights(ga_weights),
               "history": ga_hist.__dict__,
               "val_hand": None},
        "classifier": clf.metrics.to_dict(),
        "configs": {
            k: {"kind": v["kind"], "aggregate": v["aggregate"],
                "per_level": v["per_level"], "llm_stats": v["llm_stats"],
                "elapsed_s": v["elapsed_s"],
                "questions": [r.to_dict(include_trace=False) for r in v["results"]]}
            for k, v in configs.items()
        },
        "sample_traces": traces,
        "hallucination_sweep": hallucination_sweep(kg, test, ga_weights, clf),
    }

    # 手工启发式在验证集上的对照
    from ga import evaluate_weights
    payload["ga"]["val_hand"] = {
        "fitness": evaluate_weights(HANDCRAFTED_WEIGHTS, val, kg)["fitness"],
        "avg_expanded": evaluate_weights(HANDCRAFTED_WEIGHTS, val, kg)["avg_expanded"],
    }
    payload["ga"]["val_ga"] = {
        "fitness": evaluate_weights(ga_weights, val, kg)["fitness"],
        "avg_expanded": evaluate_weights(ga_weights, val, kg)["avg_expanded"],
    }

    (EXP / "results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                                      encoding="utf-8")
    # 额外的 CSV，方便画图/检查
    lines = ["config,qid,level,success,correct,expanded,generated,steps,redundant_ratio,time_ms"]
    by_id = {q.id: q for q in qs}
    for name, c in configs.items():
        for r in c["results"]:
            lines.append(",".join(map(str, [
                name, r.qid, by_id[r.qid].level, int(r.success),
                int(r.success and r.answer == by_id[r.qid].answer),
                r.expanded, r.generated, r.steps, round(r.redundant_ratio, 4),
                round(r.time_ms, 2)])))
    (EXP / "per_question.csv").write_text("\n".join(lines), encoding="utf-8")
    print("saved:", EXP / "results.json", flush=True)


if __name__ == "__main__":
    main()
