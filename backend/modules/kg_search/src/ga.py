# -*- coding: utf-8 -*-
"""遗传算法优化启发函数权重。"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from heuristic import HANDCRAFTED_WEIGHTS
from kg import KnowledgeGraph
from search.astar import astar
from state import Question

ROOT = Path(__file__).resolve().parent.parent
EXP = ROOT / "experiments"

MAX_EXPANSIONS = 3000


def evaluate_weights(weights: np.ndarray, questions: List[Question],
                     kg: KnowledgeGraph, max_expansions: int = MAX_EXPANSIONS) -> Dict:
    results = [astar(q, kg, weights, max_expansions=max_expansions) for q in questions]
    n = len(results)
    success = sum(1 for r in results if r.success) / n
    avg_expanded = sum(r.expanded for r in results) / n
    avg_red = sum(r.redundant_ratio for r in results) / n
    avg_steps = sum((r.steps if r.success else q.hops) for r, q in zip(results, questions)) / n
    # 扩展节点数用固定的参考规模 120 归一化，避免除以 3000 后区分度太小；
    # 成功率仍是第一位，但在全部成功时搜索成本会主导选择压力。
    exp_score = max(0.0, 1.0 - avg_expanded / 120.0)
    fitness = 0.60 * success + 0.35 * exp_score + 0.05 * max(0.0, 1.0 - avg_red)
    return {"fitness": fitness, "success": success, "avg_expanded": avg_expanded,
            "avg_redundant": avg_red, "avg_steps": avg_steps,
            "results": results}


def _normalize(w: np.ndarray) -> np.ndarray:
    w = np.clip(np.asarray(w, dtype=float), 0.0, None)
    if w.sum() <= 1e-12:
        w = np.ones_like(w)
    return w / w.sum()


def _tournament(pop, fitness, rng, k=3):
    idx = rng.sample(range(len(pop)), k)
    return pop[max(idx, key=lambda i: fitness[i])]


@dataclass
class GAHistory:
    best: List[float] = field(default_factory=list)
    mean: List[float] = field(default_factory=list)
    success: List[float] = field(default_factory=list)
    expanded: List[float] = field(default_factory=list)
    best_weights: List[float] = field(default_factory=list)


def run_ga(questions: List[Question], kg: KnowledgeGraph,
           population_size: int = 24, generations: int = 18,
           seed: int = 2024, verbose: bool = True,
           include_peaks: bool = True) -> Tuple[np.ndarray, GAHistory]:
    rng = random.Random(seed)
    n_genes = len(HANDCRAFTED_WEIGHTS)
    # 初始种群同时包含：手工权重、单特征“尖峰”个体、手工权重扰动、随机个体。
    # 尖峰个体让 GA 能探索“少而精”的启发式，而不必从稠密权重慢慢逼近 0。
    pop = [HANDCRAFTED_WEIGHTS.copy()]
    if include_peaks:
        for i in range(n_genes):
            w = np.zeros(n_genes)
            w[i] = 1.0
            pop.append(w)
    while len(pop) < population_size:
        if len(pop) < population_size // 2:
            w = HANDCRAFTED_WEIGHTS + np.array([rng.gauss(0, 0.10) for _ in range(n_genes)])
        else:
            w = np.array([rng.random() ** 3 for _ in range(n_genes)])
        pop.append(_normalize(w))

    history = GAHistory()
    best_w = HANDCRAFTED_WEIGHTS.copy()
    best_f = -1.0

    for gen in range(generations):
        evals = [evaluate_weights(w, questions, kg) for w in pop]
        fits = [e["fitness"] for e in evals]
        order = sorted(range(len(pop)), key=lambda i: fits[i], reverse=True)
        if fits[order[0]] > best_f:
            best_f = fits[order[0]]
            best_w = pop[order[0]].copy()
        history.best.append(round(best_f, 4))
        history.mean.append(round(float(np.mean(fits)), 4))
        history.success.append(round(evals[order[0]]["success"], 4))
        history.expanded.append(round(evals[order[0]]["avg_expanded"], 2))
        if verbose:
            print("GA gen %02d best=%.4f mean=%.4f success=%.3f exp=%.1f" %
                  (gen + 1, best_f, np.mean(fits), evals[order[0]]["success"],
                   evals[order[0]]["avg_expanded"]), flush=True)

        new_pop = [pop[i].copy() for i in order[:2]]  # elitism
        while len(new_pop) < population_size:
            p1 = _tournament(pop, fits, rng)
            p2 = _tournament(pop, fits, rng)
            alpha = rng.random()
            child = alpha * p1 + (1 - alpha) * p2
            if rng.random() < 0.35:
                child = child + np.array([rng.gauss(0, 0.06) for _ in range(n_genes)])
            if rng.random() < 0.20:
                child[rng.randrange(n_genes)] = 0.0
            if rng.random() < 0.08:
                child[rng.randrange(n_genes)] = rng.random()
            new_pop.append(_normalize(child))
        pop = new_pop

    history.best_weights = [round(float(x), 5) for x in _normalize(best_w)]
    return _normalize(best_w), history


def main():
    from state import Question
    qs = Question.load_all()
    val = [q for q in qs if q.split == "val"]
    kg = KnowledgeGraph.load()
    w, hist = run_ga(val, kg)
    EXP.mkdir(exist_ok=True)
    (EXP / "ga_result.json").write_text(json.dumps({
        "weights": [float(x) for x in w],
        "history": hist.__dict__,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("best weights:", [round(float(x), 4) for x in w])


if __name__ == "__main__":
    main()
