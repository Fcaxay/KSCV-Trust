# -*- coding: utf-8 -*-
"""启发函数 h(n) 及其可解释特征。

h(n) = (剩余跳数) × (1 - 0.85 × quality(n))
quality(n) = Σ w_i f_i(n)，w 由手工设定或遗传算法优化。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np

from kg import KnowledgeGraph
from state import Question, State, constraints_ok

FEATURE_NAMES = [
    "关系前缀匹配", "下一关系匹配", "实体类型匹配",
    "主题语义相似", "约束满足比例", "枢纽度先验", "已完成进度",
]

HANDCRAFTED_WEIGHTS = np.array([0.36, 0.20, 0.14, 0.10, 0.12, 0.02, 0.06])


def prefix_match(state: State, q: Question) -> float:
    n = 0
    for a, b in zip(state.relations, q.chain):
        if a != b:
            break
        n += 1
    return n / max(1, q.hops)


def feature_vector(state: State, q: Question, kg: KnowledgeGraph) -> np.ndarray:
    d = state.depth
    pm = prefix_match(state, q)
    rel_match = 1.0 if d == 0 else (1.0 if state.relations[-1] == q.chain[d - 1] else 0.0)
    type_match = 1.0 if d == 0 else (1.0 if kg.type(state.entity) == q.chain_types[d - 1] else 0.0)
    topic = kg.topic_overlap(state.entity, q.topic_hint)

    active = [c for c in q.constraints if c["depth"] <= d]
    if not active:
        constraint = 1.0
    else:
        ok = sum(1 for c in active if constraints_ok(kg.entities[state.entity], [c], d))
        constraint = ok / len(active)

    degree = kg.degree_prior(state.entity)
    progress = d / max(1, q.hops)
    return np.array([pm, rel_match, type_match, topic, constraint, degree, progress],
                    dtype=float)


def quality(state: State, q: Question, kg: KnowledgeGraph, weights: np.ndarray) -> float:
    w = np.asarray(weights, dtype=float)
    w = w / max(1e-9, w.sum())
    return float(np.clip(np.dot(w, feature_vector(state, q, kg)), 0.0, 1.0))


def heuristic(state: State, q: Question, kg: KnowledgeGraph, weights: np.ndarray) -> float:
    remaining = q.hops - state.depth
    if remaining <= 0:
        return 0.0
    ql = quality(state, q, kg, weights)
    return float(max(0.0, remaining * (1.0 - 0.85 * ql)))


@dataclass
class ScoredState:
    state: State
    g: float
    h: float
    f: float
    feature: np.ndarray
    quality: float


def score(state: State, q: Question, kg: KnowledgeGraph, weights: np.ndarray) -> ScoredState:
    ql = quality(state, q, kg, weights)
    h = max(0.0, (q.hops - state.depth) * (1.0 - 0.85 * ql))
    g = float(state.depth)
    return ScoredState(state, g, h, g + h, feature_vector(state, q, kg), ql)


def describe_weights(weights) -> List[Dict]:
    w = np.asarray(weights, dtype=float)
    w = w / max(1e-9, w.sum())
    return [{"feature": n, "weight": round(float(x), 4)}
            for n, x in zip(FEATURE_NAMES, w)]
