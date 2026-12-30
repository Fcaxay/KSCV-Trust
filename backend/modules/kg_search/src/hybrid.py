# -*- coding: utf-8 -*-
"""规则专家系统 + 学习评估器 + 启发搜索的混合架构。"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from classifier import PathClassifier
from expert import RuleExpert
from heuristic import heuristic
from kg import KnowledgeGraph
from llm_assist import LLMAdvisor
from search.astar import astar_scored
from search.core import SearchResult
from state import Question


def run_hybrid(q: Question, kg: KnowledgeGraph, weights: np.ndarray,
               clf: PathClassifier, config: str = "hybrid",
               hallucination: float = 0.0, seed: int = 7,
               max_expansions: int = 6000,
               keep_trace: bool = False) -> SearchResult:
    use_llm = config in ("astar_llm", "hybrid", "hybrid_halluc")
    use_expert = config in ("astar_expert", "hybrid", "hybrid_halluc")
    use_clf = config in ("hybrid", "hybrid_halluc")
    # 专家模块只做类型/约束/环/引用链等硬约束，关系计划交给 LLM 与启发式，
    # 这样消融实验才能观察到 LLM 的独立贡献。
    expert = RuleExpert(strict_relation=False)
    llm = LLMAdvisor(hallucination=hallucination, seed=seed)

    def priority_fn(parent, child, g, h, action, stats):
        rel, target = action
        # 1) 专家规则
        clf_score: Optional[float] = None
        if use_clf:
            clf_score = clf.score(child, q, kg)
            stats["classifier_calls"] += 1
        if use_expert:
            rd = expert.check(q, parent, rel, target, kg, clf_score)
            if not rd.allowed:
                stats["rule_reject"] += 1
                return None, 0.0
            rule_penalty = rd.penalty
            if rule_penalty > 0:
                stats["rule_penalty"] += 1
        else:
            rule_penalty = 0.0

        # 2) LLM 动作合法性校验
        llm_penalty = 0.0
        if use_llm:
            verdict = llm.validate_action(q, parent, rel, target, kg)
            if not verdict.legal:
                stats["llm_reject"] += 1
                return None, 0.0
            llm_penalty = 0.25 * (1.0 - verdict.confidence)

        base = g + h
        if use_clf:
            # 分类器置信度越高，越优先；低价值分支加惩罚
            base += 1.0 * (1.0 - clf_score) * max(1, q.hops - child.depth)
        if use_llm:
            ls = llm.score_path(q, child, kg)
            base += 0.30 * (1.0 - ls)
        return base + 1.2 * rule_penalty + llm_penalty, rule_penalty

    res = astar_scored(q, kg, weights, priority_fn,
                       max_expansions=max_expansions, keep_trace=keep_trace)
    res.algo = config
    res.extra.update({
        "llm": llm.to_dict(),
        "llm_calls": llm.stats.calls,
        "llm_rejects": llm.stats.rejects,
        "expert_rejects": expert.rejects,
        "expert_penalties": expert.penalties,
        "use_llm": use_llm, "use_expert": use_expert, "use_clf": use_clf,
    })
    return res
