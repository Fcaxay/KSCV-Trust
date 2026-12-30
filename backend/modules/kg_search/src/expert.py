# -*- coding: utf-8 -*-
"""轻量专家规则：约束高风险推理分支。

规则不是“替模型答题”，而是把领域约束写成可审计的守卫条件：
R1 环检测；R2 实体类型约束；R3 年份/机构/获奖约束；
R4 引用链长度上限；R5 枢纽节点抑制；R6 低价值分支降权。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from kg import KnowledgeGraph
from state import Question, State, constraints_ok


@dataclass
class RuleDecision:
    allowed: bool
    penalty: float
    reason: str


class RuleExpert:
    def __init__(self, strict_relation: bool = False, degree_cap: int = 36,
                 low_value_threshold: float = 0.12):
        self.strict_relation = strict_relation
        self.degree_cap = degree_cap
        self.low_value_threshold = low_value_threshold
        self.rejects = 0
        self.penalties = 0

    def check(self, q: Question, state: State, rel: str, target: str,
              kg: KnowledgeGraph, clf_score: Optional[float] = None) -> RuleDecision:
        d = state.depth
        if d >= q.hops:
            self.rejects += 1
            return RuleDecision(False, 0.0, "超过最大跳数")
        if target in state.path:
            self.rejects += 1
            return RuleDecision(False, 0.0, "成环")
        if kg.type(target) != q.chain_types[d]:
            # 类型偏离不直接判死，而是作为高风险分支降权；这样专家系统与
            # LLM 的“动作合法性校验”形成可比较的分工。
            self.penalties += 1
            return RuleDecision(True, 0.30, "实体类型偏离子问题")
        if not constraints_ok(kg.entities[target], q.constraints, d + 1):
            self.rejects += 1
            return RuleDecision(False, 0.0, "违反硬约束")
        if self.strict_relation and rel != q.chain[d]:
            self.rejects += 1
            return RuleDecision(False, 0.0, "关系不符合问题计划")
        # 引用链最多走一次，避免在论文引用网络中无限扩散
        if rel == "cites" and state.relations.count("cites") >= 1:
            self.rejects += 1
            return RuleDecision(False, 0.0, "引用链长度超过 1")

        penalty = 0.0
        reasons = []
        if kg.degree(target) > self.degree_cap and d >= 2:
            penalty += 0.18
            reasons.append("枢纽节点扩散风险")
        if clf_score is not None and clf_score < self.low_value_threshold and d >= 2:
            penalty += 0.35
            reasons.append("分类器判定为低价值分支")
        if rel == "won_award" and "won_award" not in q.chain:
            penalty += 0.10
            reasons.append("非计划内的获奖边")
        if penalty > 0:
            self.penalties += 1
        return RuleDecision(True, penalty, "；".join(reasons) if reasons else "通过")
