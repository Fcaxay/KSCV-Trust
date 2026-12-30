# -*- coding: utf-8 -*-
"""多跳问答的状态空间建模：状态、动作、转移、终止条件。"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from kg import KnowledgeGraph

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

Action = Tuple[str, str]  # (relation label, target entity)


@dataclass(frozen=True)
class State:
    entity: str
    relations: Tuple[str, ...] = ()
    path: Tuple[str, ...] = ()

    @property
    def depth(self) -> int:
        return len(self.relations)

    def key(self):
        # 同一实体、同一关系前缀的未来扩展等价；路径本身用于环检测与解释。
        return (self.entity, self.relations)


@dataclass
class Question:
    id: str
    text: str
    level: int
    start: str
    hops: int
    chain: List[str]
    answer: str
    answer_name: str
    answer_type: str
    chain_types: List[str]
    constraints: List[Dict]
    topic_hint: List[str]
    gold_path: List[str]
    gold_relations: List[str]
    split: str

    @classmethod
    def load_all(cls) -> List["Question"]:
        with open(DATA / "questions.json", encoding="utf-8") as f:
            return [cls(**q) for q in json.load(f)]

    def expected_relation(self, depth: int) -> Optional[str]:
        return self.chain[depth] if depth < self.hops else None

    def expected_type(self, depth: int) -> Optional[str]:
        # 走完 depth 条边后应到达的实体类型
        if depth <= 0:
            return None
        return self.chain_types[depth - 1]


def constraints_ok(entity: Dict, constraints: List[Dict], depth: int) -> bool:
    for c in constraints:
        if c["depth"] != depth:
            continue
        attr, value = c["attr"], c["value"]
        if attr == "year" and entity.get("year") != value:
            return False
        if attr == "venue" and entity.get("venue") != value:
            return False
        if attr == "award_name" and value not in entity.get("award_names", []):
            return False
        if attr == "topic" and value not in entity.get("topics", []):
            return False
        if attr == "institution" and entity.get("institution") != value:
            return False
        if attr == "city" and entity.get("city") != value:
            return False
        if attr == "country" and entity.get("country") != value:
            return False
    return True


def partial_constraints_ok(state: State, q: Question, kg: KnowledgeGraph) -> bool:
    for depth, node in enumerate(state.path):
        if not constraints_ok(kg.entities[node], q.constraints, depth):
            return False
    return True


def is_goal(state: State, q: Question, kg: KnowledgeGraph) -> bool:
    if state.depth != q.hops:
        return False
    if tuple(q.chain) != state.relations:
        return False
    ent = kg.entities[state.entity]
    if ent["type"] != q.answer_type:
        return False
    return partial_constraints_ok(state, q, kg)


def actions(state: State, q: Question, kg: KnowledgeGraph) -> List[Action]:
    """动作 = 沿任意一条出边/入边走到相邻实体。

    关系是否与问题计划一致由启发函数、LLM 校验器或专家规则判断；
    基础搜索内核不预设动作一定合法，从而保留“盲目搜索”的对照意义。
    """
    if state.depth >= q.hops:
        return []
    out: List[Action] = []
    for rel, nxt in kg.adj.get(state.entity, []):
        if nxt in state.path:
            continue
        child = State(nxt, state.relations + (rel,), state.path + (nxt,))
        if not partial_constraints_ok(child, q, kg):
            continue
        out.append((rel, nxt))
    return out


def child_state(state: State, action: Action) -> State:
    rel, nxt = action
    return State(nxt, state.relations + (rel,), state.path + (nxt,))


def can_reach_goal(state: State, q: Question, kg: KnowledgeGraph,
                   memo: Optional[Dict] = None) -> bool:
    """仅沿问题关系链判断从当前状态能否到达终止状态（用于离线打标签）。"""
    if memo is None:
        memo = {}
    if state.key() in memo:
        return memo[state.key()]
    if state.depth == q.hops:
        res = is_goal(state, q, kg)
        memo[state.key()] = res
        return res
    expected = q.chain[state.depth]
    res = False
    for rel, nxt in kg.adj.get(state.entity, []):
        if rel != expected or nxt in state.path:
            continue
        child = State(nxt, state.relations + (rel,), state.path + (nxt,))
        if not partial_constraints_ok(child, q, kg):
            continue
        if can_reach_goal(child, q, kg, memo):
            res = True
            break
    memo[state.key()] = res
    return res


def relation_text(rel: str) -> str:
    from kg_data import RELATION_NAMES
    rev = rel.endswith("^")
    base = rel[:-1] if rev else rel
    name = RELATION_NAMES.get(base, base)
    return ("反向" + name) if rev else name
