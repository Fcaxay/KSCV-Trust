# -*- coding: utf-8 -*-
"""搜索内核公共结构。"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from kg import KnowledgeGraph
from state import Question, State


@dataclass
class TraceNode:
    id: int
    parent: Optional[int]
    state: State
    g: float
    h: float
    f: float
    order: int
    action: Optional[str]
    status: str = "expanded"  # expanded / goal / pruned / frontier


@dataclass
class SearchResult:
    qid: str
    algo: str
    success: bool
    answer: Optional[str]
    answer_name: Optional[str]
    path: List[str]
    relations: List[str]
    expanded: int
    generated: int
    duplicate: int
    frontier_peak: int
    time_ms: float
    truncated: bool = False
    trace: List[TraceNode] = field(default_factory=list)
    extra: Dict = field(default_factory=dict)

    @property
    def steps(self) -> int:
        return len(self.relations) if self.success else -1

    @property
    def redundant_ratio(self) -> float:
        if not self.success:
            return 1.0
        useful = len(self.path)
        # MCTS 可能通过 rollout 直接找到答案，路径节点数会大于树扩展节点数，
        # 此时以路径节点数为分母，避免出现负的冗余率。
        return max(0.0, 1.0 - useful / max(1, self.expanded, useful))

    def to_dict(self, include_trace: bool = False) -> Dict:
        d = {
            "qid": self.qid, "algo": self.algo, "success": self.success,
            "answer": self.answer, "answer_name": self.answer_name,
            "path": self.path, "relations": self.relations,
            "expanded": self.expanded, "generated": self.generated,
            "duplicate": self.duplicate, "frontier_peak": self.frontier_peak,
            "time_ms": round(self.time_ms, 3), "steps": self.steps,
            "redundant_ratio": round(self.redundant_ratio, 4),
            "truncated": self.truncated, "extra": self.extra,
        }
        if include_trace:
            d["trace"] = [
                {"id": t.id, "parent": t.parent, "entity": t.state.entity,
                 "name": t.state.path[-1], "relations": list(t.state.relations),
                 "depth": t.state.depth, "g": t.g, "h": t.h, "f": t.f,
                 "order": t.order, "action": t.action, "status": t.status}
                for t in self.trace
            ]
        return d


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *args):
        self.ms = self.elapsed()

    def elapsed(self) -> float:
        return (time.perf_counter() - self.t0) * 1000


def make_trace_node(node_id, parent, state, g, h, f, order, action, status="expanded"):
    return TraceNode(id=node_id, parent=parent, state=state, g=g, h=h, f=f,
                     order=order, action=action, status=status)


def result_from_goal(q: Question, state: State, algo: str, expanded: int,
                     generated: int, duplicate: int, peak: int, ms: float,
                     trace: List[TraceNode], truncated: bool = False,
                     extra: Optional[Dict] = None) -> SearchResult:
    return SearchResult(
        qid=q.id, algo=algo, success=True, answer=state.entity,
        answer_name="", path=list(state.path), relations=list(state.relations),
        expanded=expanded, generated=generated, duplicate=duplicate,
        frontier_peak=peak, time_ms=ms, trace=trace, truncated=truncated,
        extra=extra or {},
    )


def result_failure(q: Question, algo: str, expanded: int, generated: int,
                   duplicate: int, peak: int, ms: float, trace: List[TraceNode],
                   truncated: bool, extra: Optional[Dict] = None) -> SearchResult:
    return SearchResult(
        qid=q.id, algo=algo, success=False, answer=None, answer_name=None,
        path=[], relations=[], expanded=expanded, generated=generated,
        duplicate=duplicate, frontier_peak=peak, time_ms=ms, trace=trace,
        truncated=truncated, extra=extra or {},
    )
