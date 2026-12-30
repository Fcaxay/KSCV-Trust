# -*- coding: utf-8 -*-
"""宽度优先搜索 BFS。"""
from __future__ import annotations

from collections import deque
from typing import Dict, List

from kg import KnowledgeGraph
from search.core import SearchResult, Timer, make_trace_node, result_failure, result_from_goal
from state import Question, State, actions, child_state, is_goal


def bfs(q: Question, kg: KnowledgeGraph, max_expansions: int = 6000,
        keep_trace: bool = False) -> SearchResult:
    root = State(q.start, (), (q.start,))
    queue = deque([root])
    parent: Dict = {root.key(): None}
    seen = {root.key()}
    trace: List = []
    expanded = generated = duplicate = peak = 0
    node_ids = {root.key(): 0}
    next_id = 1
    if keep_trace:
        trace.append(make_trace_node(0, None, root, 0, 0, 0, -1, None, "frontier"))

    with Timer() as timer:
        while queue:
            if expanded >= max_expansions:
                return result_failure(q, "BFS", expanded, generated, duplicate,
                                      peak, timer.elapsed(), trace, True)
            state = queue.popleft()
            expanded += 1
            sid = node_ids.get(state.key(), -1)
            if keep_trace and sid >= 0:
                trace[sid].status = "goal" if is_goal(state, q, kg) else "expanded"
            if is_goal(state, q, kg):
                res = result_from_goal(q, state, "BFS", expanded, generated,
                                       duplicate, peak, timer.elapsed(), trace)
                return res
            if state.depth >= q.hops:
                continue
            for action in actions(state, q, kg):
                generated += 1
                nxt = child_state(state, action)
                if nxt.key() in seen:
                    duplicate += 1
                    continue
                seen.add(nxt.key())
                queue.append(nxt)
                parent[nxt.key()] = state.key()
                node_ids[nxt.key()] = next_id
                if keep_trace:
                    trace.append(make_trace_node(next_id, sid, nxt, nxt.depth, 0,
                                                 nxt.depth, -1, action[0], "frontier"))
                next_id += 1
            peak = max(peak, len(queue))

    return result_failure(q, "BFS", expanded, generated, duplicate, peak,
                          timer.elapsed(), trace, False)
