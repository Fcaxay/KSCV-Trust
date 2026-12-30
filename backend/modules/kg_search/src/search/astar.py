# -*- coding: utf-8 -*-
"""A* 启发式搜索。"""
from __future__ import annotations

import heapq
from typing import Dict, List

import numpy as np

from heuristic import heuristic, quality
from kg import KnowledgeGraph
from search.core import SearchResult, Timer, make_trace_node, result_failure, result_from_goal
from state import Question, State, actions, child_state, is_goal


def astar(q: Question, kg: KnowledgeGraph, weights: np.ndarray,
          max_expansions: int = 6000, keep_trace: bool = False) -> SearchResult:
    root = State(q.start, (), (q.start,))
    h0 = heuristic(root, q, kg, weights)
    counter = 0
    heap = [(h0, h0, counter, root)]
    best_g: Dict = {root.key(): 0.0}
    closed = set()
    trace: List = []
    node_ids = {root.key(): 0}
    next_id = 1
    expanded = generated = duplicate = peak = 0
    if keep_trace:
        trace.append(make_trace_node(0, None, root, 0, h0, h0, -1, None, "frontier"))

    with Timer() as timer:
        while heap:
            if expanded >= max_expansions:
                return result_failure(q, "A*", expanded, generated, duplicate,
                                      peak, timer.elapsed(), trace, True)
            f, h, _, state = heapq.heappop(heap)
            key = state.key()
            if key in closed:
                continue
            closed.add(key)
            expanded += 1
            sid = node_ids.get(key, -1)
            if keep_trace and sid >= 0:
                trace[sid].status = "goal" if is_goal(state, q, kg) else "expanded"
            if is_goal(state, q, kg):
                return result_from_goal(q, state, "A*", expanded, generated,
                                        duplicate, peak, timer.elapsed(), trace)
            if state.depth >= q.hops:
                continue
            for action in actions(state, q, kg):
                generated += 1
                nxt = child_state(state, action)
                nkey = nxt.key()
                ng = float(nxt.depth)
                if nkey in closed:
                    duplicate += 1
                    continue
                old = best_g.get(nkey)
                if old is not None and old <= ng:
                    duplicate += 1
                    continue
                best_g[nkey] = ng
                nh = heuristic(nxt, q, kg, weights)
                counter += 1
                heapq.heappush(heap, (ng + nh, nh, counter, nxt))
                if nkey not in node_ids:
                    node_ids[nkey] = next_id
                    if keep_trace:
                        trace.append(make_trace_node(next_id, sid, nxt, ng, nh,
                                                     ng + nh, -1, action[0], "frontier"))
                    next_id += 1
            peak = max(peak, len(heap))

    return result_failure(q, "A*", expanded, generated, duplicate, peak,
                          timer.elapsed(), trace, False)


def astar_scored(q: Question, kg: KnowledgeGraph, weights: np.ndarray,
                 priority_fn, max_expansions: int = 6000,
                 keep_trace: bool = False) -> SearchResult:
    """可注入 priority_fn 的 A* 骨架，用于 LLM/分类器/专家规则混合搜索。

    priority_fn(state, g, h, parent_state, action) -> (priority, extra_penalty)
    """
    root = State(q.start, (), (q.start,))
    h0 = heuristic(root, q, kg, weights)
    counter = 0
    heap = [(h0, h0, counter, root)]
    best_g: Dict = {root.key(): 0.0}
    closed = set()
    trace: List = []
    node_ids = {root.key(): 0}
    next_id = 1
    expanded = generated = duplicate = peak = 0
    stats = {"llm_calls": 0, "llm_reject": 0, "rule_reject": 0,
             "rule_penalty": 0, "classifier_calls": 0}
    if keep_trace:
        trace.append(make_trace_node(0, None, root, 0, h0, h0, -1, None, "frontier"))

    with Timer() as timer:
        while heap:
            if expanded >= max_expansions:
                r = result_failure(q, "A*+hybrid", expanded, generated, duplicate,
                                   peak, timer.elapsed(), trace, True, stats)
                return r
            f, h, _, state = heapq.heappop(heap)
            key = state.key()
            if key in closed:
                continue
            closed.add(key)
            expanded += 1
            sid = node_ids.get(key, -1)
            if keep_trace and sid >= 0:
                trace[sid].status = "goal" if is_goal(state, q, kg) else "expanded"
            if is_goal(state, q, kg):
                r = result_from_goal(q, state, "A*+hybrid", expanded, generated,
                                     duplicate, peak, timer.elapsed(), trace, extra=stats)
                return r
            if state.depth >= q.hops:
                continue
            for action in actions(state, q, kg):
                generated += 1
                nxt = child_state(state, action)
                nkey = nxt.key()
                ng = float(nxt.depth)
                if nkey in closed:
                    duplicate += 1
                    continue
                if best_g.get(nkey, 1e9) <= ng:
                    duplicate += 1
                    continue
                best_g[nkey] = ng
                nh = heuristic(nxt, q, kg, weights)
                priority, extra = priority_fn(state, nxt, ng, nh, action, stats)
                if priority is None:
                    duplicate += 1
                    continue
                counter += 1
                heapq.heappush(heap, (priority, nh, counter, nxt))
                if nkey not in node_ids:
                    node_ids[nkey] = next_id
                    if keep_trace:
                        trace.append(make_trace_node(next_id, sid, nxt, ng, nh,
                                                     priority, -1, action[0], "frontier"))
                    next_id += 1
            peak = max(peak, len(heap))

    return result_failure(q, "A*+hybrid", expanded, generated, duplicate, peak,
                          timer.elapsed(), trace, False, stats)
