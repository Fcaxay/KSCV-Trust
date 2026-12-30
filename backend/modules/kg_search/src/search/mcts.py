# -*- coding: utf-8 -*-
"""蒙特卡洛树搜索 MCTS（UCT + 启发式 rollout）。"""
from __future__ import annotations

import math
import random
from typing import Dict, List, Optional

import numpy as np

from heuristic import feature_vector, quality
from kg import KnowledgeGraph
from search.core import SearchResult, Timer, make_trace_node, result_failure, result_from_goal
from state import Question, State, actions, child_state, is_goal


class MCTSNode:
    __slots__ = ("state", "parent", "action", "children", "untried",
                 "visits", "value", "node_id")

    def __init__(self, state, parent=None, action=None, node_id=0):
        self.state = state
        self.parent = parent
        self.action = action
        self.children: Dict[str, "MCTSNode"] = {}
        self.untried = None
        self.visits = 0
        self.value = 0.0
        self.node_id = node_id


def _uct(child: MCTSNode, parent_visits: int, c: float = 1.25) -> float:
    if child.visits == 0:
        return 1e9
    exploit = child.value / child.visits
    explore = c * math.sqrt(math.log(max(2, parent_visits)) / child.visits)
    return exploit + explore


def _partial_reward(state: State, q: Question, kg: KnowledgeGraph) -> float:
    d = state.depth
    if d == 0:
        return 0.0
    prefix = 0
    for a, b in zip(state.relations, q.chain):
        if a != b:
            break
        prefix += 1
    return (0.55 * prefix / q.hops
            + 0.25 * kg.topic_overlap(state.entity, q.topic_hint)
            + 0.20 * (1.0 if kg.type(state.entity) == q.answer_type else 0.0)) * 0.35


def _rollout(node: MCTSNode, q: Question, kg: KnowledgeGraph, weights: np.ndarray,
             rng: random.Random, max_steps: int, heuristic_rollout: bool = True):
    state = node.state
    steps = 0
    if is_goal(state, q, kg):
        return 1.0, state, steps
    if state.depth >= q.hops:
        return _partial_reward(state, q, kg), None, steps
    for _ in range(max_steps):
        acts = actions(state, q, kg)
        if not acts:
            return _partial_reward(state, q, kg), None, steps
        if not heuristic_rollout:
            action = rng.choice(acts)
        # 轻量启发式 rollout：以 quality 为主，保留 epsilon 随机探索。
        elif rng.random() < 0.15:
            action = rng.choice(acts)
        else:
            scored = []
            for a in acts:
                ns = child_state(state, a)
                scored.append((quality(ns, q, kg, weights) + rng.random() * 0.08, a))
            scored.sort(key=lambda x: x[0], reverse=True)
            action = scored[0][1]
        state = child_state(state, action)
        steps += 1
        if is_goal(state, q, kg):
            return 1.0, state, steps
        if state.depth >= q.hops:
            return _partial_reward(state, q, kg), None, steps
    return _partial_reward(state, q, kg), None, steps


def mcts(q: Question, kg: KnowledgeGraph, weights: np.ndarray,
         iterations: int = 600, seed: int = 42, keep_trace: bool = False,
         heuristic_rollout: bool = False) -> SearchResult:
    rng = random.Random(seed)
    root = MCTSNode(State(q.start, (), (q.start,)), node_id=0)
    root.untried = actions(root.state, q, kg)
    trace: List = []
    if keep_trace:
        trace.append(make_trace_node(0, None, root.state, 0, 0, 0, -1, None, "frontier"))
    node_ids = {id(root): 0}
    next_id = 1
    expanded = generated = 0
    rollout_steps_total = 0
    peak = 0
    best_partial = 0.0

    with Timer() as timer:
        for it in range(iterations):
            node = root
            # 1. Selection
            while (not is_goal(node.state, q, kg)
                   and node.state.depth < q.hops
                   and not node.untried
                   and node.children):
                node = max(node.children.values(),
                           key=lambda c: _uct(c, node.visits))

            # 2. Expansion
            if (not is_goal(node.state, q, kg) and node.state.depth < q.hops
                    and node.untried):
                action = node.untried.pop(rng.randrange(len(node.untried)))
                child = MCTSNode(child_state(node.state, action), node, action[0],
                                 next_id)
                child.untried = actions(child.state, q, kg)
                node.children[action[0] + "->" + action[1]] = child
                node_ids[id(child)] = next_id
                if keep_trace:
                    trace.append(make_trace_node(
                        next_id, node.node_id, child.state, child.state.depth, 0,
                        child.state.depth, -1, action[0], "frontier"))
                next_id += 1
                generated += 1
                expanded += 1
                node = child
                peak = max(peak, len(node.children) + 1)

            # 3. Simulation
            reward, goal_state, steps = _rollout(node, q, kg, weights, rng, q.hops,
                                                 heuristic_rollout)
            rollout_steps_total += steps
            best_partial = max(best_partial, reward)

            # 4. Backpropagation
            cur = node
            while cur is not None:
                cur.visits += 1
                cur.value += reward
                cur = cur.parent

            if reward >= 0.999 and goal_state is not None:
                if keep_trace:
                    for t in trace:
                        if t.state.key() == goal_state.key():
                            t.status = "goal"
                            break
                return result_from_goal(q, goal_state, "MCTS", expanded, generated,
                                        0, peak, timer.elapsed(), trace,
                                        extra={"iterations": it + 1,
                                               "rollout_steps": rollout_steps_total,
                                               "heuristic_rollout": heuristic_rollout,
                                               "best_partial": round(best_partial, 3)})

    return result_failure(q, "MCTS", expanded, generated, 0, peak, timer.elapsed(),
                          trace, False,
                          extra={"iterations": iterations,
                                 "rollout_steps": rollout_steps_total,
                                 "heuristic_rollout": heuristic_rollout,
                                 "best_partial": round(best_partial, 3)})
