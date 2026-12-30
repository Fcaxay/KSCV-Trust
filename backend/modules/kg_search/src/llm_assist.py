# -*- coding: utf-8 -*-
"""LLM 搜索辅助：动作合法性校验、路径 reward 打分、自然语言解释。

实验默认使用 offline 模式：一个与真实 LLM 接口对齐的、可复现的语义评分器，
不会访问网络。设置 LLM_MODE=api 且提供 LLM_API_KEY 后，validate_action 会
调用 OpenAI 兼容的 /chat/completions 接口；score_path 仍保留离线打分以避免
每条路径都产生一次昂贵的 API 调用（真实系统可替换为批量打分）。
"""
from __future__ import annotations

import json
import os
import random
import urllib.request
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from kg import KnowledgeGraph
from state import Question, State, constraints_ok, relation_text


@dataclass
class Verdict:
    legal: bool
    confidence: float
    reason: str
    hallucinated: bool = False


@dataclass
class LLMStats:
    calls: int = 0
    rejects: int = 0
    false_reject: int = 0
    false_accept: int = 0
    score_calls: int = 0
    explanations: int = 0

    def to_dict(self) -> Dict:
        return dict(self.__dict__)


class LLMAdvisor:
    def __init__(self, mode: str = "offline", hallucination: float = 0.0,
                 seed: int = 7):
        self.mode = mode
        self.hallucination = hallucination
        self.rng = random.Random(seed)
        self.stats = LLMStats()
        self.events: List[Dict] = []

    # ------------------------------------------------------------------
    # 动作合法性校验
    # ------------------------------------------------------------------
    def _rule_verdict(self, q: Question, state: State, rel: str, target: str,
                      kg: KnowledgeGraph) -> Verdict:
        d = state.depth
        if d >= q.hops:
            return Verdict(False, 0.95, "已经到达问题要求的最大跳数")
        expected = q.chain[d]
        if rel != expected:
            return Verdict(False, 0.92,
                           "当前子问题需要「%s」，而候选动作是「%s」" %
                           (relation_text(expected), relation_text(rel)))
        exp_type = q.chain_types[d]
        if kg.type(target) != exp_type:
            return Verdict(False, 0.9,
                           "目标实体类型应为 %s，实际为 %s" %
                           (exp_type, kg.type(target)))
        if not constraints_ok(kg.entities[target], q.constraints, d + 1):
            return Verdict(False, 0.9, "该分支违反年份/机构/获奖等约束")
        return Verdict(True, 0.9, "关系、实体类型与约束均与当前子问题一致")

    def validate_action(self, q: Question, state: State, rel: str, target: str,
                        kg: KnowledgeGraph) -> Verdict:
        self.stats.calls += 1
        truth = self._rule_verdict(q, state, rel, target, kg)
        if self.mode == "api":
            api = self._api_validate(q, state, rel, target, kg)
            if api is not None:
                return api
        verdict = truth
        if self.hallucination > 0 and self.rng.random() < self.hallucination:
            flipped = Verdict(not truth.legal, 0.55 + self.rng.random() * 0.35,
                              "模型给出了与证据不一致的判断", True)
            if truth.legal and not flipped.legal:
                self.stats.false_reject += 1
            elif (not truth.legal) and flipped.legal:
                self.stats.false_accept += 1
            self.events.append({
                "depth": state.depth, "relation": rel, "target": kg.name(target),
                "truth": truth.legal, "verdict": flipped.legal,
                "type": "false_reject" if (truth.legal and not flipped.legal)
                        else ("false_accept" if ((not truth.legal) and flipped.legal)
                              else "consistency"),
            })
            verdict = flipped
        if not verdict.legal:
            self.stats.rejects += 1
        return verdict

    # ------------------------------------------------------------------
    # 路径 reward
    # ------------------------------------------------------------------
    def score_path(self, q: Question, state: State, kg: KnowledgeGraph) -> float:
        self.stats.score_calls += 1
        if state.depth == 0:
            base = 0.5
        else:
            prefix = 0
            for a, b in zip(state.relations, q.chain):
                if a != b:
                    break
                prefix += 1
            type_ok = 1.0 if kg.type(state.entity) == q.answer_type else 0.0
            topic = kg.topic_overlap(state.entity, q.topic_hint)
            active = [c for c in q.constraints if c["depth"] <= state.depth]
            cons = 1.0
            for c in active:
                if not constraints_ok(kg.entities[state.entity], [c], c["depth"]):
                    cons = 0.0
                    break
            base = 0.50 * prefix / q.hops + 0.20 * type_ok + 0.20 * topic + 0.10 * cons
        if self.hallucination > 0:
            base += self.rng.gauss(0, 0.08 * self.hallucination / 0.15 + 1e-9)
        return float(max(0.0, min(1.0, base)))

    # ------------------------------------------------------------------
    # 自然语言解释
    # ------------------------------------------------------------------
    def explain(self, q: Question, path: List[str], relations: List[str],
                kg: KnowledgeGraph) -> str:
        self.stats.explanations += 1
        if not path:
            return "未找到可行推理路径。"
        parts = ["从「%s」出发" % kg.name(path[0])]
        for rel, node in zip(relations, path[1:]):
            parts.append("沿「%s」到达「%s」" % (relation_text(rel), kg.name(node)))
        parts.append("因此答案为「%s」" % kg.name(path[-1]))
        return "；".join(parts) + "。"

    def to_dict(self) -> Dict:
        return {"mode": self.mode, "hallucination": self.hallucination,
                "stats": self.stats.to_dict(), "events": self.events[-50:]}

    # ------------------------------------------------------------------
    # 可选：真实 LLM 动作校验（OpenAI 兼容接口）
    # ------------------------------------------------------------------
    def _api_validate(self, q, state, rel, target, kg) -> Optional[Verdict]:
        key = os.environ.get("LLM_API_KEY")
        if not key:
            return None
        base = os.environ.get("LLM_API_BASE", "https://api.deepseek.com")
        model = os.environ.get("LLM_MODEL", "deepseek-chat")
        prompt = {
            "question": q.text,
            "current_entity": kg.name(state.entity),
            "current_path": [kg.name(x) for x in state.path],
            "candidate_action": {"relation": rel, "target": kg.name(target)},
            "expected_relation": q.chain[state.depth] if state.depth < q.hops else None,
            "answer_type": q.answer_type,
            "instruction": ("只判断该动作是否能推进问题求解，不要给出最终答案。"
                            "返回 JSON: {legal: bool, confidence: float, reason: str}"),
        }
        body = json.dumps({
            "model": model,
            "messages": [
                {"role": "system", "content": "你是知识图谱多跳问答的搜索动作校验器。"},
                {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
            ],
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
        }).encode("utf-8")
        req = urllib.request.Request(base.rstrip("/") + "/chat/completions", data=body,
                                     headers={"Authorization": "Bearer " + key,
                                              "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                obj = json.loads(resp.read().decode("utf-8"))
            content = obj["choices"][0]["message"]["content"]
            data = json.loads(content)
            return Verdict(bool(data["legal"]), float(data.get("confidence", 0.8)),
                           str(data.get("reason", "")))
        except Exception as exc:  # 网络/解析失败时回退到离线规则，保证可复现
            return Verdict(False, 0.0, "LLM API 调用失败，回退：%s" % exc)
