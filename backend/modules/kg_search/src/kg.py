# -*- coding: utf-8 -*-
"""知识图谱加载、邻接表与实体画像。"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


class KnowledgeGraph:
    def __init__(self, entities: List[Dict], triples: List[Dict]):
        self.entities: Dict[str, Dict] = {e["id"]: e for e in entities}
        self.triples: List[Dict] = triples
        self.adj: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
        for tr in triples:
            self.adj[tr["head"]].append((tr["relation"], tr["tail"]))
            self.adj[tr["tail"]].append((tr["relation"] + "^", tr["head"]))
        for k in list(self.adj):
            self.adj[k] = sorted(set(self.adj[k]))
        self.max_degree = max(len(v) for v in self.adj.values())
        self._topic_cache: Dict[str, set] = {}

    @classmethod
    def load(cls, path: Path = None):
        path = path or (DATA / "kg.json")
        with open(path, encoding="utf-8") as f:
            obj = json.load(f)
        return cls(obj["entities"], obj["triples"])

    def name(self, eid: str) -> str:
        return self.entities[eid]["name"]

    def type(self, eid: str) -> str:
        return self.entities[eid]["type"]

    def degree(self, eid: str) -> int:
        return len(self.adj.get(eid, []))

    def topics(self, eid: str) -> set:
        if eid not in self._topic_cache:
            self._topic_cache[eid] = set(self.entities[eid].get("topics", []))
        return self._topic_cache[eid]

    def topic_overlap(self, eid: str, hints: List[str]) -> float:
        if not hints:
            return 0.5
        ent_topics = self.topics(eid)
        if not ent_topics:
            return 0.0
        return len(ent_topics & set(hints)) / len(set(hints))

    def degree_prior(self, eid: str) -> float:
        # 度数越大越可能是枢纽节点，略微降低优先级，避免在会议/主题节点上扩散。
        return 1.0 - math.log1p(self.degree(eid)) / math.log1p(max(2, self.max_degree))

    def stats(self) -> Dict:
        types = defaultdict(int)
        for e in self.entities.values():
            types[e["type"]] += 1
        rels = defaultdict(int)
        for t in self.triples:
            rels[t["relation"]] += 1
        return {"entities": len(self.entities), "triples": len(self.triples),
                "entity_types": dict(types), "relations": dict(rels),
                "avg_degree": round(sum(len(v) for v in self.adj.values()) / len(self.adj), 2)}
