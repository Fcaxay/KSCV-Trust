# -*- coding: utf-8 -*-
"""路径价值分类器：用成功/失败推理路径训练逻辑回归。"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from heuristic import HANDCRAFTED_WEIGHTS, feature_vector
from kg import KnowledgeGraph
from search.astar import astar
from state import Question, State, actions, can_reach_goal, child_state

ROOT = Path(__file__).resolve().parent.parent
EXP = ROOT / "experiments"

CLASSIFIER_FEATURES = [
    "关系前缀匹配", "下一关系匹配", "实体类型匹配",
    "主题语义相似", "约束满足比例", "枢纽度先验", "已完成进度", "深度归一化",
]


def clf_features(state: State, q: Question, kg: KnowledgeGraph) -> np.ndarray:
    f = feature_vector(state, q, kg)
    return np.concatenate([f, [state.depth / max(1, q.hops)]])


@dataclass
class ClassifierMetrics:
    accuracy: float
    precision: float
    recall: float
    f1: float
    auc: float
    n_train: int
    n_test: int
    positive_rate: float

    def to_dict(self) -> Dict:
        return {k: (round(v, 4) if isinstance(v, float) else v)
                for k, v in self.__dict__.items()}


class PathClassifier:
    def __init__(self):
        self.mean = None
        self.std = None
        self.theta = None
        self.metrics: ClassifierMetrics = None

    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int = 500,
            lr: float = 0.08, l2: float = 2e-3) -> None:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.mean = X.mean(axis=0)
        self.std = X.std(axis=0) + 1e-8
        Xs = (X - self.mean) / self.std
        Xb = np.hstack([np.ones((len(Xs), 1)), Xs])
        w = np.zeros(Xb.shape[1])
        pos = max(1.0, y.sum())
        neg = max(1.0, (1 - y).sum())
        sw = np.where(y > 0.5, 0.5 * len(y) / pos, 0.5 * len(y) / neg)
        for _ in range(epochs):
            z = Xb @ w
            p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
            grad = Xb.T @ ((p - y) * sw) / len(y) + l2 * np.r_[0.0, w[1:]]
            w -= lr * grad
        self.theta = w

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        Xs = (X - self.mean) / self.std
        Xb = np.hstack([np.ones((len(Xs), 1)), Xs])
        z = np.clip(Xb @ self.theta, -30, 30)
        return 1.0 / (1.0 + np.exp(-z))

    def score(self, state: State, q: Question, kg: KnowledgeGraph) -> float:
        return float(self.predict_proba(clf_features(state, q, kg)[None, :])[0])

    def save(self, path: Path = None):
        path = path or (EXP / "classifier.json")
        obj = {"mean": self.mean.tolist(), "std": self.std.tolist(),
               "theta": self.theta.tolist(),
               "features": CLASSIFIER_FEATURES,
               "metrics": self.metrics.to_dict() if self.metrics else None}
        path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path = None):
        path = path or (EXP / "classifier.json")
        obj = json.loads(path.read_text(encoding="utf-8"))
        c = cls()
        c.mean = np.array(obj["mean"])
        c.std = np.array(obj["std"])
        c.theta = np.array(obj["theta"])
        if obj.get("metrics"):
            c.metrics = ClassifierMetrics(**obj["metrics"])
        return c


def _random_walk_states(q: Question, kg: KnowledgeGraph, n: int,
                        rng: random.Random, hard: bool = False) -> List[State]:
    """随机游走采样。

    hard=True 时强制沿问题关系链走，只在中途候选实体上随机，
    产生“关系/类型都对、但实体或约束不对”的难负样本。
    """
    states: List[State] = []
    for _ in range(n):
        state = State(q.start, (), (q.start,))
        for d in range(q.hops):
            acts = actions(state, q, kg)
            if not acts:
                break
            if hard:
                planned = [a for a in acts if a[0] == q.chain[d]]
                if planned:
                    acts = planned
            state = child_state(state, rng.choice(acts))
            states.append(state)
    return states


def collect_dataset(questions: List[Question], kg: KnowledgeGraph,
                    max_per_q: int = 350, seed: int = 11) -> Tuple[np.ndarray, np.ndarray]:
    rng = random.Random(seed)
    X, y = [], []
    for q in questions:
        memo: Dict = {}
        states: List[State] = []
        # A* 的扩展轨迹 + 随机游走轨迹，兼顾“看似合理”和“明显错误”的样本。
        res = astar(q, kg, HANDCRAFTED_WEIGHTS, max_expansions=4000, keep_trace=True)
        for t in res.trace:
            states.append(t.state)
        # 若要减少开销，trace 没开时也不影响；这里再补随机样本。
        states.extend(_random_walk_states(q, kg, 120, rng))
        states.extend(_random_walk_states(q, kg, 220, rng, hard=True))
        seen = set()
        for s in states:
            if s.key() in seen:
                continue
            seen.add(s.key())
            X.append(clf_features(s, q, kg))
            y.append(1.0 if can_reach_goal(s, q, kg, memo) else 0.0)
            if len(seen) >= max_per_q:
                break
    return np.asarray(X, dtype=float), np.asarray(y, dtype=float)


def _auc(y: np.ndarray, p: np.ndarray) -> float:
    pos = p[y > 0.5]
    neg = p[y <= 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return 0.0
    # 秩和公式，处理并列
    order = np.argsort(np.r_[pos, neg])
    ranks = np.empty(len(order), dtype=float)
    ranks[order] = np.arange(1, len(order) + 1)
    # 简单平均秩处理并列
    allv = np.r_[pos, neg]
    for v in np.unique(allv):
        idx = np.where(allv == v)[0]
        if len(idx) > 1:
            ranks[idx] = ranks[idx].mean()
    r_pos = ranks[:len(pos)].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def evaluate_model(clf: PathClassifier, questions: List[Question],
                   kg: KnowledgeGraph, seed: int = 13) -> ClassifierMetrics:
    X, y = collect_dataset(questions, kg, max_per_q=220, seed=seed)
    p = clf.predict_proba(X)
    pred = (p >= 0.5).astype(float)
    tp = float(((pred == 1) & (y == 1)).sum())
    fp = float(((pred == 1) & (y == 0)).sum())
    fn = float(((pred == 0) & (y == 1)).sum())
    tn = float(((pred == 0) & (y == 0)).sum())
    precision = tp / max(1.0, tp + fp)
    recall = tp / max(1.0, tp + fn)
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    acc = (tp + tn) / max(1.0, len(y))
    return ClassifierMetrics(acc, precision, recall, f1, _auc(y, p),
                             0, len(y), float(y.mean()))


def train_classifier(train_qs: List[Question], test_qs: List[Question],
                     kg: KnowledgeGraph, seed: int = 11) -> PathClassifier:
    X, y = collect_dataset(train_qs, kg, seed=seed)
    clf = PathClassifier()
    clf.fit(X, y)
    clf.metrics = evaluate_model(clf, test_qs, kg, seed=seed + 2)
    clf.metrics.n_train = len(X)
    clf.save()
    return clf
