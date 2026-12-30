# -*- coding: utf-8 -*-
"""冒烟测试：数据契约、搜索正确性、模型输出范围。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from classifier import PathClassifier  # noqa: E402
from heuristic import HANDCRAFTED_WEIGHTS, heuristic  # noqa: E402
from kg import KnowledgeGraph  # noqa: E402
from search.astar import astar  # noqa: E402
from search.bfs import bfs  # noqa: E402
from state import Question, State, is_goal  # noqa: E402


class TestDataContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kg = KnowledgeGraph.load()
        cls.questions = Question.load_all()

    def test_counts(self):
        self.assertEqual(len(self.questions), 30)
        self.assertEqual(sum(q.level == 2 for q in self.questions), 10)
        self.assertEqual(sum(q.level == 3 for q in self.questions), 10)
        self.assertEqual(sum(q.level == 4 for q in self.questions), 10)
        self.assertEqual(len(self.kg.entities), 147)
        self.assertEqual(len(self.kg.triples), 369)

    def test_gold_path_is_goal(self):
        for q in self.questions:
            s = State(q.gold_path[-1], tuple(q.gold_relations), tuple(q.gold_path))
            self.assertTrue(is_goal(s, q, self.kg), q.id)

    def test_splits(self):
        self.assertEqual(sum(q.split == "train" for q in self.questions), 14)
        self.assertEqual(sum(q.split == "val" for q in self.questions), 8)
        self.assertEqual(sum(q.split == "test" for q in self.questions), 8)


class TestSearch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kg = KnowledgeGraph.load()
        cls.qs = {q.id: q for q in Question.load_all()}

    def test_bfs_and_astar_on_q29(self):
        q = self.qs["q29"]
        r1 = bfs(q, self.kg, max_expansions=3000)
        r2 = astar(q, self.kg, HANDCRAFTED_WEIGHTS, max_expansions=3000)
        self.assertTrue(r1.success)
        self.assertTrue(r2.success)
        self.assertEqual(r1.answer, q.answer)
        self.assertEqual(r2.answer, q.answer)

    def test_heuristic_nonnegative(self):
        q = self.qs["q02"]
        for eid in list(self.kg.entities)[:20]:
            s = State(eid, (), (eid,))
            self.assertGreaterEqual(heuristic(s, q, self.kg, HANDCRAFTED_WEIGHTS), 0.0)

    def test_classifier_range(self):
        clf = PathClassifier.load(ROOT / "experiments" / "classifier.json")
        q = self.qs["q02"]
        s = State(q.start, (), (q.start,))
        p = clf.score(s, q, self.kg)
        self.assertGreaterEqual(p, 0.0)
        self.assertLessEqual(p, 1.0)


if __name__ == "__main__":
    unittest.main()
