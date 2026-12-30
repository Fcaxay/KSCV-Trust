# -*- coding: utf-8 -*-
"""Smoke tests for the five service adapters.

Run with:
    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import unittest

from backend.services import (
    AutoDriveService,
    FewShotService,
    KGSearchService,
    LowResourceService,
    MedicalService,
)


class ServiceSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.kg = KGSearchService()
        cls.medical = MedicalService()
        cls.fewshot = FewShotService()
        cls.rag = LowResourceService()
        cls.auto = AutoDriveService()

    def test_kg_hybrid_q29(self) -> None:
        result = self.kg.search("q29", "hybrid")
        self.assertTrue(result["success"])
        self.assertTrue(result["correct"])
        self.assertEqual(result["answer"], "伦敦")
        self.assertEqual(result["gold"], "伦敦")
        self.assertLessEqual(result["expanded"], 10)
        self.assertTrue(result["explanation"])

    def test_medical_fever_cough(self) -> None:
        result = self.medical.diagnose(["发热", "咳嗽"])
        self.assertEqual(result["top_disease"], "呼吸道感染")
        self.assertGreater(result["top_credibility"], 0.9)
        self.assertIn("conflict_K", result)

    def test_auto_lidar_scenario(self) -> None:
        result = self.auto.diagnose("lidar_overheat")
        self.assertEqual(result["fault"], "激光雷达过热保护")
        self.assertIn("城市NOA", result["affected_functions"])
        self.assertGreater(len(result["rule_trace"]), 0)

    def test_fewshot_summary(self) -> None:
        summary = self.fewshot.summary()
        self.assertEqual(len(summary["main"]), 4)
        ours = [r for r in summary["main"] if "Ours" in r["method"]][0]
        self.assertAlmostEqual(ours["shot_5_mean"], 75.98, places=1)
        self.assertAlmostEqual(ours["shot_1_mean"], 63.91, places=1)

    def test_rag_q0006(self) -> None:
        case = self.rag.case("q0006")
        self.assertEqual(case["gold"], "D")
        self.assertTrue(case["gold_in_top5"])
        self.assertEqual(len(case["top5_cross"]), 5)
        self.assertEqual(case["bucket"], "retrieved_but_wrong")


if __name__ == "__main__":
    unittest.main()
