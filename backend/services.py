# -*- coding: utf-8 -*-
"""统一服务层：把五个前期实验封装成同一套 JSON API。

设计原则：
1. 默认模式只依赖 Python 标准库与 numpy，打开即可演示；
2. 知识图谱搜索、故障诊断、医疗混合推理为实时计算；
3. 小样本校准、低资源 RAG 加载已经跑好的实验结果，保证复现稳定；
4. 所有模块只通过服务层返回 JSON，前端不接触实验代码的细节。
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODULES = PROJECT_ROOT / "backend" / "modules"
FEWSHOT_RESULTS = MODULES / "fewshot" / "results"
LOWRESOURCE = MODULES / "lowresource"


def _read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _f(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _pct(value: float, digits: int = 1) -> float:
    return round(100.0 * value, digits)


# ===========================================================================
# 1. 知识图谱多跳问答
# ===========================================================================
class KGSearchService:
    def __init__(self) -> None:
        self.base = MODULES / "kg_search"
        self.src = self.base / "src"
        if str(self.src) not in sys.path:
            sys.path.insert(0, str(self.src))

        from kg import KnowledgeGraph  # type: ignore
        from state import Question, relation_text  # type: ignore
        from classifier import PathClassifier  # type: ignore
        from heuristic import HANDCRAFTED_WEIGHTS  # type: ignore
        from llm_assist import LLMAdvisor  # type: ignore

        self.KnowledgeGraph = KnowledgeGraph
        self.Question = Question
        self.relation_text = relation_text
        self.HANDCRAFTED_WEIGHTS = HANDCRAFTED_WEIGHTS
        self.LLMAdvisor = LLMAdvisor

        self.kg = KnowledgeGraph.load()
        self.questions: Dict[str, Any] = {q.id: q for q in Question.load_all()}
        self.results = _read_json(self.base / "experiments" / "results.json")
        self.classifier = PathClassifier.load(self.base / "experiments" / "classifier.json")
        self.llm = LLMAdvisor()
        self.ga_weights = __import__("numpy").array(self.results["ga"]["weights"], dtype=float)

    # -- metadata ---------------------------------------------------------
    def list_questions(self) -> List[Dict[str, Any]]:
        out = []
        for qid in sorted(self.questions):
            q = self.questions[qid]
            out.append(
                {
                    "id": q.id,
                    "text": q.text,
                    "hops": q.hops,
                    "level": q.level,
                    "split": q.split,
                    "start": self.kg.name(q.start),
                    "answer_type": q.answer_type,
                }
            )
        return out

    def comparison(self) -> List[Dict[str, Any]]:
        labels = {
            "BFS": "BFS",
            "A*_hand": "A* 手工启发",
            "A*_GA": "A* + GA",
            "MCTS": "MCTS",
            "A*_LLM": "A* + LLM",
            "A*_Expert": "A* + 专家规则",
            "Hybrid": "混合架构",
            "Hybrid_halluc05": "混合 + 5% 幻觉",
        }
        rows = []
        for key, value in self.results["configs"].items():
            agg = value["aggregate"]
            rows.append(
                {
                    "key": key,
                    "label": labels.get(key, key),
                    "accuracy": round(100 * agg["accuracy"], 1),
                    "avg_expanded": round(agg["avg_expanded"], 2),
                    "avg_redundant": round(100 * agg["avg_redundant"], 1),
                    "avg_time_ms": round(agg["avg_time_ms"], 3),
                }
            )
        return rows

    def metadata(self) -> Dict[str, Any]:
        return {
            "dataset": self.results["dataset"],
            "splits": self.results["splits"],
            "levels": self.results["levels"],
            "test_questions": self.list_questions(),
            "comparison": self.comparison(),
        }

    # -- search -----------------------------------------------------------
    def search(self, qid: str, algo: str = "hybrid") -> Dict[str, Any]:
        from search.astar import astar  # type: ignore
        from search.bfs import bfs  # type: ignore
        from search.mcts import mcts  # type: ignore
        from hybrid import run_hybrid  # type: ignore

        if qid not in self.questions:
            raise KeyError(f"未知题目: {qid}")
        q = self.questions[qid]
        algo = (algo or "hybrid").lower()

        if algo == "bfs":
            r = bfs(q, self.kg, max_expansions=3000, keep_trace=True)
        elif algo == "astar_hand":
            r = astar(q, self.kg, self.HANDCRAFTED_WEIGHTS, max_expansions=3000, keep_trace=True)
        elif algo == "astar_ga":
            r = astar(q, self.kg, self.ga_weights, max_expansions=3000, keep_trace=True)
        elif algo == "mcts":
            r = mcts(q, self.kg, self.ga_weights, iterations=300, seed=42,
                     keep_trace=True, heuristic_rollout=False)
        elif algo == "hybrid":
            r = run_hybrid(q, self.kg, self.ga_weights, self.classifier, "hybrid",
                           hallucination=0.0, seed=7, max_expansions=3000, keep_trace=True)
        elif algo == "hybrid_halluc":
            r = run_hybrid(q, self.kg, self.ga_weights, self.classifier, "hybrid_halluc",
                           hallucination=0.05, seed=7, max_expansions=3000, keep_trace=True)
        else:
            raise ValueError(f"未知算法: {algo}")

        if r.answer:
            r.answer_name = self.kg.name(r.answer)

        gold_path_names = [self.kg.name(x) for x in q.gold_path]
        path_names = [self.kg.name(x) for x in r.path]
        relation_names = [self.relation_text(x) for x in r.relations]
        explanation = ""
        if r.success:
            try:
                explanation = self.llm.explain(q, r.path, r.relations, self.kg)
            except Exception:
                explanation = ""

        payload = r.to_dict(include_trace=True)
        # 前端只阅读需要的字段；把 trace 里节点 id 映射成名称，方便展示。
        trace = []
        for node in payload.get("trace", [])[:160]:
            trace.append(
                {
                    "id": node.get("id"),
                    "parent": node.get("parent"),
                    "entity": node.get("entity"),
                    "name": self.kg.name(node.get("name", node.get("entity", "")))
                    if node.get("name", node.get("entity", "")) in self.kg.entities
                    else node.get("name"),
                    "depth": node.get("depth"),
                    "action": self.relation_text(node.get("action")) if node.get("action") else "",
                    "status": node.get("status"),
                }
            )

        return {
            "qid": q.id,
            "question": {
                "id": q.id,
                "text": q.text,
                "hops": q.hops,
                "level": q.level,
                "split": q.split,
                "start": self.kg.name(q.start),
                "answer_type": q.answer_type,
            },
            "algorithm": algo,
            "success": r.success,
            "answer": r.answer_name,
            "answer_id": r.answer,
            "gold": q.answer_name,
            "gold_id": q.answer,
            "correct": bool(r.success and r.answer == q.answer),
            "path": path_names,
            "relations": relation_names,
            "gold_path": gold_path_names,
            "expanded": r.expanded,
            "generated": r.generated,
            "redundant_ratio": round(100 * r.redundant_ratio, 1),
            "steps": r.steps,
            "time_ms": round(r.time_ms, 3),
            "truncated": r.truncated,
            "explanation": explanation,
            "trace": trace,
            "llm_calls": (r.extra or {}).get("llm_calls", 0),
            "llm_rejects": (r.extra or {}).get("llm_rejects", 0),
            "expert_rejects": (r.extra or {}).get("expert_rejects", 0),
            "comparison": self.comparison(),
        }


# ===========================================================================
# 2. 医疗混合诊断
# ===========================================================================
class MedicalService:
    def __init__(self) -> None:
        self.base = MODULES / "medical"
        if str(self.base) not in sys.path:
            sys.path.insert(0, str(self.base))
        import hybrid_reasoner  # type: ignore
        import knowledge_base as kb  # type: ignore

        self.hybrid_reasoner = hybrid_reasoner
        self.kb = kb

    def metadata(self) -> Dict[str, Any]:
        return {
            "symptoms": list(self.kb.SYMPTOMS),
            "diseases": list(self.kb.DISEASES),
            "rules": [
                {
                    "id": r["id"],
                    "antecedents": sorted(list(r["antecedents"])),
                    "consequent": r["consequent"],
                    "cf": r["cf"],
                }
                for r in self.kb.RULES
            ],
            "disclaimer": "本模块为课程概念验证，使用模拟知识库与模拟数据，不作为临床决策依据。",
        }

    @staticmethod
    def _conflict_level(k: float) -> str:
        if k >= 0.5:
            return "高"
        if k >= 0.2:
            return "中"
        return "低"

    def diagnose(self, symptoms: Iterable[str]) -> Dict[str, Any]:
        symptoms = list(dict.fromkeys(symptoms))
        if not symptoms:
            raise ValueError("请至少选择一个症状。")
        unknown = [s for s in symptoms if s not in self.kb.SYMPTOMS]
        if unknown:
            raise ValueError("未知症状: " + ", ".join(unknown))

        result = self.hybrid_reasoner.diagnose(set(symptoms), verbose=False)
        k = float(result.get("conflict_K", 0.0))
        result["conflict_level"] = self._conflict_level(k)
        result["rule_details"] = [
            {
                "id": r["id"],
                "antecedents": sorted(list(r["antecedents"])),
                "consequent": r["consequent"],
                "cf": r["cf"],
            }
            for r in self.kb.RULES
            if r["id"] in set(result.get("rule_trace", []))
        ]
        result["disclaimer"] = "本结果仅用于课程辅助诊断演示，不作临床决策依据。"
        return result


# ===========================================================================
# 3. 小样本图像分类校准
# ===========================================================================
class FewShotService:
    def __init__(self) -> None:
        self.base = FEWSHOT_RESULTS
        self.main = _read_csv(self.base / "metrics" / "main_comparison.csv")
        self.ablation = _read_csv(self.base / "metrics" / "ablation_table.csv")
        self.hyperparam = _read_json(self.base / "metrics" / "hyperparam_sweep.json")

    @staticmethod
    def _row(row: Dict[str, str]) -> Dict[str, Any]:
        def opt_float(key: str) -> Optional[float]:
            value = row.get(key, "")
            return _f(value) if value not in ("", None) else None

        return {
            "method": row["method"],
            "backbone": row["backbone"],
            "shot_5_mean": _f(row.get("shot_5_mean")),
            "shot_5_ci95": opt_float("shot_5_ci95"),
            "shot_1_mean": opt_float("shot_1_mean"),
            "shot_1_ci95": opt_float("shot_1_ci95"),
            "params_m": _f(row.get("params_m")),
            "ms_per_episode": _f(row.get("ms_per_episode")),
        }

    def summary(self) -> Dict[str, Any]:
        main = [self._row(r) for r in self.main]
        ablation = [self._row(r) for r in self.ablation]
        return {
            "main": main,
            "ablation": ablation,
            "hyperparam": self.hyperparam,
            "figures": {
                "main": "/static/img/fewshot_main.png",
                "ablation": "/static/img/fewshot_ablation.png",
                "tsne": "/static/img/fewshot_tsne.png",
                "hyperparam": "/static/img/fewshot_hyper.png",
                "curves": "/static/img/fewshot_curves.png",
            },
            "protocol": (
                "mini-ImageNet：64 个基类训练，16 个验证类选模型，20 个新类测试；"
                "每类 15 张查询图，600 个测试任务，汇报 Mean ± 95% CI。"
            ),
            "key_findings": [
                "5-way 5-shot：本文方案 75.98%，ProtoNet 75.80%，普通微调 Baseline 75.58%，FOMAML 38.50%。",
                "5-way 1-shot：本文方案 63.91%，ProtoNet 59.23%，提升 4.68 个百分点。",
                "APU 是最主要贡献：只用 APU 时 1-shot 从 59.04% 提升到 65.57%（+6.53）。",
                "等权 DC 单独使用会负迁移：5-shot 从 74.70% 降到 73.20%。",
                "单任务平均耗时 47.19 ms，测试阶段不需要反向传播。",
            ],
        }


# ===========================================================================
# 4. 低资源语言对比式 RAG
# ===========================================================================
class LowResourceService:
    def __init__(self) -> None:
        self.base = LOWRESOURCE
        self.qa = _read_jsonl(self.base / "data" / "processed" / "qa_sw_en_test.jsonl")
        self.qa_by_id = {r["id"]: r for r in self.qa}
        self.kb = {r["link"]: r["text"] for r in _read_jsonl(self.base / "data" / "processed" / "kb_en.jsonl")}
        self.retrieval = {}
        for row in _read_jsonl(self.base / "results" / "bge_m3_retrieval_details.jsonl"):
            self.retrieval[(row["mode"], row["qid"])] = row
        self.predictions: Dict[str, Dict[str, Dict[str, Any]]] = {}
        for path, fallback in [
            (self.base / "results" / "aya_test_baselines.jsonl", None),
            (self.base / "results" / "aya_test_mono.jsonl", "rag_mono"),
            (self.base / "results" / "aya_test_upper.jsonl", "upper"),
        ]:
            for row in _read_jsonl(path):
                system = row.get("system", fallback or "unknown")
                self.predictions.setdefault(row["qid"], {})[system] = row

        self.metrics = {
            "test_n": len(self.qa),
            "native": round(100 * _read_json(self.base / "results" / "aya_test_baseline_summary.json")["native"]["accuracy"], 1),
            "cross": round(100 * _read_json(self.base / "results" / "aya_test_baseline_summary.json")["rag_cross"]["accuracy"], 1),
            "mono": round(100 * _read_json(self.base / "results" / "aya_test_mono_summary.json")["rag_mono"]["accuracy"], 1),
            "upper": round(100 * _read_json(self.base / "results" / "aya_test_upper_summary.json")["accuracy"], 1),
            "retrieval": _read_json(self.base / "results" / "bge_m3_retrieval.json")["modes"],
            "rerank": _read_json(self.base / "results" / "contrastive_reranker.json")["test"],
            "fact": _read_json(self.base / "results" / "fact_consistency_dev_summary.json"),
            "dev": _read_json(self.base / "results" / "aya_dev_baseline_summary.json"),
            "upper_dev": _read_json(self.base / "results" / "aya_dev_variants_summary.json")["english_upper"]["accuracy"],
        }

    @staticmethod
    def _letter(index: Any) -> str:
        try:
            idx = int(index)
        except (TypeError, ValueError):
            return "?"
        return "ABCD"[idx] if 0 <= idx < 4 else "?"

    def _case_type(self, qid: str) -> str:
        row = self.qa_by_id[qid]
        cross = self.predictions.get(qid, {}).get("rag_cross")
        if cross and cross.get("correct"):
            return "cross_correct"
        gold = row["link"]
        ret = self.retrieval.get(("cross_lingual", qid))
        if ret and gold in ret.get("top5", []):
            return "retrieved_but_wrong"
        return "retrieval_miss"

    def list_cases(self) -> List[Dict[str, Any]]:
        out = []
        for row in self.qa:
            qid = row["id"]
            out.append(
                {
                    "id": qid,
                    "question": row["question_sw"],
                    "question_en": row["question_en"],
                    "gold": self._letter(row["gold_index"]),
                    "case_type": self._case_type(qid),
                    "hops": 1,
                }
            )
        return out

    def case(self, qid: str) -> Dict[str, Any]:
        if qid not in self.qa_by_id:
            raise KeyError(f"未知题目: {qid}")
        row = self.qa_by_id[qid]
        gold_link = row["link"]
        gold_index = int(row["gold_index"])
        cross = self.predictions.get(qid, {}).get("rag_cross")
        native = self.predictions.get(qid, {}).get("native")
        mono = self.predictions.get(qid, {}).get("rag_mono")
        upper = self.predictions.get(qid, {}).get("upper")

        def evidence(mode: str) -> List[Dict[str, Any]]:
            ret = self.retrieval.get((mode, qid), {})
            links = ret.get("top5", [])
            scores = ret.get("top5_scores", [])
            docs = []
            for i, (link, score) in enumerate(zip(links, scores), start=1):
                docs.append(
                    {
                        "rank": i,
                        "link": link,
                        "title": link.rstrip("/").split("/")[-1].replace("_", " ")[:90],
                        "text": self.kb.get(link, ""),
                        "score": score,
                        "is_gold": link == gold_link,
                    }
                )
            return docs

        systems = [
            {
                "key": "native",
                "label": "原生 LLM",
                "evidence": "无检索证据",
                "pred": self._letter(native.get("pred_index") if native else None),
                "correct": bool(native and native.get("correct")),
                "elapsed": native.get("elapsed_sec") if native else None,
            },
            {
                "key": "cross",
                "label": "跨语言 RAG",
                "evidence": "English 证据",
                "pred": self._letter(cross.get("pred_index") if cross else None),
                "correct": bool(cross and cross.get("correct")),
                "elapsed": cross.get("elapsed_sec") if cross else None,
            },
            {
                "key": "mono",
                "label": "单语 RAG",
                "evidence": "Swahili 证据",
                "pred": self._letter(mono.get("pred_index") if mono else None),
                "correct": bool(mono and mono.get("correct")),
                "elapsed": mono.get("elapsed_sec") if mono else None,
            },
            {
                "key": "upper",
                "label": "English 上界",
                "evidence": "English 问题/选项/证据",
                "pred": self._letter(upper.get("pred_index") if upper else None),
                "correct": bool(upper and upper.get("correct")),
                "elapsed": upper.get("elapsed_sec") if upper else None,
            },
        ]

        ret = self.retrieval.get(("cross_lingual", qid), {})
        gold_rank = ret.get("gold_rank")
        gold_in_top5 = gold_link in ret.get("top5", [])
        if cross and cross.get("correct"):
            diagnosis = "跨语言 RAG 答对：检索与生成在本例中一致。"
            bucket = "cross_correct"
        elif gold_in_top5:
            diagnosis = "检索已命中金标准文档，但生成器没有据此选出正确选项。瓶颈更可能在语言理解、选项对齐或证据使用，而不是召回。"
            bucket = "retrieved_but_wrong"
        else:
            diagnosis = "检索 Top-5 未命中金标准文档。本例的失败首先发生在检索阶段。"
            bucket = "retrieval_miss"

        return {
            "id": qid,
            "question_sw": row["question_sw"],
            "options_sw": row["options_sw"],
            "question_en": row["question_en"],
            "options_en": row["options_en"],
            "passage_sw": row["passage_sw"],
            "passage_en": row["passage_en"],
            "gold_index": gold_index,
            "gold": self._letter(gold_index),
            "gold_link": gold_link,
            "gold_in_top5": gold_in_top5,
            "gold_rank": gold_rank,
            "systems": systems,
            "top5_cross": evidence("cross_lingual"),
            "top5_mono": evidence("monolingual"),
            "diagnosis": diagnosis,
            "bucket": bucket,
            "metrics": self.metrics,
        }

    def summary(self) -> Dict[str, Any]:
        cases = self.list_cases()
        counts = {"cross_correct": 0, "retrieved_but_wrong": 0, "retrieval_miss": 0}
        for c in cases:
            counts[c["case_type"]] += 1
        return {
            "metrics": self.metrics,
            "counts": counts,
            "cases": cases,
            "key_findings": [
                "测试集 141 题：原生 LLM 22.7%，跨语言 RAG 29.8%，单语 RAG 33.3%，English 上界 76.6%。",
                "跨语言检索 Recall@5 92.2%，但端到端准确率只有 29.8%，检索命中不等于答案可靠。",
                "English 问题/选项/证据下同一模型达到 76.6%，说明差距主要来自低资源语言理解。",
                "对比重排没有提高 Recall@1/5；事实一致性分支没有提高准确率。",
            ],
        }


# ===========================================================================
# 5. 自动驾驶故障诊断（标准库实现）
# ===========================================================================
class AutoDriveService:
    def __init__(self) -> None:
        from backend.modules.auto_drive.engine import SCENARIOS, TRIPLES, diagnose

        self.SCENARIOS = SCENARIOS
        self.TRIPLES = TRIPLES
        self._diagnose = diagnose

    def metadata(self) -> Dict[str, Any]:
        return {
            "scenarios": self.SCENARIOS,
            "triples": len(self.TRIPLES),
            "nodes": len({x for h, _, t in self.TRIPLES for x in (h, t)}),
            "disclaimer": "本模块使用课程自建的半合成自动驾驶感知故障数据，仅用于方法演示。",
        }

    def diagnose(self, scenario_id: Optional[str] = None, facts: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
        if facts:
            return self._diagnose(facts)
        scenario = next((s for s in self.SCENARIOS if s["id"] == scenario_id), self.SCENARIOS[0])
        result = self._diagnose(scenario["facts"])
        result["scenario_id"] = scenario["id"]
        result["scenario_label"] = scenario["label"]
        return result


# ===========================================================================
# 6. 系统总览
# ===========================================================================
def build_overview(
    kg: KGSearchService,
    medical: MedicalService,
    fewshot: FewShotService,
    rag: LowResourceService,
    auto: AutoDriveService,
) -> Dict[str, Any]:
    kg_meta = kg.metadata()
    few = fewshot.summary()
    rag_summary = rag.summary()
    few_main = {row["method"]: row for row in few["main"]}
    ours = few_main.get("Ours (CE+Align + DC + APU)", {})
    proto = few_main.get("ResNet12 (CE) + ProtoNet", {})
    m = rag_summary["metrics"]
    b = m["retrieval"]
    layers = [
        {
            "key": "K",
            "name": "知识表示",
            "en": "Knowledge",
            "color": "#2563eb",
            "desc": "把领域经验写成可检查的规则、实体与关系，保证推理有据可查。",
            "modules": ["自动驾驶感知故障诊断"],
        },
        {
            "key": "S",
            "name": "搜索与推理",
            "en": "Search & Reasoning",
            "color": "#0d9488",
            "desc": "在规则、概率网络与知识图谱上搜索，输出路径、置信度与不确定性。",
            "modules": ["医疗混合诊断", "图谱多跳问答"],
        },
        {
            "key": "C",
            "name": "表征校准",
            "en": "Calibration",
            "color": "#d97706",
            "desc": "标注稀缺时校准特征分布与原型，让置信度更接近真实正确率。",
            "modules": ["小样本图像分类校准"],
        },
        {
            "key": "V",
            "name": "检索与校验",
            "en": "Verification",
            "color": "#7c3aed",
            "desc": "跨语言检索证据，并对生成结果做一致性检查，降低“看起来对”的风险。",
            "modules": ["低资源语言对比式 RAG"],
        },
    ]
    modules = [
        {
            "id": "auto",
            "title": "自动驾驶感知故障诊断",
            "layer": "K",
            "href": "#/auto",
            "metric": "8 条规则 · 33 条三元组",
            "summary": "产生式规则定位故障，反向依赖 BFS 追溯受影响模块与功能。",
            "status": "实时计算",
        },
        {
            "id": "medical",
            "title": "医疗症状混合诊断",
            "layer": "S",
            "href": "#/medical",
            "metric": "规则 + 贝叶斯 + D-S",
            "summary": "确定性规则锁定候选，贝叶斯后验与 D-S 融合给出 Bel/Pl 可信区间。",
            "status": "实时计算",
        },
        {
            "id": "kg",
            "title": "AI 学术图谱多跳问答",
            "layer": "S",
            "href": "#/kg",
            "metric": "147 实体 · 369 三元组",
            "summary": "BFS / A* / MCTS / GA / LLM 混合搜索，平均扩展节点 4.5。",
            "status": "实时计算",
        },
        {
            "id": "fewshot",
            "title": "小样本特征校准",
            "layer": "C",
            "href": "#/fewshot",
            "metric": "1-shot 63.91% · 5-shot 75.98%",
            "summary": "ResNet12 + CalUnit + DC/APU，APU 是主要增益来源。",
            "status": "结果回放",
        },
        {
            "id": "rag",
            "title": "低资源语言对比式 RAG",
            "layer": "V",
            "href": "#/rag",
            "metric": "Recall@5 92.2% · 准确率 29.8%",
            "summary": "Swahili 问题 + English 证据，诊断检索与生成之间的落差。",
            "status": "结果回放",
        },
    ]
    return {
        "stats": {
            "modules": 5,
            "layers": 4,
            "kg_entities": kg_meta["dataset"]["entities"],
            "kg_triples": kg_meta["dataset"]["triples"],
            "kg_questions": len(kg_meta["test_questions"]),
            "kg_test": kg_meta["splits"]["test"],
            "rag_docs": 488,
            "rag_test": m["test_n"],
            "fewshot_params_m": round(ours.get("params_m", 12.467), 2),
        },
        "layers": layers,
        "modules": modules,
        "metrics": {
            "auto": {"value": "15/15", "label": "规则/图谱测试正确", "note": "单次诊断约 0.08 ms"},
            "medical": {"value": "0.94", "label": "示例综合可信度", "note": "发热+咳嗽，冲突 K=0.345"},
            "kg": {"value": "4.5", "label": "混合搜索平均扩展节点", "note": "BFS 为 66.4，下降 93.2%"},
            "fewshot": {
                "value": f"{ours.get('shot_1_mean', 63.91):.2f}%",
                "label": "5-way 1-shot 准确率",
                "note": f"ProtoNet {proto.get('shot_1_mean', 59.23):.2f}%，APU 是主要增益",
            },
            "rag": {
                "value": "92.2%",
                "label": "跨语言检索 Recall@5",
                "note": "端到端准确率 29.8%，English 上界 76.6%",
            },
        },
        "findings": [
            "检索强不等于生成可靠：低资源 RAG 的 Recall@5 已达 92.2%，但准确率仍只有 29.8%。",
            "启发式越有效，越需要约束：搜索把扩展节点降了 93.2%，但 5% 的 LLM 幻觉就会让准确率降到 87.5%。",
            "校准要选对对象：APU 在 1-shot 上带来 +6.53 个百分点，而等权 DC 会负迁移。",
            "可信需要多层证据：符号规则给路径，概率/证据理论给区间，检索给证据，校验给风险提示。",
        ],
        "rag": {
            "metrics": m,
            "counts": rag_summary["counts"],
            "recall5": round(100 * b["cross_lingual"]["recall@5"], 1),
            "recall1": round(100 * b["cross_lingual"]["recall@1"], 1),
            "accuracy": m["cross"],
            "upper": m["upper"],
        },
        "fewshot": {
            "ours_5": round(ours.get("shot_5_mean", 75.98), 2),
            "ours_1": round(ours.get("shot_1_mean", 63.91), 2),
            "proto_1": round(proto.get("shot_1_mean", 59.23), 2),
            "proto_5": round(proto.get("shot_5_mean", 75.80), 2),
        },
        "system": {
            "name": "KSCV-Trust",
            "version": "1.0",
            "backend": "Python 标准库 HTTP 服务",
            "frontend": "原生 HTML / CSS / JavaScript",
            "mode": "默认离线回放 + KG/诊断实时计算",
        },
    }
