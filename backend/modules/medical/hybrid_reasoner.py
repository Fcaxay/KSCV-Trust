# -*- coding: utf-8 -*-
"""
hybrid_reasoner.py
混合推理框架（创新方向1的工程落地）：
  输入症状 → ①规则演绎锁定候选 → ②贝叶斯算后验 → ③D-S融合多源证据 → 可信输出
核心思想：确定性兜底（规则给可解释骨架）+ 不确定性修正（贝叶斯/D-S 处理模糊与冲突）。
"""
from __future__ import annotations

from knowledge_base import DISEASES, rule_mass, bayes_mass
from rule_reasoning import forward_chaining, backward_chaining
from bayesian_network import posterior
from ds_evidence import dempster_combine, belief, plausibility


def diagnose(symptoms: set, verbose: bool = True) -> dict:
    symptoms = set(symptoms)

    # ① 规则演绎（确定性）
    rule_res, trace = forward_chaining(symptoms)
    # 对规则命中的 top 候选做反向链，给出可解释证明路径
    proof = {}
    for d in rule_res:
        ok, cf, path = backward_chaining(d, symptoms)
        proof[d] = (cf, path)

    # ② 贝叶斯网络（不确定性·后验）
    post = posterior(symptoms)

    # ③ D-S 融合（规则源 + 贝叶斯源）
    m_rule = rule_mass(symptoms)
    m_bayes = bayes_mass(post)
    m_fused = dempster_combine(m_rule, m_bayes)
    K = m_fused.pop("__K__")

    # 汇总每个疾病的 [Bel, Pl] 区间 与 各模块得分
    report = {}
    for d in DISEASES:
        bel = belief(m_fused, d)
        pl = plausibility(m_fused, d)
        report[d] = {
            "rule_cf": round(rule_res.get(d, 0.0), 4),
            "bayes_post": round(post.get(d, 0.0), 4),
            "fused_belief": round(bel, 4),
            "fused_plausibility": round(pl, 4),
            "credibility": round((bel + pl) / 2, 4),  # 综合可信度
        }

    ranked = sorted(report.items(), key=lambda x: x[1]["credibility"], reverse=True)
    top_disease, top_info = ranked[0]

    out = {
        "symptoms": sorted(symptoms),
        "rule_trace": trace,
        "posterior": {k: round(v, 4) for k, v in post.items()},
        "fused_mass": {k: round(v, 4) for k, v in m_fused.items()},
        "conflict_K": round(K, 4),
        "per_disease": report,
        "top_disease": top_disease,
        "top_credibility": top_info["credibility"],
        "top_interval": (top_info["fused_belief"], top_info["fused_plausibility"]),
        "proof": {d: (round(cf, 4), p) for d, (cf, p) in proof.items() if cf > 0},
    }

    if verbose:
        _print(out)
    return out


def _print(out: dict):
    print("=" * 60)
    print("输入症状:", "、".join(out["symptoms"]))
    print("规则触发:", out["rule_trace"])
    print("-" * 60)
    print("贝叶斯后验:", out["posterior"])
    print("D-S 合成 mass:", out["fused_mass"], " 冲突K=", out["conflict_K"])
    print("-" * 60)
    print("逐疾病可信度:")
    for d, info in sorted(out["per_disease"].items(), key=lambda x: x[1]["credibility"], reverse=True):
        print(f"  {d:8s} 规则={info['rule_cf']:.2f} 贝叶斯={info['bayes_post']:.2f} "
              f"Bel/Pl=[{info['fused_belief']:.2f},{info['fused_plausibility']:.2f}]")
    print("-" * 60)
    lo, hi = out["top_interval"]
    print(f"★ 辅助诊断结论: {out['top_disease']}  综合可信度={out['top_credibility']:.2f}  "
          f"可信区间=[{lo:.2f},{hi:.2f}]")
    print("（本结果仅为辅助诊断参考，不作临床决策依据）")
    print("=" * 60)


if __name__ == "__main__":
    diagnose({"发热", "咳嗽"})
    print()
    diagnose({"胸痛", "气短"})
    print()
    diagnose({"发热", "皮疹", "乏力"})
