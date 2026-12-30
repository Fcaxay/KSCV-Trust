# -*- coding: utf-8 -*-
"""
bayesian_network.py
不确定性推理①：朴素贝叶斯网络（给定疾病下症状条件独立）。
- 链式法则分解联合概率: P(X) = ∏ P(X_i | Pa(X_i))
- 贝叶斯定理反推后验: P(D | S) = P(S | D) P(D) / P(S)
"""
from __future__ import annotations

from knowledge_base import PRIOR, LIKELIHOOD, DISEASES, SYMPTOMS


def likelihood_of_evidence(symptoms: set) -> dict:
    """
    对每条疾病，计算在"该疾病成立"条件下观测到这些症状的似然
    P(S | D) = ∏_{s in S} P(s | D)   （条件独立假设）
    """
    out = {}
    for d in DISEASES:
        p = 1.0
        for s in symptoms:
            p *= LIKELIHOOD[s][d]
        out[d] = p
    return out


def posterior(symptoms: set) -> dict:
    """
    由症状反推各疾病后验概率 P(D | S)。
    归一化: P(D|S) = P(S|D)P(D) / Σ_D' P(S|D')P(D')
    """
    symptoms = set(symptoms)
    like = likelihood_of_evidence(symptoms)
    # 未观测的症状不计入证据（视为边际），避免把"未观测"当"不存在"
    numerator = {d: like[d] * PRIOR[d] for d in DISEASES}
    Z = sum(numerator.values())
    if Z <= 0:
        return {d: 0.0 for d in DISEASES}
    return {d: numerator[d] / Z for d in DISEASES}


def joint_distribution() -> dict:
    """
    展示链式法则：联合分布 P(症状, 疾病) = P(疾病) ∏ P(症状|疾病)
    这里返回在所有症状都观测到时的联合概率（用于教学说明）。
    """
    out = {}
    for d in DISEASES:
        p = PRIOR[d]
        for s in SYMPTOMS:
            p *= LIKELIHOOD[s][d]
        out[d] = p
    return out


if __name__ == "__main__":
    obs = {"发热", "咳嗽"}
    post = posterior(obs)
    print("贝叶斯后验:", {k: round(v, 4) for k, v in post.items()})
