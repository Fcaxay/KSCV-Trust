# -*- coding: utf-8 -*-
"""
ds_evidence.py
不确定性推理②：D-S 证据理论（Dempster-Shafer）。
- 基本概率分配 m(·)，帧 of discernment Θ = 全部疾病 ∪ {Θ(未知), ⊥(不可能)}
- 信任函数 Bel(A) = Σ_{B⊆A} m(B)
- 似真函数 Pl(A) = Σ_{B∩A≠∅} m(B)
- Dempster 合成: m_{1,2}(A) = (1/(1-K)) Σ_{B∩C=A} m1(B)m2(C)，K 为冲突系数
"""
from __future__ import annotations

from knowledge_base import DISEASES


def _normalize_keys(mass: dict) -> dict:
    """保证所有疾病键存在；Θ 表示未知。"""
    m = {d: float(mass.get(d, 0.0)) for d in DISEASES}
    m["Θ"] = float(mass.get("Θ", 0.0))
    return m


def dempster_combine(m1: dict, m2: dict) -> dict:
    """
    合成两个基本概率分配，返回新的 mass（含 Θ）。
    K = Σ_{B∩C=∅} m1(B)m2(C) 为冲突系数。
    """
    m1, m2 = _normalize_keys(m1), _normalize_keys(m2)
    hypotheses = DISEASES + ["Θ"]
    combined = {h: 0.0 for h in hypotheses}
    conflict = 0.0
    for b in hypotheses:
        for c in hypotheses:
            inter = _intersect(b, c)
            prod = m1[b] * m2[c]
            if inter == "∅":
                conflict += prod
            elif inter == "Θ":
                combined["Θ"] += prod
            else:
                combined[inter] += prod
    K = conflict
    if abs(1.0 - K) < 1e-9:
        # 完全冲突，无法合成
        raise ValueError("证据完全冲突，K=1，Dempster 合成失效")
    for h in combined:
        combined[h] /= (1.0 - K)
    combined["__K__"] = K  # 附带冲突系数，便于分析
    return combined


def _intersect(b, c):
    if b == c:
        return b  # 同一假设或同为 Θ
    if b == "Θ":
        return c
    if c == "Θ":
        return b
    # 不同具体疾病 -> 无交集
    return "∅"


def belief(mass: dict, A) -> float:
    """Belief of a single hypothesis or set A：所有 B⊆A 的 m(B) 之和。"""
    if isinstance(A, str):
        A = {A}
    A = set(A)
    total = 0.0
    m = _normalize_keys(mass)
    for h in DISEASES:
        if h in A:
            total += m[h]
    # Θ 对所有假设的支持（保守地不计入具体假设 belief）
    return total


def plausibility(mass: dict, A) -> float:
    """Plausibility：所有与 A 相交非空的 B 的 m(B) 之和。"""
    if isinstance(A, str):
        A = {A}
    A = set(A)
    m = _normalize_keys(mass)
    total = 0.0
    for h in DISEASES:
        if h in A:
            total += m[h]
    if A & set(DISEASES):  # 若 A 含具体疾病，Θ 与之相交非空
        total += m["Θ"]
    return total


def belief_plausibility_interval(mass: dict, A) -> tuple:
    """返回 [Bel, Pl] 区间，刻画不确定性。"""
    return belief(mass, A), plausibility(mass, A)


if __name__ == "__main__":
    m_a = {"呼吸道感染": 0.6, "Θ": 0.4}
    m_b = {"呼吸道感染": 0.5, "心血管风险": 0.2, "Θ": 0.3}
    m = dempster_combine(m_a, m_b)
    print("合成 mass:", {k: round(v, 3) for k, v in m.items() if k != "__K__"})
    print("冲突 K:", round(m["__K__"], 3))
    print("呼吸道感染 Bel/Pl:", belief_plausibility_interval(m, "呼吸道感染"))
