# -*- coding: utf-8 -*-
"""
rule_reasoning.py
确定性推理：正向链（数据驱动）与反向链（目标驱动）规则演绎。
核心逻辑：假言推理 (P→Q) ∧ P ⇒ Q。
置信度合成采用确定因子风格 cf(结论) = min(cf(前件), cf(规则))。
"""
from __future__ import annotations

from knowledge_base import RULES


def forward_chaining(known: set, rules=None, max_iter: int = 20):
    """
    正向链：从已知事实出发，反复触发可满足的规则，直到不动点或达到最大迭代。
    返回 (derived_facts: dict[事实] = 置信度, trace: list[触发的规则id])
    """
    rules = rules if rules is not None else RULES
    derived = {f: 1.0 for f in known}  # 观测事实视为完全确定
    trace = []
    for _ in range(max_iter):
        fired_any = False
        for r in rules:
            if r["id"] in trace:
                continue
            if r["antecedents"] <= set(derived.keys()):
                # 前件全部已知，触发；结论置信度 = min(前件最小置信度, 规则cf)
                ant_cf = min(derived[a] for a in r["antecedents"])
                cf = min(ant_cf, r["cf"])
                prev = derived.get(r["consequent"], 0.0)
                if cf > prev:
                    derived[r["consequent"]] = cf
                trace.append(r["id"])
                fired_any = True
        if not fired_any:
            break
    # 只保留疾病类结论（排除原始症状输入）
    disease_results = {d: cf for d, cf in derived.items() if d not in known and d in _disease_set()}
    return disease_results, trace


def backward_chaining(goal: str, known: set, rules=None, max_depth: int = 10):
    """
    反向链：给定目标疾病，递归检查其前件是否已知或可经其它规则推导。
    返回 (是否可证, 置信度, 证明路径)
    """
    rules = rules if rules is not None else RULES

    def _bc(sub_goal, depth, path):
        if sub_goal in known:
            return True, 1.0, path + [f"已知:{sub_goal}"]
        if depth <= 0:
            return False, 0.0, path
        supporting = [r for r in rules if r["consequent"] == sub_goal]
        best_cf = 0.0
        best_path = path
        proved = False
        for r in supporting:
            all_ok = True
            sub_path = path + [f"目标:{sub_goal}←规则{r['id']}"]
            min_ant = 1.0
            for ant in r["antecedents"]:
                ok, cf, p = _bc(ant, depth - 1, sub_path)
                if not ok:
                    all_ok = False
                    break
                min_ant = min(min_ant, cf)
                sub_path = p
            if all_ok:
                cf = min(min_ant, r["cf"])
                proved = True
                if cf > best_cf:
                    best_cf = cf
                    best_path = sub_path
        return proved, best_cf, best_path

    return _bc(goal, max_depth, [])


def _disease_set():
    from knowledge_base import DISEASES
    return set(DISEASES)


if __name__ == "__main__":
    obs = {"发热", "咳嗽"}
    res, trace = forward_chaining(obs)
    print("正向链结果:", res, "触发:", trace)
    ok, cf, path = backward_chaining("呼吸道感染", obs)
    print("反向链 呼吸道感染:", ok, cf)
    for step in path:
        print("  ", step)
