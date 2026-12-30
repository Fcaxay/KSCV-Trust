# -*- coding: utf-8 -*-
"""
run_all.py
一键演示：混合推理诊断 + 轻量化实验。
运行： python run_all.py
"""
from __future__ import annotations

from hybrid_reasoner import diagnose
from experiment import main as run_experiment


def demo_cases():
    print("\n########## 混合推理诊断演示 ##########")
    cases = [
        {"发热", "咳嗽"},
        {"胸痛", "气短"},
        {"发热", "皮疹", "乏力"},
        {"咳嗽", "乏力"},
    ]
    for c in cases:
        diagnose(c, verbose=True)
        print()


def main():
    demo_cases()
    print("\n########## 轻量化量化实验 ##########")
    run_experiment()


if __name__ == "__main__":
    main()
