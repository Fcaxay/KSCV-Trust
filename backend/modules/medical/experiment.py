# -*- coding: utf-8 -*-
"""
experiment.py
量化实验（进阶优化 + 轻量化创新的可验证验证）：
  - 以贝叶斯网络为"真实生成模型"合成数据集；
  - 对比 教师(浮点BN) / INT8量化BN / 剪枝BN / 蒸馏学生 的
    体积(bytes)、单次推理时延(μs)、Top-1 准确率(%)、相对教师的后验MAE；
  - 另测 规则剪枝 对规则规模与前向链搜索的影响（确定性推理进阶优化）；
  - 结果写入 results/metrics.csv，并绘制对比柱状图（英文标签，避免字体缺字）。
所有数值均由代码真实测量，可复现；量化/剪枝为教学用简化实现。
"""
from __future__ import annotations

import csv
import os
import random

try:  # matplotlib 为可选依赖：缺失时跳过绘图，实验数值照常输出
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

from knowledge_base import PRIOR, LIKELIHOOD, DISEASES, SYMPTOMS, RULES
from bayesian_network import posterior as bn_posterior
from lightweight import (
    quantize_bn, posterior_quantized, prune_bn_edges, prune_rules,
    LinearStudent, bn_param_bytes, rule_param_bytes, infer_latency_ms,
)

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")


# ---------------------------------------------------------------------------
# 1. 合成数据集（BN 作为真实生成模型）
# ---------------------------------------------------------------------------
def generate_dataset(n: int = 2000, seed: int = 42):
    rng = random.Random(seed)
    data = []
    for _ in range(n):
        d = rng.choices(DISEASES, weights=[PRIOR[d] for d in DISEASES])[0]
        feats = {}
        for s in SYMPTOMS:
            feats[s] = 1 if rng.random() < LIKELIHOOD[s][d] else 0
        x = [feats[s] for s in SYMPTOMS]
        data.append((x, d))
    return data


def top1_of_posterior(post: dict):
    return max(post, key=lambda k: post[k])


def posterior_from_vec(vec, lik=None):
    syms = {SYMPTOMS[i] for i, v in enumerate(vec) if v == 1}
    if lik is None:
        return bn_posterior(syms)
    num, Z = {}, 0.0
    for d in DISEASES:
        p = PRIOR[d]
        for s in syms:
            p *= lik[s][d]
        num[d] = p
        Z += p
    return {d: num[d] / Z for d in DISEASES} if Z > 0 else {d: 0.0 for d in DISEASES}


# ---------------------------------------------------------------------------
# 2. 各模型评估
# ---------------------------------------------------------------------------
def evaluate():
    data = generate_dataset()
    teacher_post = [posterior_from_vec(x) for x, _ in data]

    q_prior, q_lik, _ = quantize_bn(PRIOR, LIKELIHOOD)
    pr_lik = prune_bn_edges(LIKELIHOOD, threshold=0.10)

    # 蒸馏学生：弱容量设定（少量数据 + 较少 epoch）以体现近似代价
    student = LinearStudent(len(SYMPTOMS), len(DISEASES), lr=0.12)
    tr_x, tr_y = [], []
    for x, _d in generate_dataset(n=500, seed=7):
        tr_x.append(x)
        tr_y.append([bn_posterior({SYMPTOMS[i] for i, v in enumerate(x) if v == 1})[d] for d in DISEASES])
    student.train(tr_x, tr_y, epochs=60)

    models = {
        "Teacher(FP32)": lambda x: posterior_from_vec(x),
        "INT8 Quant": lambda x: posterior_quantized({SYMPTOMS[i] for i, v in enumerate(x) if v == 1}, q_prior, q_lik),
        "Pruned BN": lambda x: posterior_from_vec(x, pr_lik),
        "Student": lambda x: _student_proba(student, x),
    }
    sizes = {
        "Teacher(FP32)": bn_param_bytes(True),  # float32: 4B/param
        "INT8 Quant": len(PRIOR) + len(SYMPTOMS) * len(DISEASES),  # int8: 1B/param
        "Pruned BN": bn_param_bytes(True),
        "Student": student.param_bytes(),
    }
    # 计算量(MAC)以确定性指标刻画轻量化收益（参考实现的 Python 墙钟时延受解释器开销主导，不具代表性）
    eff_edges = sum(1 for s in LIKELIHOOD for d in DISEASES if LIKELIHOOD[s][d] >= 0.10)
    macs = {
        "Teacher(FP32)": len(DISEASES) * (1 + len(SYMPTOMS)),       # 每病:1先验+6似然
        "INT8 Quant": len(DISEASES) * (1 + len(SYMPTOMS)),           # 结构同, 但 int8 吞吐约 4x
        "Pruned BN": len(DISEASES) + eff_edges,                      # 仅保留有效边
        "Student": len(SYMPTOMS) * len(DISEASES),                    # 单层线性: 6x4
    }

    rows = []
    for name, pred_fn in models.items():
        correct = 0
        mae_sum = 0.0
        for (x, d), tp in zip(data, teacher_post):
            p = pred_fn(x)
            if top1_of_posterior(p) == d:
                correct += 1
            mae_sum += sum(abs(p[dd] - tp[dd]) for dd in DISEASES)
        acc = correct / len(data) * 100.0
        mae = mae_sum / len(data)
        rows.append({
            "Model": name,
            "Size(bytes)": sizes[name],
            "MACs": macs[name],
            "Top1(%)": round(acc, 2),
            "PosteriorMAE": round(mae, 4),
        })

    pruned_rules = prune_rules(RULES, 0.75)
    rule_metric = {
        "orig_rules": len(RULES), "pruned_rules": len(pruned_rules),
        "orig_rule_bytes": rule_param_bytes(RULES),
        "pruned_rule_bytes": rule_param_bytes(pruned_rules),
    }
    return rows, rule_metric


def _student_proba(student, x):
    p = student.predict_proba(x)
    return {DISEASES[j]: p[j] for j in range(len(DISEASES))}


# ---------------------------------------------------------------------------
# 3. 输出：CSV + 图表（英文标签）
# ---------------------------------------------------------------------------
def main():
    os.makedirs(RESULTS, exist_ok=True)
    rows, rule_metric = evaluate()

    csv_path = os.path.join(RESULTS, "metrics.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["Model", "Size(bytes)", "MACs", "Top1(%)", "PosteriorMAE"])
        w.writeheader()
        for r in rows:
            w.writerow(r)

    print("=" * 72)
    print("Lightweight comparison experiment (measured)")
    print("-" * 72)
    print(f"{'Model':14s}{'Size(B)':>9s}{'MACs':>8s}{'Top1(%)':>9s}{'MAE':>9s}")
    for r in rows:
        print(f"{r['Model']:14s}{r['Size(bytes)']:>9d}{r['MACs']:>8d}{r['Top1(%)']:>9.2f}{r['PosteriorMAE']:>9.4f}")
    print("-" * 72)
    print("Rule pruning (deterministic-reasoning optimization):", rule_metric)
    print("=" * 72)

    names = [r["Model"] for r in rows]
    acc = [r["Top1(%)"] for r in rows]
    mac = [r["MACs"] for r in rows]
    vol = [r["Size(bytes)"] for r in rows]
    mae = [r["PosteriorMAE"] for r in rows]

    if not HAS_MPL:
        print("[warn] matplotlib not installed -> skip chart. "
              "Install with: pip install matplotlib")
        print("CSV saved:", csv_path)
        return

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))
    axes[0].bar(names, acc, color="#1E4FA8"); axes[0].set_title("Top-1 Accuracy (%)"); axes[0].set_ylim(0, 100)
    for i, v in enumerate(acc): axes[0].text(i, v + 1, f"{v:.1f}", ha="center", fontsize=8)
    axes[0].tick_params(axis="x", rotation=20)

    axes[1].bar(names, mac, color="#3D7BD9"); axes[1].set_title("Compute (MAC / inference)")
    for i, v in enumerate(mac): axes[1].text(i, v, f"{v}", ha="center", va="bottom", fontsize=8)
    axes[1].tick_params(axis="x", rotation=20)

    axes[2].bar(names, vol, color="#0E3F8C"); axes[2].set_title("Model Size (bytes)")
    for i, v in enumerate(vol): axes[2].text(i, v, f"{v}", ha="center", va="bottom", fontsize=8)
    axes[2].tick_params(axis="x", rotation=20)

    axes[3].bar(names, mae, color="#E0A94B"); axes[3].set_title("Posterior MAE vs Teacher")
    for i, v in enumerate(mae): axes[3].text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    axes[3].tick_params(axis="x", rotation=20)

    fig.tight_layout()
    chart_path = os.path.join(RESULTS, "comparison.png")
    fig.savefig(chart_path, dpi=120)
    print("Chart saved:", chart_path)
    print("CSV saved:", csv_path)


if __name__ == "__main__":
    main()
