# -*- coding: utf-8 -*-
"""
lightweight.py
轻量化移动端推理（创新方向2）+ 进阶优化（剪枝/冲突修正）。
提供三种压缩手段，并给出"参数规模 / 推理时延 / 准确率"的可测指标。
说明：本文件实现的均为可在纯 Python 下复现的简化版压缩，用于教学与实验验证。
"""
from __future__ import annotations

import copy
import math

from knowledge_base import PRIOR, LIKELIHOOD, DISEASES, SYMPTOMS, RULES
from bayesian_network import posterior as bn_posterior


# ---------------------------------------------------------------------------
# 1. 结构化剪枝（规则剪枝 + 贝叶斯低似然边剪枝）
# ---------------------------------------------------------------------------
def prune_rules(rules, cf_threshold: float = 0.75):
    """剪去置信度低于阈值的规则（降低搜索空间与迭代次数）。"""
    return [r for r in rules if r["cf"] >= cf_threshold]


def prune_bn_edges(likelihood, threshold: float = 0.10):
    """
    剪去贝叶斯网络中"症状|疾病"似然低于阈值的边（置为阈值），减小模型参数有效规模。
    返回新的 likelihood 副本。
    """
    new = copy.deepcopy(likelihood)
    for s in new:
        for d in new[s]:
            if new[s][d] < threshold:
                new[s][d] = threshold
    return new


# ---------------------------------------------------------------------------
# 2. INT8 量化（对称量化：scale = max/127，zero_point = 0）
# ---------------------------------------------------------------------------
def _collect_floats(prior, likelihood):
    vals = list(prior.values())
    for s in likelihood:
        vals.extend(likelihood[s].values())
    return vals


def quantize_bn(prior, likelihood, bits: int = 8):
    """把浮点概率量化为 int8（对称），返回 (q_prior, q_likelihood, scale)。"""
    vals = _collect_floats(prior, likelihood)
    vmax = max(abs(v) for v in vals) or 1.0
    qmax = (1 << (bits - 1)) - 1  # 127
    scale = vmax / qmax

    def q(x):
        return max(-qmax, min(qmax, int(round(x / scale))))

    def dq(qx):
        return qx * scale

    q_prior = {d: dq(q(prior[d])) for d in prior}
    q_lik = {s: {d: dq(q(likelihood[s][d])) for d in likelihood[s]} for s in likelihood}
    return q_prior, q_lik, scale


def posterior_quantized(symptoms, q_prior, q_lik):
    """用量化后的参数做贝叶斯推断（演示量化对结果的影响）。"""
    symptoms = set(symptoms)
    num, Z = {}, 0.0
    for d in DISEASES:
        p = q_prior[d]
        for s in symptoms:
            p *= q_lik[s][d]
        num[d] = p
        Z += p
    if Z <= 0:
        return {d: 0.0 for d in DISEASES}
    return {d: num[d] / Z for d in DISEASES}


# ---------------------------------------------------------------------------
# 3. 知识蒸馏：用线性 softmax 学生模型模仿教师(BN)后验
# ---------------------------------------------------------------------------
class LinearStudent:
    """
    极简线性 softmax 学生（特征=6 症状指示, 输出=4 疾病 logits）。
    纯 Python 实现梯度下降，蒸馏目标是教师 BN 的 softmax 后验（软标签）。
    """

    def __init__(self, n_in: int, n_out: int, lr: float = 0.05):
        self.n_in, self.n_out = n_in, n_out
        self.lr = lr
        self.W = [[0.0] * n_out for _ in range(n_in)]
        self.b = [0.0] * n_out

    def _logits(self, x):
        return [sum(self.W[i][j] * x[i] for i in range(self.n_in)) + self.b[j]
                for j in range(self.n_out)]

    @staticmethod
    def _softmax(z):
        m = max(z)
        e = [math.exp(zi - m) for zi in z]
        s = sum(e)
        return [ei / s for ei in e]

    def predict_proba(self, x):
        return self._softmax(self._logits(x))

    def train(self, X, Y, epochs: int = 200):
        for _ in range(epochs):
            for x, y in zip(X, Y):
                p = self.predict_proba(x)
                # 交叉熵梯度: dW = x ⊗ (p - y)
                for j in range(self.n_out):
                    err = p[j] - y[j]
                    for i in range(self.n_in):
                        self.W[i][j] -= self.lr * err * x[i]
                    self.b[j] -= self.lr * err

    def param_bytes(self):
        """学生参数规模：权重 + 偏置，按 float32 计。"""
        return (self.n_in * self.n_out + self.n_out) * 4

    def top1(self, x):
        p = self.predict_proba(x)
        return DISEASES[max(range(len(p)), key=lambda j: p[j])]


# ---------------------------------------------------------------------------
# 4. 模型规模度量（用于"体积"对比）
# ---------------------------------------------------------------------------
def bn_param_bytes(full: bool = True):
    """贝叶斯网络参数规模（float32）：先验 + 似然表。"""
    n = len(PRIOR) + len(SYMPTOMS) * len(DISEASES)
    return n * 4 if full else n  # full=float32, 否则按"参数个数"


def rule_param_bytes(rules):
    """规则规模：每条规则 = 6bit 症状掩码 + 1 个 float(cf)。"""
    return len(rules) * (1 + 4)


def infer_latency_ms(fn, symptoms, repeats: int = 200):
    """实测单次推理时延（毫秒），取 repeats 次平均。"""
    import time
    # 预热
    for _ in range(20):
        fn(symptoms)
    t0 = time.perf_counter()
    for _ in range(repeats):
        fn(symptoms)
    return (time.perf_counter() - t0) / repeats * 1000.0


if __name__ == "__main__":
    qp, ql, sc = quantize_bn(PRIOR, LIKELIHOOD)
    print("量化 scale:", round(sc, 4))
    print("量化后后验(发热,咳嗽):", {k: round(v, 3) for k, v in posterior_quantized({"发热", "咳嗽"}, qp, ql).items()})
    pruned = prune_rules(RULES, 0.75)
    print("剪枝后规则数:", len(pruned), "->", [r["id"] for r in pruned])
