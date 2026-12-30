"""在 bge-m3 向量上训练一个对角对比重排器（InfoNCE）。

说明：
- 输入是已经归一化的 query/document 向量；
- 打分形式 s(q,d)=sum_i w_i * q_i * d_i；
- w 从全 1（等价于原始余弦）开始，用训练集的 query + 正文档 + 难负文档做 InfoNCE；
- 只用验证集选模型，测试集不参与调参。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def retrieval_metrics(q_emb, en_emb, doc_links, rows, w=None):
    sim = q_emb @ en_emb.T if w is None else (q_emb * w) @ en_emb.T
    recalls = {1: 0, 5: 0, 10: 0}
    mrr = 0.0
    for i, row in enumerate(rows):
        gold = row["link"]
        order = np.argsort(-sim[i])
        ranked = [doc_links[j] for j in order[:10]]
        rank = ranked.index(gold) + 1 if gold in ranked else None
        for k in recalls:
            recalls[k] += int(rank is not None and rank <= k)
        if rank:
            mrr += 1.0 / rank
    n = len(rows)
    return {f"recall@{k}": round(v / n, 4) for k, v in recalls.items()} | {"mrr@10": round(mrr / n, 4)}


def main() -> None:
    docs = read_jsonl(PROC / "kb_en.jsonl")
    train = read_jsonl(PROC / "qa_sw_en_train.jsonl")
    dev = read_jsonl(PROC / "qa_sw_en_dev.jsonl")
    test = read_jsonl(PROC / "qa_sw_en_test.jsonl")

    emb = np.load(RESULTS / "bge_m3_embeddings.npz", allow_pickle=True)
    doc_emb = emb["en_emb"]
    doc_links = list(emb["doc_links"])
    qall = np.load(RESULTS / "bge_m3_queries_all.npz", allow_pickle=True)
    q_emb_all, split_all = qall["q_emb"], qall["splits"]
    # qall 顺序为 train/dev/test 拼接
    n_train, n_dev, n_test = len(train), len(dev), len(test)
    q_train = q_emb_all[:n_train]
    q_dev = q_emb_all[n_train:n_train + n_dev]
    q_test = q_emb_all[n_train + n_dev:]

    base_dev = retrieval_metrics(q_dev, doc_emb, doc_links, dev)
    base_test = retrieval_metrics(q_test, doc_emb, doc_links, test)
    print("baseline dev", json.dumps(base_dev, ensure_ascii=False))
    print("baseline test", json.dumps(base_test, ensure_ascii=False))

    # 构造训练 query 的正/难负样本（只用训练集）
    X_list = []
    links_to_idx = {link: i for i, link in enumerate(doc_links)}
    for i, row in enumerate(train):
        gold_idx = links_to_idx[row["link"]]
        sims = q_train[i] @ doc_emb.T
        order = np.argsort(-sims)
        negs = [j for j in order[:20] if j != gold_idx][:5]
        if not negs:
            continue
        # 正样本放第 0 位
        for j in [gold_idx] + negs:
            X_list.append((i, q_train[i] * doc_emb[j]))
    # 按 query 分组
    groups = {}
    for i, x in X_list:
        groups.setdefault(i, []).append(x)
    groups = [np.vstack(v) for v in groups.values() if len(v) >= 2]
    print("train groups", len(groups), flush=True)

    def train_w(lam: float, lr: float, epochs: int):
        w = np.ones(doc_emb.shape[1], dtype=np.float32)
        best = (None, None, -1.0)
        for epoch in range(epochs):
            grad_sum = np.zeros_like(w)
            for X in groups:
                scores = X @ w
                scores = scores - scores.max()
                p = np.exp(scores)
                p = p / p.sum()
                p[0] -= 1.0  # 正样本在索引 0
                grad_sum += X.T @ p
            grad = grad_sum / len(groups) + 2 * lam * w
            w -= lr * grad
            dev_m = retrieval_metrics(q_dev, doc_emb, doc_links, dev, w)
            if dev_m["recall@1"] > best[2]:
                best = (w.copy(), dev_m, dev_m["recall@1"])
            if (epoch + 1) % 5 == 0:
                print("epoch", epoch + 1, json.dumps(dev_m, ensure_ascii=False), flush=True)
        return best

    # 先给一个保守的设置，后面如果 dev 有提升再使用；不拿测试集调
    best_w, best_dev, _ = train_w(lam=0.01, lr=0.01, epochs=20)
    if best_w is None or best_dev["recall@1"] <= base_dev["recall@1"]:
        print("use baseline w=1")
        w = np.ones(doc_emb.shape[1], dtype=np.float32)
        dev_m = base_dev
    else:
        w = best_w
        dev_m = best_dev

    test_m = retrieval_metrics(q_test, doc_emb, doc_links, test, w)
    np.save(RESULTS / "contrastive_w.npy", w)
    out = {
        "method": "diagonal contrastive reranker on bge-m3",
        "train_queries": len(train),
        "dev": {"baseline": base_dev, "selected": dev_m},
        "test": {"baseline": base_test, "selected": test_m},
        "note": "w initialized to 1 (cosine); train InfoNCE with 5 hard negatives; dev selects; test reported once.",
    }
    (RESULTS / "contrastive_reranker.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
