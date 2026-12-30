"""用训练集训练事实一致性对比打分器（选项-证据）。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    train = read_jsonl(PROC / "qa_sw_en_train.jsonl")
    dev = read_jsonl(PROC / "qa_sw_en_dev.jsonl")
    kb = read_jsonl(PROC / "kb_en.jsonl")
    emb = np.load(RESULTS / "bge_m3_embeddings.npz", allow_pickle=True)
    en_emb = emb["en_emb"]
    doc_links = list(emb["doc_links"])
    link_idx = {link: i for i, link in enumerate(doc_links)}
    opt_train = np.load(RESULTS / "bge_m3_options_train.npz", allow_pickle=True)["option_emb"]
    opt_dev = np.load(RESULTS / "bge_m3_options_dev.npz", allow_pickle=True)["option_emb"]
    qall = np.load(RESULTS / "bge_m3_queries_all.npz", allow_pickle=True)
    n_train = len(train)
    q_dev = qall["q_emb"][n_train:n_train + len(dev)]

    groups = []
    for i, row in enumerate(train):
        gold_doc = en_emb[link_idx[row["link"]]]
        opts = opt_train[i * 4:(i + 1) * 4]
        groups.append((opts * gold_doc, row["gold_index"]))
    print("train groups", len(groups))

    w = np.ones(en_emb.shape[1], dtype=np.float32)
    for epoch in range(30):
        grad = np.zeros_like(w)
        for X, gold in groups:
            s = X @ w
            s -= s.max()
            p = np.exp(s) / np.exp(s).sum()
            p[gold] -= 1.0
            grad += X.T @ p
        grad = grad / len(groups) + 0.01 * 2 * w
        w -= 0.005 * grad
        if (epoch + 1) % 10 == 0:
            print("epoch", epoch + 1, flush=True)

    def support(opt_emb, passages):
        return (opt_emb * w) @ passages.T

    for label, rows, opt, q in (("dev", dev, opt_dev, q_dev),):
        raw_ok = learned_ok = 0
        for i, row in enumerate(rows):
            top = np.argsort(-(q[i] @ en_emb.T))[:5]
            opts = opt[i * 4:(i + 1) * 4]
            raw = (opts @ en_emb[top].T).max(axis=1)
            learned = support(opts, en_emb[top]).max(axis=1)
            raw_ok += int(np.argmax(raw) == row["gold_index"])
            learned_ok += int(np.argmax(learned) == row["gold_index"])
        print(label, "raw_argmax_acc", round(raw_ok / len(rows), 3), "learned_argmax_acc", round(learned_ok / len(rows), 3))

    np.save(RESULTS / "fact_consistency_w.npy", w)
    out = {"method": "contrastive option-evidence scorer (InfoNCE, diagonal weights)", "train_queries": len(train)}
    (RESULTS / "fact_consistency_reranker.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
