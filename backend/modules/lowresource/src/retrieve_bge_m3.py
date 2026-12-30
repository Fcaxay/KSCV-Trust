"""用本地 bge-m3 做跨语言/单语检索，先验证数据与检索指标。

依赖：本机 Ollama 正在运行，模型 bge-m3 已安装。
输出：
  results/bge_m3_retrieval.json
  results/bge_m3_retrieval_details.jsonl
  results/bge_m3_embeddings.npz
"""
from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)
OLLAMA = "http://localhost:11434"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def embed(text: str) -> np.ndarray:
    payload = {"model": "bge-m3", "input": text}
    req = urllib.request.Request(
        f"{OLLAMA}/api/embed",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    emb = data.get("embeddings", data.get("embedding"))
    if emb and isinstance(emb[0], list):
        emb = emb[0]
    v = np.asarray(emb, dtype=np.float32)
    norm = np.linalg.norm(v)
    return v / norm if norm else v


def embed_many(texts: list[str], label: str) -> np.ndarray:
    out = []
    t0 = time.perf_counter()
    for i, text in enumerate(texts):
        out.append(embed(text))
        if (i + 1) % 50 == 0:
            print(f"{label}: {i + 1}/{len(texts)}  {time.perf_counter() - t0:.1f}s", flush=True)
    return np.vstack(out)


def main() -> None:
    kb_en = read_jsonl(PROC / "kb_en.jsonl")
    kb_sw = read_jsonl(PROC / "kb_sw.jsonl")
    test = read_jsonl(PROC / "qa_sw_en_test.jsonl")

    # 文档一样多；保持相同顺序
    assert len(kb_en) == len(kb_sw)
    doc_links = [d["link"] for d in kb_en]
    print("docs", len(doc_links), "queries", len(test), flush=True)

    print("embedding queries ...", flush=True)
    q_emb = embed_many([r["question_sw"] for r in test], "query")
    print("embedding English KB ...", flush=True)
    en_emb = embed_many([d["text"] for d in kb_en], "en_doc")
    print("embedding Swahili KB ...", flush=True)
    sw_emb = embed_many([d["text"] for d in kb_sw], "sw_doc")

    np.savez_compressed(
        RESULTS / "bge_m3_embeddings.npz",
        q_emb=q_emb,
        en_emb=en_emb,
        sw_emb=sw_emb,
        q_links=np.array([r["link"] for r in test]),
        doc_links=np.array(doc_links),
    )

    details = []
    summary = {"model": "bge-m3", "n_docs": len(doc_links), "n_queries": len(test), "modes": {}}

    for mode, docs in (("cross_lingual", en_emb), ("monolingual", sw_emb)):
        sim = q_emb @ docs.T
        ranks = np.argsort(-sim, axis=1)
        recalls = {1: 0, 5: 0, 10: 0}
        mrr = 0.0
        for i, row in enumerate(test):
            gold = row["link"]
            ranked_links = [doc_links[j] for j in ranks[i, :10]]
            gold_rank = ranked_links.index(gold) + 1 if gold in ranked_links else None
            for k in recalls:
                recalls[k] += int(gold_rank is not None and gold_rank <= k)
            if gold_rank:
                mrr += 1.0 / gold_rank
            details.append({
                "mode": mode,
                "qid": row["id"],
                "gold_link": gold,
                "gold_rank": gold_rank,
                "top5": ranked_links[:5],
                "top5_scores": [round(float(sim[i, j]), 4) for j in ranks[i, :5]],
            })
        summary["modes"][mode] = {
            "recall@1": round(recalls[1] / len(test), 4),
            "recall@5": round(recalls[5] / len(test), 4),
            "recall@10": round(recalls[10] / len(test), 4),
            "mrr@10": round(mrr / len(test), 4),
        }

    (RESULTS / "bge_m3_retrieval.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (RESULTS / "bge_m3_retrieval_details.jsonl").open("w", encoding="utf-8") as f:
        for d in details:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
