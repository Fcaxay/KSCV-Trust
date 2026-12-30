"""Aya 在 dev 上跑 native / cross RAG / mono RAG，用于后续阈值选择。"""
from __future__ import annotations

import json
import re
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
MODEL = "aya-expanse:8b"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def ask(prompt: str) -> tuple[str, float]:
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": "You are a careful multilingual question answering assistant. Output only one letter: A, B, C, or D. Do not explain."},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "options": {"temperature": 0, "num_predict": 8, "num_ctx": 4096},
    }
    req = urllib.request.Request(
        "http://localhost:11434/api/chat",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=1800) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data.get("message", {}).get("content", ""), time.perf_counter() - t0


def parse_letter(text: str) -> str | None:
    text = text.strip()
    m = re.match(r"^\s*\(?([ABCD])\)?(?:\s|$|\.|:)", text, re.I)
    if m:
        return m.group(1).upper()
    m = re.search(r"(?:answer|jibu)\s*[:：]?\s*\(?([ABCD])\)?", text, re.I)
    return m.group(1).upper() if m else None


def main() -> None:
    dev = read_jsonl(PROC / "qa_sw_en_dev.jsonl")
    kb_en = read_jsonl(PROC / "kb_en.jsonl")
    kb_sw = read_jsonl(PROC / "kb_sw.jsonl")
    qall = np.load(RESULTS / "bge_m3_queries_all.npz", allow_pickle=True)
    n_train = len(read_jsonl(PROC / "qa_sw_en_train.jsonl"))
    n_dev = len(dev)
    q_emb = qall["q_emb"][n_train:n_train + n_dev]
    emb = np.load(RESULTS / "bge_m3_embeddings.npz", allow_pickle=True)
    en_emb, sw_emb = emb["en_emb"], emb["sw_emb"]
    doc_links = list(emb["doc_links"])

    out_path = RESULTS / "aya_dev_baselines.jsonl"
    out_path.write_text("", encoding="utf-8")
    results = []
    with out_path.open("a", encoding="utf-8") as f:
        for i, row in enumerate(dev):
            en_idx = np.argsort(-(q_emb[i] @ en_emb.T))[:5]
            sw_idx = np.argsort(-(q_emb[i] @ sw_emb.T))[:5]
            base = (
                f"Question:\n{row['question_sw']}\n\n"
                f"Choices:\n(A) {row['options_sw'][0]}\n(B) {row['options_sw'][1]}\n"
                f"(C) {row['options_sw'][2]}\n(D) {row['options_sw'][3]}\n"
            )
            prompts = {
                "native": "Answer the following Swahili multiple-choice question.\n\n" + base,
                "rag_cross": "Use the following English passages to answer the Swahili question.\n\n"
                + "Passages:\n" + "\n\n".join(f"[{k+1}] {kb_en[j]['text']}" for k, j in enumerate(en_idx))
                + "\n\n" + base,
                "rag_mono": "Use the following Swahili passages to answer the Swahili question.\n\n"
                + "Passages:\n" + "\n\n".join(f"[{k+1}] {kb_sw[j]['text']}" for k, j in enumerate(sw_idx))
                + "\n\n" + base,
            }
            for system, prompt in prompts.items():
                answer, sec = ask(prompt)
                letter = parse_letter(answer)
                item = {
                    "system": system, "qid": row["id"], "gold_index": row["gold_index"],
                    "gold_link": row["link"], "pred_letter": letter,
                    "pred_index": "ABCD".index(letter) if letter else None,
                    "correct": (letter is not None and "ABCD".index(letter) == row["gold_index"]),
                    "answer": answer.strip(), "elapsed_sec": round(sec, 2),
                    "top5_links": [doc_links[j] for j in en_idx],
                    "top5_links_sw": [doc_links[j] for j in sw_idx],
                }
                results.append(item)
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
                f.flush()
            if (i + 1) % 10 == 0:
                print(f"{i+1}/{len(dev)}", flush=True)

    summary = {}
    for system in ("native", "rag_cross", "rag_mono"):
        rows = [r for r in results if r["system"] == system]
        summary[system] = {
            "n": len(rows),
            "accuracy": round(sum(r["correct"] for r in rows) / len(rows), 3),
            "avg_sec": round(sum(r["elapsed_sec"] for r in rows) / len(rows), 2),
        }
    (RESULTS / "aya_dev_baseline_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
