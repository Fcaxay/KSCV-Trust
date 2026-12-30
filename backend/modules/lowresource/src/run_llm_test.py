"""用 Aya 跑测试集的 native 与 cross-lingual RAG 基线。"""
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
    if m:
        return m.group(1).upper()
    return None


def main() -> None:
    test = read_jsonl(PROC / "qa_sw_en_test.jsonl")
    kb_en = read_jsonl(PROC / "kb_en.jsonl")
    emb = np.load(RESULTS / "bge_m3_embeddings.npz", allow_pickle=True)
    q_emb, doc_emb = emb["q_emb"], emb["en_emb"]
    doc_links = list(emb["doc_links"])

    out_path = RESULTS / "aya_test_baselines.jsonl"
    out_path.write_text("", encoding="utf-8")
    results = []
    with out_path.open("a", encoding="utf-8") as f:
        for i, row in enumerate(test):
            sim = q_emb[i] @ doc_emb.T
            top_idx = np.argsort(-sim)[:5]
            top_links = [doc_links[j] for j in top_idx]
            top_passages = [kb_en[j]["text"] for j in top_idx]

            base = (
                f"Question:\n{row['question_sw']}\n\n"
                f"Choices:\n(A) {row['options_sw'][0]}\n(B) {row['options_sw'][1]}\n"
                f"(C) {row['options_sw'][2]}\n(D) {row['options_sw'][3]}\n"
            )
            prompts = {
                "native": "Answer the following Swahili multiple-choice question.\n\n" + base,
                "rag_cross": "Use the following English passages to answer the Swahili question.\n\n"
                + "Passages:\n" + "\n\n".join(f"[{k+1}] {p}" for k, p in enumerate(top_passages))
                + "\n\n" + base,
            }
            for system, prompt in prompts.items():
                answer, sec = ask(prompt)
                letter = parse_letter(answer)
                item = {
                    "system": system,
                    "qid": row["id"],
                    "gold_index": row["gold_index"],
                    "gold_link": row["link"],
                    "pred_letter": letter,
                    "pred_index": "ABCD".index(letter) if letter else None,
                    "correct": (letter is not None and "ABCD".index(letter) == row["gold_index"]),
                    "answer": answer.strip(),
                    "elapsed_sec": round(sec, 2),
                    "top5_links": top_links,
                }
                results.append(item)
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
                f.flush()
            if (i + 1) % 10 == 0:
                print(f"{i + 1}/{len(test)}", flush=True)

    summary = {}
    for system in ("native", "rag_cross"):
        rows = [r for r in results if r["system"] == system]
        summary[system] = {
            "n": len(rows),
            "accuracy": round(sum(r["correct"] for r in rows) / len(rows), 3),
            "avg_sec": round(sum(r["elapsed_sec"] for r in rows) / len(rows), 2),
            "parse_failures": sum(r["pred_letter"] is None for r in rows),
        }
    (RESULTS / "aya_test_baseline_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
