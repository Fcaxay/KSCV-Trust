"""Aya dev 上的自我事实校验：检查上一次答案是否被证据支持，否则重选。"""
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
            {"role": "system", "content": "You are a careful multilingual fact-checking assistant. Output only one letter: A, B, C, or D. Do not explain."},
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
    kb = read_jsonl(PROC / "kb_en.jsonl")
    prev = {r["qid"]: r for r in read_jsonl(RESULTS / "aya_dev_baselines.jsonl") if r["system"] == "rag_cross"}
    qall = np.load(RESULTS / "bge_m3_queries_all.npz", allow_pickle=True)
    n_train = len(read_jsonl(PROC / "qa_sw_en_train.jsonl"))
    q_dev = qall["q_emb"][n_train:n_train + len(dev)]
    emb = np.load(RESULTS / "bge_m3_embeddings.npz", allow_pickle=True)
    en_emb = emb["en_emb"]

    out_path = RESULTS / "aya_dev_selfcheck.jsonl"
    out_path.write_text("", encoding="utf-8")
    rows = []
    with out_path.open("a", encoding="utf-8") as f:
        for i, row in enumerate(dev):
            top = np.argsort(-(q_dev[i] @ en_emb.T))[:5]
            old = prev[row["id"]]["pred_letter"]
            prompt = (
                "Use the following English passages. A previous answer is given. "
                "Check whether that answer is supported by the passages; if not, choose the best answer. "
                "Output only A, B, C, or D.\n\n"
                + "Passages:\n" + "\n\n".join(f"[{k+1}] {kb[j]['text']}" for k, j in enumerate(top))
                + f"\n\nQuestion:\n{row['question_sw']}\n\n"
                + f"Choices:\n(A) {row['options_sw'][0]}\n(B) {row['options_sw'][1]}\n"
                + f"(C) {row['options_sw'][2]}\n(D) {row['options_sw'][3]}\n"
                + f"\nPrevious answer: {old}\nRevised answer:"
            )
            answer, sec = ask(prompt)
            letter = parse_letter(answer)
            item = {
                "system": "selfcheck", "qid": row["id"], "gold_index": row["gold_index"],
                "old_letter": old, "pred_letter": letter,
                "pred_index": "ABCD".index(letter) if letter else None,
                "correct": (letter is not None and "ABCD".index(letter) == row["gold_index"]),
                "answer": answer.strip(), "elapsed_sec": round(sec, 2),
            }
            rows.append(item)
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
            f.flush()
            if (i + 1) % 10 == 0:
                print(f"{i+1}/{len(dev)}", flush=True)

    summary = {
        "selfcheck": {
            "n": len(rows),
            "accuracy": round(sum(r["correct"] for r in rows) / len(rows), 3),
            "avg_sec": round(sum(r["elapsed_sec"] for r in rows) / len(rows), 2),
        }
    }
    (RESULTS / "aya_dev_selfcheck_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
