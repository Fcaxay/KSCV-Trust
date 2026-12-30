"""测试集高资源上界：English question/options + English top5 passages。"""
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
            {"role": "system", "content": "You are a careful question answering assistant. Output only one letter: A, B, C, or D. Do not explain."},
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
    m = re.search(r"(?:answer)\s*[:：]?\s*\(?([ABCD])\)?", text, re.I)
    return m.group(1).upper() if m else None


def main() -> None:
    test = read_jsonl(PROC / "qa_sw_en_test.jsonl")
    kb = read_jsonl(PROC / "kb_en.jsonl")
    qall = np.load(RESULTS / "bge_m3_queries_all.npz", allow_pickle=True)
    n_train = len(read_jsonl(PROC / "qa_sw_en_train.jsonl"))
    n_dev = len(read_jsonl(PROC / "qa_sw_en_dev.jsonl"))
    q_test = qall["q_emb"][n_train + n_dev:]
    emb = np.load(RESULTS / "bge_m3_embeddings.npz", allow_pickle=True)
    en_emb = emb["en_emb"]

    rows = []
    for i, row in enumerate(test):
        top = np.argsort(-(q_test[i] @ en_emb.T))[:5]
        prompt = (
            "Use the following English passages to answer the English question.\n\n"
            + "Passages:\n" + "\n\n".join(f"[{k+1}] {kb[j]['text']}" for k, j in enumerate(top))
            + f"\n\nQuestion:\n{row['question_en']}\n\n"
            + f"Choices:\n(A) {row['options_en'][0]}\n(B) {row['options_en'][1]}\n"
            + f"(C) {row['options_en'][2]}\n(D) {row['options_en'][3]}\n"
        )
        answer, sec = ask(prompt)
        letter = parse_letter(answer)
        rows.append({
            "qid": row["id"], "gold_index": row["gold_index"], "pred_letter": letter,
            "correct": letter is not None and "ABCD".index(letter) == row["gold_index"],
            "answer": answer.strip(), "elapsed_sec": round(sec, 2),
        })
        if (i + 1) % 20 == 0:
            print(i + 1, "/", len(test), flush=True)

    acc = sum(r["correct"] for r in rows) / len(rows)
    out = {"n": len(rows), "accuracy": round(acc, 3)}
    (RESULTS / "aya_test_upper.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    (RESULTS / "aya_test_upper_summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
