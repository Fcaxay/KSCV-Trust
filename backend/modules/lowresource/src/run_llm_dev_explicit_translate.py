"""诊断：先让 Aya 把问题/选项翻译成英文，再用英文证据回答（20 条 dev）。"""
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
            {"role": "system", "content": "You are a careful multilingual assistant. Output only the requested text."},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "options": {"temperature": 0, "num_predict": 256, "num_ctx": 4096},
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
    dev = read_jsonl(PROC / "qa_sw_en_dev.jsonl")[:20]
    kb = read_jsonl(PROC / "kb_en.jsonl")
    qall = np.load(RESULTS / "bge_m3_queries_all.npz", allow_pickle=True)
    n_train = len(read_jsonl(PROC / "qa_sw_en_train.jsonl"))
    q_dev = qall["q_emb"][n_train:n_train + 20]
    emb = np.load(RESULTS / "bge_m3_embeddings.npz", allow_pickle=True)
    en_emb = emb["en_emb"]

    rows = []
    for i, row in enumerate(dev):
        top = np.argsort(-(q_dev[i] @ en_emb.T))[:5]
        trans_prompt = (
            "Translate the following Swahili question and choices into English. Keep the option order. "
            "Output only:\nQ: ...\nA: ...\nB: ...\nC: ...\nD: ...\n\n"
            f"Question: {row['question_sw']}\n"
            f"A: {row['options_sw'][0]}\nB: {row['options_sw'][1]}\n"
            f"C: {row['options_sw'][2]}\nD: {row['options_sw'][3]}"
        )
        translation, sec1 = ask(trans_prompt)
        answer_prompt = (
            "Use the English passage and the translated question/choices below. "
            "Output only A, B, C, or D.\n\n"
            + "Passage:\n" + "\n\n".join(kb[j]["text"] for j in top)
            + "\n\n" + translation
        )
        answer, sec2 = ask(answer_prompt)
        letter = parse_letter(answer)
        rows.append({
            "qid": row["id"], "gold_index": row["gold_index"], "translation": translation[:500],
            "pred_letter": letter, "correct": letter is not None and "ABCD".index(letter) == row["gold_index"],
            "answer": answer.strip(), "sec": round(sec1 + sec2, 2),
        })
        print(i + 1, letter, row["gold_index"], round(sec1 + sec2, 1), flush=True)

    acc = sum(r["correct"] for r in rows) / len(rows)
    (RESULTS / "aya_dev_explicit_translate20.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    (RESULTS / "aya_dev_explicit_translate20_summary.json").write_text(
        json.dumps({"n": len(rows), "accuracy": round(acc, 3)}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("accuracy", round(acc, 3))


if __name__ == "__main__":
    main()
