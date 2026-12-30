"""把 train/dev/test 的 Swahili 问题全部用 bge-m3 编码，缓存到 npz。"""
from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def embed(text: str) -> np.ndarray:
    payload = {"model": "bge-m3", "input": text}
    req = urllib.request.Request(
        "http://localhost:11434/api/embed",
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
    return v / np.linalg.norm(v)


def main() -> None:
    all_q, all_links, all_splits = [], [], []
    for split in ("train", "dev", "test"):
        rows = read_jsonl(PROC / f"qa_sw_en_{split}.jsonl")
        print("embed", split, len(rows), flush=True)
        for i, row in enumerate(rows):
            all_q.append(embed(row["question_sw"]))
            all_links.append(row["link"])
            all_splits.append(split)
            if (i + 1) % 100 == 0:
                print(f"{split} {i+1}/{len(rows)}", flush=True)
    np.savez_compressed(
        RESULTS / "bge_m3_queries_all.npz",
        q_emb=np.vstack(all_q),
        links=np.array(all_links),
        splits=np.array(all_splits),
    )
    print("saved", RESULTS / "bge_m3_queries_all.npz")


if __name__ == "__main__":
    main()
