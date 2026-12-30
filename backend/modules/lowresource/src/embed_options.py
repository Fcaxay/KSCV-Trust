"""编码 dev/test 的四个选项，供事实一致性分支使用。"""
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
    for split in ("dev", "test"):
        rows = read_jsonl(PROC / f"qa_sw_en_{split}.jsonl")
        arr, qids = [], []
        for i, row in enumerate(rows):
            for opt in row["options_sw"]:
                arr.append(embed(opt))
            qids.append(row["id"])
            if (i + 1) % 20 == 0:
                print(split, i + 1, "/", len(rows), flush=True)
        np.savez_compressed(
            RESULTS / f"bge_m3_options_{split}.npz",
            option_emb=np.vstack(arr),
            qids=np.array(qids),
        )
        print("saved", split, np.vstack(arr).shape, flush=True)


if __name__ == "__main__":
    main()
