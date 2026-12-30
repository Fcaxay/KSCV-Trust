"""检查选项-金标准证据的支持度与答案正确性的关系。"""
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
    emb = np.load(RESULTS / "bge_m3_embeddings.npz", allow_pickle=True)
    en_emb = emb["en_emb"]
    links = list(emb["doc_links"])
    link_idx = {l: i for i, l in enumerate(links)}
    for split, pred_file, opt_file, rows_file in (
        ("dev", "aya_dev_baselines.jsonl", "bge_m3_options_dev.npz", "qa_sw_en_dev.jsonl"),
        ("test", "aya_test_baselines.jsonl", "bge_m3_options_test.npz", "qa_sw_en_test.jsonl"),
    ):
        preds = read_jsonl(RESULTS / pred_file)
        pred_cross = {r["qid"]: r for r in preds if r["system"] == "rag_cross"}
        opt = np.load(RESULTS / opt_file, allow_pickle=True)["option_emb"]
        rows = read_jsonl(PROC / rows_file)
        print("---", split)
        # 这里只分析 rag_cross（预测文件里两个系统都有；native 没有对应文件时跳过）
        vals_c, vals_w = [], []
        n = 0
        for i, row in enumerate(rows):
            p = pred_cross.get(row["id"])
            if not p or p["pred_index"] is None:
                continue
            opt_e = opt[i * 4 + p["pred_index"]]
            gold_e = en_emb[link_idx[row["link"]]]
            score = float(opt_e @ gold_e)
            (vals_c if p["correct"] else vals_w).append(score)
            n += 1
        print("n", n, "correct", len(vals_c), "wrong", len(vals_w))
        print("mean correct", round(float(np.mean(vals_c)), 3), "mean wrong", round(float(np.mean(vals_w)), 3))
        print("median correct", round(float(np.median(vals_c)), 3), "median wrong", round(float(np.median(vals_w)), 3))


if __name__ == "__main__":
    main()
