"""在 dev 上分析事实一致性分支：选项支持度、阈值与纠错效果。"""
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
    dev = read_jsonl(PROC / "qa_sw_en_dev.jsonl")
    aya = read_jsonl(RESULTS / "aya_dev_baselines.jsonl")
    aya_cross = {r["qid"]: r for r in aya if r["system"] == "rag_cross"}
    emb = np.load(RESULTS / "bge_m3_embeddings.npz", allow_pickle=True)
    en_emb, sw_emb = emb["en_emb"], emb["sw_emb"]
    doc_links = list(emb["doc_links"])
    qall = np.load(RESULTS / "bge_m3_queries_all.npz", allow_pickle=True)
    n_train = len(read_jsonl(PROC / "qa_sw_en_train.jsonl"))
    q_dev = qall["q_emb"][n_train:n_train + len(dev)]
    opt = np.load(RESULTS / "bge_m3_options_dev.npz", allow_pickle=True)
    opt_emb = opt["option_emb"]

    rows = []
    for i, row in enumerate(dev):
        en_top = np.argsort(-(q_dev[i] @ en_emb.T))[:5]
        sw_top = np.argsort(-(q_dev[i] @ sw_emb.T))[:5]
        opts = opt_emb[i * 4:(i + 1) * 4]
        support_cross = (opts @ en_emb[en_top].T).max(axis=1)
        support_mono = (opts @ sw_emb[sw_top].T).max(axis=1)
        a = aya_cross[row["id"]]
        pred = a["pred_index"]
        rows.append({
            "qid": row["id"],
            "gold": row["gold_index"],
            "aya_pred": pred,
            "aya_correct": pred == row["gold_index"],
            "support_cross": support_cross,
            "support_mono": support_mono,
            "argmax_cross": int(np.argmax(support_cross)),
            "argmax_mono": int(np.argmax(support_mono)),
        })

    aya_acc = sum(r["aya_correct"] for r in rows) / len(rows)
    argmax_cross_acc = sum(r["argmax_cross"] == r["gold"] for r in rows) / len(rows)
    argmax_mono_acc = sum(r["argmax_mono"] == r["gold"] for r in rows) / len(rows)
    print("aya_cross_acc", round(aya_acc, 3))
    print("argmax_cross_acc", round(argmax_cross_acc, 3))
    print("argmax_mono_acc", round(argmax_mono_acc, 3))

    best = {"accuracy": -1}
    for t in [round(x / 100, 2) for x in range(0, 81, 2)]:
        corrected = []
        flags = []
        for r in rows:
            s = r["support_cross"][r["aya_pred"]]
            flagged = s < t
            flags.append(flagged)
            pred = r["argmax_cross"] if flagged else r["aya_pred"]
            corrected.append(pred == r["gold"])
        acc = sum(corrected) / len(rows)
        if acc > best["accuracy"]:
            best = {"threshold": t, "accuracy": round(acc, 3), "flag_rate": round(sum(flags) / len(rows), 3)}
        print("threshold", t, "accuracy", round(acc, 3), "flag_rate", round(sum(flags) / len(rows), 3))
    print("BEST", best)

    # 保存 dev 逐题支持度，便于之后画图/写案例
    out = []
    for r in rows:
        out.append({
            "qid": r["qid"],
            "gold": r["gold"],
            "aya_pred": r["aya_pred"],
            "aya_correct": r["aya_correct"],
            "support_cross": [round(float(x), 4) for x in r["support_cross"]],
            "support_mono": [round(float(x), 4) for x in r["support_mono"]],
            "argmax_cross": r["argmax_cross"],
            "argmax_mono": r["argmax_mono"],
        })
    (RESULTS / "fact_consistency_dev.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    (RESULTS / "fact_consistency_dev_summary.json").write_text(json.dumps({
        "aya_cross_accuracy": round(aya_acc, 3),
        "argmax_cross_accuracy": round(argmax_cross_acc, 3),
        "argmax_mono_accuracy": round(argmax_mono_acc, 3),
        "best_threshold": best,
    }, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
