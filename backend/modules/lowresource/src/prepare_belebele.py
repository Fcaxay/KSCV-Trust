"""把 Belebele 的 Swahili/English 两个文件整理成课程实验用的 RAG 数据。

输入：
  data/belebele/swh_Latn.jsonl
  data/belebele/eng_Latn.jsonl

输出：
  data/processed/qa_sw_en_train.jsonl
  data/processed/qa_sw_en_dev.jsonl
  data/processed/qa_sw_en_test.jsonl
  data/processed/kb_en.jsonl
  data/processed/kb_sw.jsonl
  data/processed/sample_10.jsonl
  data/processed/stats.json

注意：
  Belebele 官方是测试集。这里的 train/dev/test 是按 passage（link）重新切的
  课程小规模实验划分，不能和官方榜单分数直接比较。
"""
from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "belebele"
PROC = ROOT / "data" / "processed"
PROC.mkdir(parents=True, exist_ok=True)


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    sw_rows = read_jsonl(RAW / "swh_Latn.jsonl")
    en_rows = read_jsonl(RAW / "eng_Latn.jsonl")

    sw_by_key = {(r["link"], int(r["question_number"])): r for r in sw_rows}
    en_by_key = {(r["link"], int(r["question_number"])): r for r in en_rows}

    # 按 passage 切分，避免同一篇文章同时出现在训练集和测试集
    links = sorted({r["link"] for r in sw_rows})
    random.Random(42).shuffle(links)
    n = len(links)
    n_train = int(n * 0.70)
    n_dev = int(n * 0.15)
    split_of_link = {}
    for i, link in enumerate(links):
        if i < n_train:
            split_of_link[link] = "train"
        elif i < n_train + n_dev:
            split_of_link[link] = "dev"
        else:
            split_of_link[link] = "test"

    joined = []
    missing_english = 0
    key_mismatch = 0
    answer_mismatch = 0

    for key, sw in sorted(sw_by_key.items(), key=lambda x: (x[0][0], x[0][1])):
        en = en_by_key.get(key)
        if en is None:
            missing_english += 1
            continue

        sw_gold = int(sw["correct_answer_num"]) - 1
        en_gold = int(en["correct_answer_num"]) - 1
        if sw_gold != en_gold:
            answer_mismatch += 1

        # 保留两个语言的选项与答案，方便后续做事实校验和案例分析
        row = {
            "id": f"q{len(joined) + 1:04d}",
            "link": sw["link"],
            "question_number": int(sw["question_number"]),
            "split": split_of_link[sw["link"]],
            "question_sw": sw["question"],
            "options_sw": [sw[f"mc_answer{i}"] for i in range(1, 5)],
            "gold_index": sw_gold,
            "passage_sw": sw["flores_passage"],
            "question_en": en["question"],
            "options_en": [en[f"mc_answer{i}"] for i in range(1, 5)],
            "gold_index_en": en_gold,
            "passage_en": en["flores_passage"],
        }
        joined.append(row)

    # 检查 Swahili 的每个 key 都能在 English 找到
    for key in sw_by_key:
        if key not in en_by_key:
            key_mismatch += 1

    # 三个 split
    by_split = {"train": [], "dev": [], "test": []}
    for row in joined:
        by_split[row["split"]].append(row)
    for split in ("train", "dev", "test"):
        write_jsonl(PROC / f"qa_sw_en_{split}.jsonl", by_split[split])

    # 小样本，用于先跑通 10 题
    write_jsonl(PROC / "sample_10.jsonl", by_split["test"][:10])

    # 知识库：每篇 passage 只留一次
    seen_en = {}
    seen_sw = {}
    for row in joined:
        link = row["link"]
        if link not in seen_en:
            seen_en[link] = row["passage_en"]
        if link not in seen_sw:
            seen_sw[link] = row["passage_sw"]

    kb_en = [
        {"doc_id": f"d{i + 1:04d}", "link": link, "text": text}
        for i, (link, text) in enumerate(sorted(seen_en.items()))
    ]
    kb_sw = [
        {"doc_id": f"d{i + 1:04d}", "link": link, "text": text}
        for i, (link, text) in enumerate(sorted(seen_sw.items()))
    ]
    write_jsonl(PROC / "kb_en.jsonl", kb_en)
    write_jsonl(PROC / "kb_sw.jsonl", kb_sw)

    stats = {
        "source": "Belebele (swh_Latn + eng_Latn)",
        "n_swahili_questions": len(sw_rows),
        "n_english_questions": len(en_rows),
        "n_joined_questions": len(joined),
        "n_unique_passages": len(links),
        "missing_english": missing_english,
        "join_key_mismatch": key_mismatch,
        "answer_index_mismatches": answer_mismatch,
        "split_by_passage": {
            "train": n_train,
            "dev": n_dev,
            "test": n - n_train - n_dev,
        },
        "split_by_question": {
            "train": len(by_split["train"]),
            "dev": len(by_split["dev"]),
            "test": len(by_split["test"]),
        },
        "note": "Belebele is officially a test set; this is a course re-split by passage.",
    }
    (PROC / "stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print("first row keys:", list(joined[0].keys()))
    print("first row question:", joined[0]["question_sw"][:120])
    print("first row gold index:", joined[0]["gold_index"])


if __name__ == "__main__":
    main()
