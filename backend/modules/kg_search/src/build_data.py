# -*- coding: utf-8 -*-
"""构建知识图谱与多跳问答数据集，并做可回答性 / 唯一性校验。"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kg_data  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

REV_SUFFIX = "^"


def load_graph() -> Tuple[Dict[str, Dict], List[Dict]]:
    entities = {e["id"]: dict(e) for e in kg_data.build_entities()}
    triples = kg_data.build_triples()

    # 为实体补充主题画像：机构/城市/国家/奖项从关联实体聚合，供启发式做弱语义匹配。
    topic_union: Dict[str, set] = defaultdict(set)
    for e in entities.values():
        for t in e.get("topics", []):
            topic_union[e["id"]].add(t)

    # 研究者 -> 机构 的领域向上聚合；论文 -> 作者 的领域也聚合到论文。
    for _ in range(2):
        for tr in triples:
            h, r, t = tr["head"], tr["relation"], tr["tail"]
            if r in ("affiliated_with", "located_in", "won_award", "authored", "published_in"):
                topic_union[t] |= topic_union[h]

    for eid, topics in topic_union.items():
        if topics:
            entities[eid]["topics"] = sorted(topics)
    return entities, triples


def adjacency(triples: Iterable[Dict]) -> Dict[str, List[Tuple[str, str]]]:
    adj: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    for tr in triples:
        adj[tr["head"]].append((tr["relation"], tr["tail"]))
        adj[tr["tail"]].append((tr["relation"] + REV_SUFFIX, tr["head"]))
    for k in adj:
        adj[k] = sorted(set(adj[k]))
    return adj


def constraint_ok(entity: Dict, attr: str, value) -> bool:
    if attr == "year":
        return entity.get("year") == value
    if attr == "venue":
        return entity.get("venue") == value
    if attr == "award_name":
        return any(value == a for a in entity.get("award_names", []))
    if attr == "topic":
        return value in entity.get("topics", [])
    if attr == "institution":
        return entity.get("institution") == value
    if attr == "city":
        return entity.get("city") == value
    if attr == "country":
        return entity.get("country") == value
    raise ValueError("unknown constraint attr: %s" % attr)


def entity_constraints_ok(entity: Dict, constraints: List[Dict], depth: int) -> bool:
    for c in constraints:
        if c["depth"] == depth and not constraint_ok(entity, c["attr"], c["value"]):
            return False
    return True


def enumerate_paths(start: str, chain: List[str], adj, max_paths: int = 20000):
    """按关系链精确枚举所有路径（只用于数据校验，不参与搜索）。"""
    results = []

    def dfs(node, i, path, rels):
        if len(results) >= max_paths:
            return
        if i == len(chain):
            results.append((node, list(path), list(rels)))
            return
        rel = chain[i]
        for r, nxt in adj.get(node, []):
            if r != rel or nxt in path:
                continue
            path.append(nxt)
            rels.append(r)
            dfs(nxt, i + 1, path, rels)
            rels.pop()
            path.pop()

    dfs(start, 0, [start], [])
    return results


# ---------------------------------------------------------------------------
# 30 道题：2 跳 10 道、3 跳 10 道、4 跳 10 道
# 每条 chain 是关系序列；"rel^" 表示反向边。
# constraints 的 depth 指走完 depth 条边后到达的实体（起点为 0）。
# ---------------------------------------------------------------------------
QUESTION_SPECS = [
    # ---------------- 2 跳 ----------------
    dict(id="q01", level=2, start="r01", chain=["affiliated_with", "located_in"],
         answer_type="city", constraints=[],
         text="约书亚·本吉奥所在的大学位于哪座城市？"),
    dict(id="q02", level=2, start="p01", chain=["published_in", "has_field"],
         answer_type="topic", constraints=[],
         text="论文《Attention Is All You Need》发表的会议主要关注哪个领域？"),
    dict(id="q03", level=2, start="r06", chain=["authored", "published_in"],
         answer_type="venue", constraints=[dict(depth=1, attr="year", value=2016)],
         text="何恺明在 2016 年发表的 ResNet 论文发表在哪个会议？"),
    dict(id="q04", level=2, start="t05", chain=["has_topic^", "published_in"],
         answer_type="venue", constraints=[dict(depth=1, attr="year", value=2014)],
         text="知识图谱领域 2014 年发表的 TransH 论文发表在哪个会议？"),
    dict(id="q05", level=2, start="r04", chain=["authored", "published_in"],
         answer_type="venue", constraints=[dict(depth=1, attr="year", value=2015)],
         text="李飞飞 2015 年发表的视觉语义对齐论文发表在哪个会议？"),
    dict(id="q06", level=2, start="a07", chain=["won_award^", "affiliated_with"],
         answer_type="institution", constraints=[],
         text="获得 2017 年国家自然科学奖的学者任职于哪所大学？"),
    dict(id="q07", level=2, start="p13", chain=["published_in", "has_field"],
         answer_type="topic", constraints=[],
         text="论文《Deep Learning》发表的期刊主要关注哪个领域？"),
    dict(id="q08", level=2, start="r09", chain=["research_area", "has_topic^"],
         answer_type="paper", constraints=[dict(depth=2, attr="year", value=2016)],
         text="张钹研究的领域中，2016 年发表的论文是哪一篇？"),
    dict(id="q09", level=2, start="p02", chain=["cites", "published_in"],
         answer_type="venue", constraints=[],
         text="ResNet 论文引用的 ImageNet 论文发表在哪个会议？"),
    dict(id="q10", level=2, start="r06", chain=["affiliated_with", "located_in"],
         answer_type="city", constraints=[],
         text="何恺明所在的微软亚洲研究院位于哪座城市？"),

    # ---------------- 3 跳 ----------------
    dict(id="q11", level=3, start="r02", chain=["advised_by^", "authored", "published_in"],
         answer_type="venue", constraints=[dict(depth=1, attr="award_name", value="图灵奖")],
         text="杰弗里·辛顿的学生中，获得图灵奖的那位，其论文发表在哪个期刊？"),
    dict(id="q12", level=3, start="r02", chain=["authored", "published_in", "has_field"],
         answer_type="topic", constraints=[dict(depth=1, attr="year", value=2015)],
         text="杰弗里·辛顿 2015 年参与撰写的《Deep Learning》发表的期刊关注什么领域？"),
    dict(id="q13", level=3, start="r13", chain=["authored", "published_in", "has_field"],
         answer_type="topic", constraints=[dict(depth=1, attr="year", value=2017)],
         text="伊利亚·苏茨克维 2017 年参与撰写的 Transformer 论文发表的会议关注什么领域？"),
    dict(id="q14", level=3, start="p09", chain=["cites", "published_in", "has_field"],
         answer_type="topic", constraints=[],
         text="TransH 论文引用的 TransE 论文发表的会议关注什么领域？"),
    dict(id="q15", level=3, start="r04", chain=["authored", "published_in", "has_field"],
         answer_type="topic", constraints=[dict(depth=1, attr="year", value=2015),
                                           dict(depth=1, attr="venue", value="v04")],
         text="李飞飞 2015 年发表在 CVPR 的论文，该会议主要关注什么领域？"),
    dict(id="q16", level=3, start="t05", chain=["has_topic^", "published_in", "has_field"],
         answer_type="topic", constraints=[dict(depth=1, attr="year", value=2014)],
         text="知识图谱领域 2014 年发表的论文，其会议主要关注什么领域？"),
    dict(id="q17", level=3, start="r09", chain=["research_area", "has_topic^", "published_in"],
         answer_type="venue", constraints=[dict(depth=2, attr="year", value=2016)],
         text="张钹研究的领域中，2016 年发表的论文发表在哪个会议？"),
    dict(id="q18", level=3, start="p27", chain=["cites", "published_in", "has_field"],
         answer_type="topic", constraints=[],
         text="图神经网络综述引用的论文发表的会议主要关注什么领域？"),
    dict(id="q19", level=3, start="r12", chain=["authored", "published_in", "has_field"],
         answer_type="topic", constraints=[dict(depth=1, attr="year", value=2019)],
         text="克里斯托弗·曼宁 2019 年参与撰写的 BERT 论文发表的会议关注什么领域？"),
    dict(id="q20", level=3, start="p10", chain=["cites", "published_in", "has_field"],
         answer_type="topic", constraints=[],
         text="CLIP 论文引用的 ImageNet 论文发表的会议关注什么领域？"),

    # ---------------- 4 跳 ----------------
    dict(id="q21", level=4, start="r02",
         chain=["advised_by^", "affiliated_with", "located_in", "located_in"],
         answer_type="country", constraints=[dict(depth=1, attr="award_name", value="图灵奖")],
         text="杰弗里·辛顿的学生中，获得图灵奖的那位所在大学位于哪个国家？"),
    dict(id="q22", level=4, start="r02",
         chain=["advised_by^", "authored", "published_in", "has_field"],
         answer_type="topic", constraints=[dict(depth=2, attr="year", value=2020)],
         text="辛顿的学生中，2020 年发表 GPT-3 论文的那位，该论文发表的会议关注什么领域？"),
    dict(id="q23", level=4, start="v01",
         chain=["has_field", "research_area^", "affiliated_with", "located_in"],
         answer_type="city", constraints=[dict(depth=2, attr="award_name", value="图灵奖")],
         text="NeurIPS 关注的机器学习领域中，获得图灵奖的学者任职的大学位于哪座城市？"),
    dict(id="q24", level=4, start="p02",
         chain=["cites", "authored^", "affiliated_with", "located_in"],
         answer_type="city", constraints=[dict(depth=2, attr="award_name", value="图灵奖")],
         text="ResNet 引用的 ImageNet 论文作者中，获得图灵奖的那位任职的大学位于哪座城市？"),
    dict(id="q25", level=4, start="r27",
         chain=["authored", "cites", "published_in", "has_field"],
         answer_type="topic", constraints=[dict(depth=1, attr="year", value=2022)],
         text="杰森·魏 2022 年的思维链论文引用的 GPT-3 论文发表在哪个会议，该会议关注什么领域？"),
    dict(id="q26", level=4, start="r25",
         chain=["authored", "cites", "authored^", "affiliated_with"],
         answer_type="institution", constraints=[dict(depth=1, attr="year", value=2014),
                                                 dict(depth=3, attr="award_name", value="图灵奖")],
         text="王振 2014 年的 TransH 论文引用的论文作者中，获得图灵奖的那位任职于哪所大学？"),
    dict(id="q27", level=4, start="r09",
         chain=["authored", "cites", "published_in", "has_field"],
         answer_type="topic", constraints=[dict(depth=1, attr="year", value=2020)],
         text="张钹 2020 年参与撰写的可信 AI 综述引用的可解释 AI 综述发表在哪个会议，该会议关注什么领域？"),
    dict(id="q28", level=4, start="r04",
         chain=["authored", "cites", "published_in", "has_field"],
         answer_type="topic", constraints=[dict(depth=1, attr="year", value=2015)],
         text="李飞飞 2015 年的视觉语义论文引用的 ImageNet 论文发表在哪个会议，该会议关注什么领域？"),
    dict(id="q29", level=4, start="p27",
         chain=["cites", "authored^", "affiliated_with", "located_in"],
         answer_type="city", constraints=[dict(depth=2, attr="institution", value="i11")],
         text="图神经网络综述引用的论文作者中，在 DeepMind 工作的那位所在机构位于哪座城市？"),
    dict(id="q30", level=4, start="r01",
         chain=["advised_by^", "authored", "published_in", "has_field"],
         answer_type="topic", constraints=[dict(depth=2, attr="year", value=2015)],
         text="约书亚·本吉奥的学生中，2015 年发表神经机器翻译论文的那位，该论文发表的会议关注什么领域？"),
]

# 主题提示：用于启发式中的弱语义特征（不是答案泄漏）。
TOPIC_HINTS = {
    "q01": ["t01", "t07"], "q02": ["t04", "t01"], "q03": ["t03", "t01"],
    "q04": ["t05", "t17"], "q05": ["t03", "t08"], "q06": ["t12", "t13"],
    "q07": ["t01", "t12"], "q08": ["t13", "t09"], "q09": ["t03", "t01"],
    "q10": ["t03", "t01"],
    "q11": ["t01", "t12"], "q12": ["t01", "t12"], "q13": ["t04", "t01"],
    "q14": ["t05", "t17"], "q15": ["t03", "t08"], "q16": ["t05", "t17"],
    "q17": ["t13", "t09"], "q18": ["t06", "t05"], "q19": ["t04", "t01"],
    "q20": ["t08", "t03"],
    "q21": ["t01", "t12"], "q22": ["t04", "t07"], "q23": ["t12", "t01"],
    "q24": ["t03", "t01"], "q25": ["t04", "t16"], "q26": ["t05", "t17"],
    "q27": ["t13", "t09"], "q28": ["t03", "t08"], "q29": ["t06", "t05"],
    "q30": ["t05", "t17"],
}

SPLITS = {
    "train": ["q01", "q02", "q03", "q04", "q05", "q11", "q12", "q13", "q14", "q15",
              "q21", "q22", "q23", "q24"],
    "val": ["q06", "q07", "q16", "q17", "q18", "q25", "q26", "q27"],
    "test": ["q08", "q09", "q10", "q19", "q20", "q28", "q29", "q30"],
}


def main():
    entities, triples = load_graph()
    adj = adjacency(triples)

    # 补充奖项名到研究者，便于约束检查。
    award_names = {a["id"]: a["award_name"] for a in entities.values() if a["type"] == "award"}
    for e in entities.values():
        if e["type"] == "researcher":
            e["award_names"] = [award_names[a] for a in e.get("awards", []) if a in award_names]

    questions = []
    errors = []

    for spec in QUESTION_SPECS:
        paths = enumerate_paths(spec["start"], spec["chain"], adj)
        valid = []
        for terminal, path, rels in paths:
            ent = entities[terminal]
            if ent["type"] != spec["answer_type"]:
                continue
            ok = True
            for depth, node in enumerate(path):
                if not entity_constraints_ok(entities[node], spec["constraints"], depth):
                    ok = False
                    break
            if ok:
                valid.append((terminal, path, rels))

        answers = sorted({v[0] for v in valid})
        if len(answers) != 1:
            errors.append((spec["id"], len(answers), answers[:8],
                           sorted({v[0] for v in paths})[:8]))
            continue
        terminal, path, rels = valid[0]
        chain_types = [entities[n]["type"] for n in path[1:]]
        q = dict(
            id=spec["id"], text=spec["text"], level=spec["level"],
            start=spec["start"], hops=len(spec["chain"]), chain=spec["chain"],
            answer=terminal, answer_name=entities[terminal]["name"],
            answer_type=spec["answer_type"], chain_types=chain_types,
            constraints=spec["constraints"], topic_hint=TOPIC_HINTS[spec["id"]],
            gold_path=path, gold_relations=rels,
        )
        for split, ids in SPLITS.items():
            if spec["id"] in ids:
                q["split"] = split
        if "split" not in q:
            errors.append((spec["id"], "no split", None, None))
        questions.append(q)

    if errors:
        print("数据校验失败：")
        for e in errors:
            print("  ", e)
        raise SystemExit(1)

    DATA.mkdir(parents=True, exist_ok=True)
    with open(DATA / "kg.json", "w", encoding="utf-8") as f:
        json.dump({"entities": list(entities.values()), "triples": triples},
                  f, ensure_ascii=False, indent=2)
    with open(DATA / "questions.json", "w", encoding="utf-8") as f:
        json.dump(questions, f, ensure_ascii=False, indent=2)

    print("OK")
    print("实体:", len(entities), Counter(e["type"] for e in entities.values()))
    print("三元组:", len(triples), Counter(t["relation"] for t in triples))
    print("问题:", len(questions), Counter(q["level"] for q in questions),
          Counter(q["split"] for q in questions))
    for q in questions:
        print("%s [%d跳/%s] %s -> %s (%s)" % (
            q["id"], q["hops"], q["split"], q["text"][:36],
            q["answer_name"], q["answer_type"]))


if __name__ == "__main__":
    main()
