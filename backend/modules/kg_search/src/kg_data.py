# -*- coding: utf-8 -*-
"""AI 学术领域知识图谱（半合成教学数据）的原始记录。

数据以真实的人工智能学术共同体为蓝本，但为了课程实验的规模与可控性，
对部分论文作者、机构、获奖信息做了简化或合成。报告与 README 中明确标注。
"""
from __future__ import annotations

from typing import Dict, List

# ---------------------------------------------------------------------------
# 实体
# ---------------------------------------------------------------------------
TOPICS = [
    ("t01", "深度学习"), ("t02", "强化学习"), ("t03", "计算机视觉"),
    ("t04", "自然语言处理"), ("t05", "知识图谱"), ("t06", "图神经网络"),
    ("t07", "生成模型"), ("t08", "多模态"), ("t09", "可解释AI"),
    ("t10", "联邦学习"), ("t11", "因果推断"), ("t12", "机器学习"),
    ("t13", "人工智能"), ("t14", "数据挖掘"), ("t15", "综合科学"),
    ("t16", "推理"), ("t17", "表示学习"), ("t18", "AI伦理"),
]

COUNTRIES = [
    ("y01", "中国"), ("y02", "美国"), ("y03", "加拿大"), ("y04", "英国"),
]

CITIES = [
    ("c01", "北京", "y01"), ("c02", "南京", "y01"),
    ("c03", "帕洛阿尔托", "y02"), ("c04", "剑桥", "y02"),
    ("c05", "多伦多", "y03"), ("c06", "蒙特利尔", "y03"),
    ("c07", "纽约", "y02"), ("c08", "山景城", "y02"),
    ("c09", "伦敦", "y04"), ("c10", "伯克利", "y02"),
    ("c11", "洛杉矶", "y02"), ("c12", "旧金山", "y02"),
    ("c13", "埃德蒙顿", "y03"), ("c14", "阿默斯特", "y02"),
]

INSTITUTIONS = [
    ("i01", "清华大学", "c01", "y01"),
    ("i02", "北京大学", "c01", "y01"),
    ("i03", "南京大学", "c02", "y01"),
    ("i04", "斯坦福大学", "c03", "y02"),
    ("i05", "麻省理工学院", "c04", "y02"),
    ("i06", "多伦多大学", "c05", "y03"),
    ("i07", "蒙特利尔大学", "c06", "y03"),
    ("i08", "纽约大学", "c07", "y02"),
    ("i09", "微软亚洲研究院", "c01", "y01"),
    ("i10", "谷歌研究院", "c08", "y02"),
    ("i11", "DeepMind", "c09", "y04"),
    ("i12", "加州大学伯克利分校", "c10", "y02"),
    ("i13", "加州大学洛杉矶分校", "c11", "y02"),
    ("i14", "OpenAI", "c12", "y02"),
    ("i15", "阿尔伯塔大学", "c13", "y03"),
    ("i16", "马萨诸塞大学", "c14", "y02"),
]

VENUES = [
    ("v01", "NeurIPS", "t12"), ("v02", "ICML", "t12"), ("v03", "ICLR", "t12"),
    ("v04", "CVPR", "t03"), ("v05", "ICCV", "t03"), ("v06", "ACL", "t04"),
    ("v07", "AAAI", "t13"), ("v08", "IJCAI", "t13"), ("v09", "KDD", "t14"),
    ("v10", "Nature", "t15"), ("v11", "TPAMI", "t03"), ("v12", "JMLR", "t12"),
    ("v13", "Science", "t15"), ("v14", "IEEE Intelligent Systems", "t13"),
]

AWARDS = [
    ("a01", "2018年图灵奖", "图灵奖", 2018),
    ("a02", "2011年图灵奖", "图灵奖", 2011),
    ("a03", "2024年图灵奖", "图灵奖", 2024),
    ("a04", "2016年斯隆研究奖", "斯隆研究奖", 2016),
    ("a05", "2014年斯隆研究奖", "斯隆研究奖", 2014),
    ("a06", "2018年马尔奖", "马尔奖", 2018),
    ("a07", "2017年国家自然科学奖", "国家自然科学奖", 2017),
    ("a08", "2015年国家自然科学奖", "国家自然科学奖", 2015),
    ("a09", "2020年ACL最佳论文奖", "ACL最佳论文奖", 2020),
    ("a10", "2021年麦克阿瑟奖", "麦克阿瑟奖", 2021),
]

# 研究者：id, 姓名, 机构, 研究领域, 获奖, 导师
RESEARCHERS = [
    ("r01", "约书亚·本吉奥", "i07", ["t01", "t07", "t05"], ["a01"], None),
    ("r02", "杰弗里·辛顿", "i06", ["t01", "t12"], ["a01"], None),
    ("r03", "杨立昆", "i08", ["t01", "t03"], ["a01"], "r02"),
    ("r04", "李飞飞", "i04", ["t03", "t08"], ["a04"], None),
    ("r05", "吴恩达", "i04", ["t12", "t01"], ["a05"], None),
    ("r06", "何恺明", "i09", ["t03", "t01"], ["a06"], "r07"),
    ("r07", "孙剑", "i09", ["t03"], [], None),
    ("r08", "周志华", "i03", ["t12", "t13"], ["a07"], None),
    ("r09", "张钹", "i01", ["t13", "t09"], ["a08"], None),
    ("r10", "朱迪亚·珀尔", "i13", ["t11", "t13"], ["a02"], None),
    ("r11", "斯图尔特·罗素", "i12", ["t13", "t18"], [], None),
    ("r12", "克里斯托弗·曼宁", "i04", ["t04", "t01"], ["a09"], None),
    ("r13", "伊利亚·苏茨克维", "i14", ["t01", "t07"], [], "r02"),
    ("r14", "德米斯·哈萨比斯", "i11", ["t02", "t13"], [], None),
    ("r15", "理查德·萨顿", "i15", ["t02"], ["a03"], None),
    ("r16", "安德鲁·巴托", "i16", ["t02"], ["a03"], None),
    ("r17", "凯特·克劳福德", "i08", ["t18", "t08"], ["a10"], None),
    ("r18", "阿希什·瓦斯瓦尼", "i10", ["t04", "t01"], [], None),
    ("r19", "诺姆·沙泽尔", "i10", ["t04", "t01"], [], None),
    ("r20", "亚历克斯·克里热夫斯基", "i06", ["t03", "t01"], [], "r02"),
    ("r21", "伊恩·古德费洛", "i07", ["t07", "t01"], [], "r01"),
    ("r22", "雅各布·德夫林", "i10", ["t04"], [], None),
    ("r23", "彼得·韦利奇科维奇", "i11", ["t06", "t01"], [], None),
    ("r24", "安托万·博尔德", "i07", ["t05", "t17"], [], "r01"),
    ("r25", "王振", "i01", ["t05", "t17"], [], "r09"),
    ("r26", "亚历克·拉德福德", "i14", ["t08", "t03"], [], None),
    ("r27", "杰森·魏", "i10", ["t04", "t16"], [], None),
    ("r28", "帕特里克·刘易斯", "i10", ["t04", "t05"], [], None),
    ("r29", "乔纳森·何", "i12", ["t07", "t03"], [], None),
    ("r30", "迪米特里·巴赫达瑙", "i07", ["t04", "t01"], [], "r01"),
    ("r31", "沃尔科·姆尼赫", "i11", ["t02", "t01"], [], None),
    ("r32", "蒂姆·米勒", "i05", ["t09", "t13"], [], None),
    ("r33", "张强", "i02", ["t10", "t12"], [], None),
    ("r34", "李航", "i01", ["t04", "t05"], [], "r09"),
    ("r35", "王海峰", "i01", ["t04", "t13"], [], None),
]

# 论文：id, 标题, 年份, 会议/期刊, 主题, 作者, 引用
PAPERS = [
    ("p01", "Attention Is All You Need", 2017, "v01", ["t04", "t01"], ["r18", "r19", "r13"], []),
    ("p02", "Deep Residual Learning for Image Recognition", 2016, "v04", ["t03", "t01"], ["r06", "r07"], ["p03"]),
    ("p03", "ImageNet Classification with Deep Convolutional Neural Networks", 2012, "v01", ["t03", "t01"], ["r20", "r13", "r02"], []),
    ("p04", "Generative Adversarial Networks", 2014, "v01", ["t07", "t01"], ["r21", "r01"], []),
    ("p05", "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding", 2019, "v06", ["t04", "t01"], ["r22", "r12"], ["p01"]),
    ("p06", "Language Models are Few-Shot Learners", 2020, "v01", ["t04", "t07"], ["r13", "r26"], ["p05"]),
    ("p07", "Graph Attention Networks", 2018, "v03", ["t06", "t01"], ["r23", "r01"], ["p02"]),
    ("p08", "Translating Embeddings for Modeling Multi-relational Data", 2013, "v01", ["t05", "t17"], ["r24", "r01"], []),
    ("p09", "Knowledge Graph Embedding by Translating on Hyperplanes", 2014, "v07", ["t05", "t17"], ["r25"], ["p08"]),
    ("p10", "Learning Transferable Visual Models From Natural Language Supervision", 2021, "v02", ["t08", "t03"], ["r26", "r13"], ["p03"]),
    ("p11", "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models", 2022, "v01", ["t04", "t16"], ["r27"], ["p06"]),
    ("p12", "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks", 2020, "v01", ["t04", "t05"], ["r28"], ["p05"]),
    ("p13", "Deep Learning", 2015, "v10", ["t01", "t12"], ["r01", "r02", "r03"], []),
    ("p14", "Mastering the Game of Go with Deep Neural Networks and Tree Search", 2016, "v10", ["t02", "t01"], ["r14", "r31"], ["p03"]),
    ("p15", "Human-level Control through Deep Reinforcement Learning", 2015, "v10", ["t02", "t01"], ["r31", "r14"], ["p03"]),
    ("p16", "Explainable Artificial Intelligence: A Survey", 2016, "v07", ["t09", "t13"], ["r32"], ["p13"]),
    ("p17", "Federated Learning: Challenges, Methods, and Future Directions", 2020, "v12", ["t10", "t12"], ["r33"], ["p13"]),
    ("p18", "A Survey on Knowledge Graphs: Representation, Acquisition and Applications", 2021, "v11", ["t05", "t17"], ["r25", "r34"], ["p08", "p09"]),
    ("p19", "Segment Anything", 2023, "v05", ["t03", "t08"], ["r26"], ["p10"]),
    ("p20", "Diffusion Models Beat GANs on Image Synthesis", 2021, "v01", ["t07", "t03"], ["r29"], ["p04"]),
    ("p21", "Mamba: Linear-Time Sequence Modeling with Selective State Spaces", 2024, "v02", ["t01", "t04"], ["r30"], ["p01"]),
    ("p22", "Mastering Chess and Shogi by Self-Play with a General Reinforcement Learning Algorithm", 2018, "v13", ["t02", "t13"], ["r14", "r31"], ["p14"]),
    ("p23", "Playing Atari with Deep Reinforcement Learning", 2013, "v01", ["t02", "t01"], ["r31", "r14"], []),
    ("p24", "Denoising Diffusion Probabilistic Models", 2020, "v01", ["t07", "t03"], ["r29"], ["p04"]),
    ("p25", "Neural Machine Translation by Jointly Learning to Align and Translate", 2015, "v03", ["t04", "t01"], ["r30", "r01"], []),
    ("p26", "Deep Visual-Semantic Alignments for Generating Image Descriptions", 2015, "v04", ["t03", "t08"], ["r04"], ["p03"]),
    ("p27", "A Survey on Graph Neural Networks", 2020, "v08", ["t06", "t05"], ["r23"], ["p07", "p08"]),
    ("p28", "Deep Learning for AI", 2021, "v10", ["t01", "t13"], ["r01", "r02", "r03"], ["p13"]),
    ("p29", "A Survey on Explainable AI", 2021, "v08", ["t09", "t13"], ["r32"], ["p16"]),
    ("p30", "Foundation Models and the Future of AI", 2023, "v10", ["t01", "t13"], ["r01"], ["p06", "p10"]),
    ("p31", "Knowledge Graphs and Large Language Models", 2024, "v08", ["t05", "t04"], ["r25", "r28"], ["p12", "p18"]),
    ("p32", "Self-Supervised Learning: A Survey", 2022, "v11", ["t01", "t03"], ["r06"], ["p02"]),
    ("p33", "Graph Neural Networks for Knowledge Graphs", 2022, "v08", ["t06", "t05"], ["r23", "r25"], ["p27"]),
    ("p34", "AI Ethics: A Survey", 2021, "v07", ["t18", "t13"], ["r11", "r17"], ["p16"]),
    ("p35", "Denoising Diffusion Implicit Models", 2021, "v03", ["t07"], ["r29"], ["p24"]),
    ("p36", "A Survey on Trustworthy AI", 2020, "v07", ["t13", "t09"], ["r09", "r32"], ["p16"]),
]

RELATION_NAMES = {
    "affiliated_with": "任职于",
    "located_in": "位于",
    "authored": "撰写",
    "published_in": "发表于",
    "has_topic": "主题为",
    "research_area": "研究领域",
    "won_award": "获得",
    "advised_by": "导师为",
    "cites": "引用",
    "has_field": "关注领域",
}


def build_entities() -> List[Dict]:
    entities: List[Dict] = []
    for tid, name in TOPICS:
        entities.append({"id": tid, "name": name, "type": "topic"})
    for cid, name in COUNTRIES:
        entities.append({"id": cid, "name": name, "type": "country"})
    for cid, name, country in CITIES:
        entities.append({"id": cid, "name": name, "type": "city", "country": country})
    for iid, name, city, country in INSTITUTIONS:
        entities.append({"id": iid, "name": name, "type": "institution",
                         "city": city, "country": country})
    for vid, name, field in VENUES:
        entities.append({"id": vid, "name": name, "type": "venue", "field": field,
                         "topics": [field]})
    for aid, name, award_name, year in AWARDS:
        entities.append({"id": aid, "name": name, "type": "award",
                         "award_name": award_name, "year": year})
    for rid, name, inst, topics, awards, advisor in RESEARCHERS:
        entities.append({"id": rid, "name": name, "type": "researcher",
                         "institution": inst, "topics": list(topics),
                         "awards": list(awards), "advisor": advisor})
    for pid, title, year, venue, topics, authors, cites in PAPERS:
        entities.append({"id": pid, "name": title, "type": "paper", "year": year,
                         "venue": venue, "topics": list(topics),
                         "authors": list(authors), "cites": list(cites)})
    return entities


def build_triples() -> List[Dict]:
    triples: List[Dict] = []

    def add(h: str, r: str, t: str):
        triples.append({"head": h, "relation": r, "tail": t})

    for rid, _, inst, topics, awards, advisor in RESEARCHERS:
        add(rid, "affiliated_with", inst)
        for topic in topics:
            add(rid, "research_area", topic)
        for award in awards:
            add(rid, "won_award", award)
        if advisor:
            add(rid, "advised_by", advisor)

    for pid, _, _, venue, topics, authors, cites in PAPERS:
        for author in authors:
            add(author, "authored", pid)
        add(pid, "published_in", venue)
        for topic in topics:
            add(pid, "has_topic", topic)
        for cited in cites:
            add(pid, "cites", cited)

    for iid, _, city, _ in INSTITUTIONS:
        add(iid, "located_in", city)
    for cid, _, country in CITIES:
        add(cid, "located_in", country)
    for vid, _, field in VENUES:
        add(vid, "has_field", field)
    return triples


if __name__ == "__main__":
    ents = build_entities()
    triples = build_triples()
    from collections import Counter
    print("entities:", len(ents), Counter(e["type"] for e in ents))
    print("triples:", len(triples), Counter(t["relation"] for t in triples))
