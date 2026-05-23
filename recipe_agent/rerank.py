"""本地综合重排序。

Retriever 负责召回候选资料，Rerank 负责把更可能正确的资料排到前面。
这里使用“向量余弦相似度 + 规则纠偏”的轻量实现。
"""

import math

from recipe_agent.models import get_embeddings


def compact_text(text):
    """去掉空白，方便中文包含判断。"""
    return "".join(str(text or "").split())


def cosine_similarity(left, right):
    """计算两个向量的余弦相似度。"""
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if not left_norm or not right_norm:
        return 0
    return dot / (left_norm * right_norm)


def rule_score(question, document, original_rank):
    """根据业务规则计算纠偏分数。"""
    question_text = compact_text(question)
    page_text = compact_text(document.page_content)
    dish = compact_text(document.metadata.get("dish"))

    score = max(0, 10 - original_rank)

    if document.metadata.get("direct_match"):
        score += 100

    if document.metadata.get("condition_match"):
        score += min(160, document.metadata.get("condition_score", 0) * 2)

    if dish and dish in question_text:
        score += 50

    for keyword in [
        "做法",
        "步骤",
        "食材",
        "价格",
        "预算",
        "推荐",
        "早餐",
        "午餐",
        "晚餐",
        "简单",
        "方便",
        "便宜",
        "经济",
        "实惠",
        "微辣",
        "清淡",
        "酸甜",
        "甜口",
        "咸鲜",
        "小朋友",
        "孩子",
        "儿童",
        "宝宝",
    ]:
        if keyword in question_text and keyword in page_text:
            score += 5

    for token in [
        "西红柿",
        "番茄",
        "鸡蛋",
        "炒鸡蛋",
        "炒蛋",
        "辣椒",
        "肉",
        "猪肉",
        "牛肉",
        "鸡肉",
        "排骨",
        "鱼",
        "虾",
        "土豆",
        "豆角",
        "面条",
        "米饭",
    ]:
        if token in question_text and token in page_text:
            score += 3

    return score


def embedding_scores(question, documents):
    """计算每个候选 Document 与问题的向量相似度分数。"""
    if not documents:
        return []

    embeddings = get_embeddings()
    question_vector = embeddings.embed_query(question)
    document_vectors = embeddings.embed_documents(
        [document.page_content for document in documents]
    )

    return [
        cosine_similarity(question_vector, document_vector) * 100
        for document_vector in document_vectors
    ]


def rerank_score(question, document, original_rank, vector_score=0):
    """综合向量相似度和规则纠偏分数。"""
    return vector_score + rule_score(question, document, original_rank)


def rerank_documents(question, documents):
    """对候选 Document 重排序。"""
    try:
        vector_scores = embedding_scores(question, documents)
    except Exception:
        vector_scores = [0] * len(documents)

    scored = []
    for index, document in enumerate(documents, start=1):
        scored.append(
            (
                document,
                rerank_score(
                    question,
                    document,
                    index,
                    vector_score=vector_scores[index - 1],
                ),
            )
        )

    scored.sort(key=lambda item: item[1], reverse=True)
    return scored
