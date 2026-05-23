"""RAG 链。

这个文件把 Retriever、Rerank、Prompt、LLM、Parser 串起来。
它适合固定流程问答：用户问题 -> 检索资料 -> 生成回答。
"""

import re

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough

from recipe_agent.config import FINAL_K
from recipe_agent.data import load_recipes
from recipe_agent.documents import recipe_to_answer_document
from recipe_agent.formatters import format_docs
from recipe_agent.models import get_chat_model
from recipe_agent.rerank import rerank_documents
from recipe_agent.retrievers import build_hybrid_retriever


def compact_text(text):
    """去掉空白，方便中文包含判断。"""
    return "".join(str(text or "").split())


def recipe_text(recipe):
    """拼出用于规则匹配的菜谱文本。"""
    return compact_text(
        " ".join(
            [
                str(recipe.get("dish") or ""),
                str(recipe.get("name") or ""),
                str(recipe.get("category") or ""),
                str(recipe.get("summary") or ""),
                " ".join(recipe.get("ingredients") or []),
                " ".join(recipe.get("taste_tags") or []),
                " ".join(recipe.get("meal_tags") or []),
                " ".join(recipe.get("synonyms") or []),
            ]
        )
    )


def price_range(recipe):
    """读取菜谱价格区间。"""
    price = recipe.get("estimated_price_cny") or {}
    return price.get("min"), price.get("max")


def is_usable_recipe(recipe):
    """过滤明显不适合作为 RAG 推荐候选的低质量条目。"""
    bad_flags = {"too_simple_for_recipe", "weak_recipe_detail"}
    flags = set(recipe.get("quality_flags") or [])
    if flags & bad_flags:
        return False

    title = compact_text(f"{recipe.get('dish')}{recipe.get('name')}")
    bad_words = ["作品", "记录", "合集", "实验中", "半加工", "教程"]
    return not any(word in title for word in bad_words)


def query_features(question):
    """从用户问题中提取轻量结构化条件。"""
    text = compact_text(question)
    budgets = [int(value) for value in re.findall(r"(\d+)\s*元?", question)]

    meal = None
    for meal_name in ["早餐", "午餐", "晚餐"]:
        if meal_name in text:
            meal = meal_name
            break

    taste = None
    for taste_name in ["微辣", "清淡", "酸甜", "甜口", "咸鲜"]:
        if taste_name in text:
            taste = taste_name
            break

    ingredient_words = []
    for word in [
        "鸡蛋",
        "番茄",
        "西红柿",
        "辣椒",
        "猪肉",
        "牛肉",
        "鸡肉",
        "鱼",
        "虾",
        "土豆",
        "豆角",
        "面条",
        "米饭",
        "排骨",
    ]:
        if word in text:
            ingredient_words.append(word)

    return {
        "meal": meal,
        "taste": taste,
        "budget": budgets[0] if budgets else None,
        "cheap": any(word in text for word in ["便宜", "经济", "实惠", "低价", "省钱"]),
        "simple": any(word in text for word in ["简单", "方便", "快手", "容易", "新手"]),
        "need_meat": any(word in text for word in ["有肉", "肉菜", "荤菜", "吃肉"]),
        "child": any(word in text for word in ["小朋友", "孩子", "儿童", "宝宝"]),
        "ingredients": ingredient_words,
    }


def condition_score(recipe, features):
    """根据结构化条件给菜谱打分。"""
    if not is_usable_recipe(recipe):
        return 0

    score = 0
    text = recipe_text(recipe)
    price_min, price_max = price_range(recipe)

    if features["meal"] and features["meal"] in (recipe.get("meal_tags") or []):
        score += 20

    if features["taste"] and features["taste"] in (recipe.get("taste_tags") or []):
        score += 20

    if features["simple"]:
        if recipe.get("difficulty") == "简单":
            score += 16
        if recipe.get("cooking_time") in {"10-15分钟", "20-30分钟"}:
            score += 8

    if features["budget"] is not None and price_min is not None and price_max is not None:
        budget = features["budget"]
        if price_min <= budget <= price_max:
            score += 24
        else:
            distance = min(abs(budget - price_min), abs(budget - price_max))
            if distance <= 15:
                score += max(0, 15 - distance)

    if features["cheap"] and price_max is not None:
        if price_max <= 35:
            score += 16
        elif price_max <= 50:
            score += 8

    if features["need_meat"]:
        meat_words = ["肉", "猪", "牛", "鸡", "鸭", "排骨", "虾", "鱼", "羊"]
        if any(word in text for word in meat_words):
            score += 18

    for ingredient in features["ingredients"]:
        if ingredient in text:
            score += 14

    if features["child"]:
        child_words = ["小朋友", "孩子", "儿童", "宝宝", "辅食"]
        title = compact_text(f"{recipe.get('dish')}{recipe.get('name')}")
        if any(word in title for word in child_words):
            score += 30
        if any(word in text for word in child_words):
            score += 20
        if any(word in text for word in child_words) and recipe.get("difficulty") == "简单":
            score += 5

    if recipe.get("is_main_dish"):
        score += 3

    return score


def condition_recipe_matches(question, limit=12):
    """根据问题中的条件直接从结构化字段召回候选菜谱。"""
    features = query_features(question)
    if not any(features.values()):
        return []

    scored = []
    for recipe in load_recipes():
        score = condition_score(recipe, features)
        if score > 0:
            scored.append((recipe, score))

    scored.sort(key=lambda item: item[1], reverse=True)
    documents = []
    for recipe, score in scored[:limit]:
        document = recipe_to_answer_document(recipe)
        document.metadata["condition_match"] = True
        document.metadata["condition_score"] = score
        documents.append(document)
    return documents


def direct_recipe_matches(question):
    """如果问题里明确包含菜名或同义菜名，直接召回对应菜谱。"""
    question_text = compact_text(question)
    matches = []

    for recipe in load_recipes():
        names = [
            recipe.get("dish"),
            recipe.get("name"),
            *(recipe.get("synonyms") or []),
        ]
        for name in names:
            name_text = compact_text(name)
            if len(name_text) < 3:
                continue
            if name_text and name_text in question_text:
                document = recipe_to_answer_document(recipe)
                document.metadata["direct_match"] = True
                matches.append(document)
                break

    return matches


def recipe_index_by_id():
    """按菜谱 id 建立索引，方便检索命中后回填完整资料。"""
    return {recipe.get("id"): recipe for recipe in load_recipes()}


def hydrate_documents(documents):
    """把检索专用 Document 转成回答专用 Document。"""
    recipes = recipe_index_by_id()
    hydrated = []

    for document in documents:
        item_id = document.metadata.get("id")
        recipe = recipes.get(item_id)
        if not recipe:
            hydrated.append(document)
            continue

        answer_document = recipe_to_answer_document(recipe)
        if document.metadata.get("direct_match"):
            answer_document.metadata["direct_match"] = True
        hydrated.append(answer_document)

    return hydrated


def dedupe_documents(documents):
    """按菜谱 id 和 chunk 内容去重。"""
    seen = set()
    unique = []
    for document in documents:
        key = (
            document.metadata.get("id"),
            compact_text(document.page_content[:80]),
        )
        if key in seen:
            continue
        seen.add(key)
        unique.append(document)
    return unique


def retrieve_and_rerank(question):
    """混合检索后重排序，返回最终资料。"""
    direct_matches = direct_recipe_matches(question)
    condition_matches = condition_recipe_matches(question)
    retrieved = hydrate_documents(build_hybrid_retriever().invoke(question))
    candidates = direct_matches + condition_matches + retrieved
    candidates = dedupe_documents(candidates)
    reranked = rerank_documents(question, candidates)
    return [document for document, score in reranked[:FINAL_K]]


def build_rag_chain():
    """创建 LangChain RAG Chain。"""
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "你是一个餐饮问答助手。"
                "请只根据参考资料回答用户问题，不要编造资料里没有的信息。"
                "如果参考资料无法回答，请说明没有找到可靠资料。"
                "请用自然中文回答，并在末尾写出来源。",
            ),
            (
                "user",
                "参考资料：\n{context}\n\n用户问题：{question}",
            ),
        ]
    )

    return (
        {
            "context": RunnableLambda(retrieve_and_rerank) | RunnableLambda(format_docs),
            "question": RunnablePassthrough(),
        }
        | prompt
        | get_chat_model()
        | StrOutputParser()
    )


def answer_with_rag(question):
    """使用 RAG 链回答问题。"""
    return build_rag_chain().invoke(question)


def stream_answer_with_rag(question):
    """使用 RAG 链流式回答问题。"""
    chain = build_rag_chain()
    for chunk in chain.stream(question):
        yield chunk
