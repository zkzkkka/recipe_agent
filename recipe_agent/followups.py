"""多轮追问处理。

这里放适合用确定性规则处理的追问，避免把含糊的上下文整段交给模型猜。
"""

import json
import re

from recipe_agent.data import load_recipes
from recipe_agent.tools import (
    cheaper_relation_score,
    compact_text,
    find_cheaper_recipes,
    is_usable_recipe_option,
    price_range,
    recipe_card,
    recipe_match_score,
)


CHEAPER_WORDS = ["更便宜", "便宜点", "便宜的", "更实惠", "低价", "省钱"]
PRICE_WORDS = ["多少钱", "价格", "几块", "几元", "贵不贵", "预算"]
INGREDIENT_WORDS = ["食材", "材料", "需要什么", "配料", "原料"]
STEP_WORDS = ["怎么做", "做法", "步骤", "教程", "教我做", "怎么炒", "怎么煮", "怎么蒸"]
SIMILAR_WORDS = [
    "类似",
    "差不多",
    "同类型",
    "还有别的",
    "其他推荐",
    "换一个",
    "换成",
    "换道",
    "再推荐",
    "清淡一点",
    "清淡点",
    "不辣",
    "不要辣",
    "微辣点",
    "甜一点",
]
DETAIL_WORDS = ["详细", "介绍", "说一下", "讲一下", "这道菜"]
REFERENCE_WORDS = ["这道菜", "这个", "刚才", "刚刚", "上一个", "前面", "你推荐"]
FOLLOWUP_WORDS = (
    CHEAPER_WORDS
    + PRICE_WORDS
    + INGREDIENT_WORDS
    + STEP_WORDS
    + SIMILAR_WORDS
    + DETAIL_WORDS
)
ORDINALS = {
    "第一个": 0,
    "第1个": 0,
    "第1道": 0,
    "第一道": 0,
    "第一": 0,
    "第二个": 1,
    "第2个": 1,
    "第2道": 1,
    "第二道": 1,
    "第二": 1,
    "第三个": 2,
    "第3个": 2,
    "第3道": 2,
    "第三道": 2,
    "第三": 2,
}


def is_cheaper_followup(question):
    """判断用户是否在问更便宜的替代菜。"""
    return any(word in question for word in CHEAPER_WORDS)


def detect_followup_intent(question):
    """识别追问类型。"""
    if any(word in question for word in CHEAPER_WORDS):
        return "cheaper"
    if any(word in question for word in SIMILAR_WORDS):
        return "similar"
    if any(word in question for word in STEP_WORDS):
        return "steps"
    if any(word in question for word in INGREDIENT_WORDS):
        return "ingredients"
    if any(word in question for word in PRICE_WORDS):
        return "price"
    if any(word in question for word in DETAIL_WORDS):
        return "detail"
    return ""


def is_followup(question):
    """判断是否是当前支持的多轮追问。"""
    intent = detect_followup_intent(question)
    has_intent = bool(intent)
    has_reference = any(word in question for word in REFERENCE_WORDS)
    has_ordinal = any(word in question for word in ORDINALS)
    if intent in {"cheaper", "similar"}:
        return True
    return has_intent and (has_reference or has_ordinal or not extract_dishes_from_question(question))


def unique_values(values):
    """按出现顺序去重。"""
    result = []
    seen = set()
    for value in values:
        value = value.strip().strip("*- ")
        if not value or value in seen:
            continue
        seen.add(value)
        result.append(value)
    return result


def extract_dishes_from_question(question):
    """从当前问题里提取明确出现的菜名或同义菜名。"""
    compact_question = compact_text(question)
    matches = []

    for recipe in load_recipes():
        names = [
            recipe.get("dish"),
            recipe.get("name"),
            *(recipe.get("synonyms") or []),
        ]
        for name in names:
            name = compact_text(name)
            if len(name) < 3:
                continue
            if name in compact_question:
                matches.append(name)

    return unique_values(sorted(matches, key=len, reverse=True))


def extract_dishes_from_text(text):
    """从上一轮回答里提取菜名。"""
    patterns = [
        r"参考菜[:：]\s*([^\n\r，。；]+)",
        r"菜名[:：]\s*([^\n\r]+)",
        r"菜品[:：]\s*([^\n\r]+)",
        r"菜品名称[:：]\s*([^\n\r]+)",
        r"^(.{2,30}?)\s*的估算价格",
        r"^(.{2,30}?)\s*需要的主要食材",
        r"^(.{2,30}?)\s*的做法",
        r"^\s*\d+[.、]\s*([^｜|\n\r]+)[｜|]",
        r"^\s*[-*]\s*菜名[:：]\s*([^\n\r]+)",
    ]
    matches = []
    for pattern in patterns:
        matches.extend(re.findall(pattern, text, flags=re.MULTILINE))

    cleaned = []
    for match in matches:
        value = re.sub(r"[*`_]", "", match)
        value = re.split(r"\s{2,}|，|。|；|\||｜|，价格|价格[:：]", value.strip())[0]
        cleaned.append(value)

    return unique_values(cleaned)


def latest_history_dishes(history):
    """从最近一轮助手回答里找菜名。"""
    for turn in reversed(history[-5:]):
        dishes = extract_dishes_from_text(turn.get("answer", ""))
        if dishes:
            return dishes
    return []


def selected_ordinal(question):
    """读取“第一个/第二道”这类序号。"""
    for word, index in ORDINALS.items():
        if word in question:
            return index
    return None


def resolve_reference_dishes(question, history):
    """解析追问指向的菜名列表。"""
    explicit_dishes = extract_dishes_from_question(question)
    if explicit_dishes:
        return explicit_dishes

    history_dishes = latest_history_dishes(history)
    index = selected_ordinal(question)
    if index is not None and index < len(history_dishes):
        return [history_dishes[index]]

    return history_dishes


def find_best_recipe(dish_name):
    """根据菜名找到最匹配的一条菜谱。"""
    matches = []
    for recipe in load_recipes():
        score = recipe_match_score(dish_name, recipe)
        if score > 0:
            matches.append((recipe, score))

    if not matches:
        return None

    matches.sort(key=lambda item: item[1], reverse=True)
    return matches[0][0]


def clarify_reference(dishes, intent_name):
    """多道菜时请求用户明确指代。"""
    dish_list = "、".join(dishes[:10])
    return f"上一轮里有多道菜：{dish_list}。你想查看哪一道的{intent_name}？"


def format_recipe_detail(recipe, intent):
    """按追问类型格式化单道菜信息。"""
    if not recipe:
        return "没有找到这道菜的可靠资料。"

    dish = recipe.get("dish")
    price_min, price_max = price_range(recipe)
    source = f"{recipe.get('source') or 'recipe_sample_1000_enhanced.json'} 第 {recipe.get('id')} 条"

    if intent == "price":
        return f"{dish} 的估算价格是 {price_min} 到 {price_max} 元。\n来源：{source}"

    if intent == "ingredients":
        ingredients = recipe.get("ingredients") or []
        if not ingredients:
            return f"资料里没有找到 {dish} 的食材清单。\n来源：{source}"
        return f"{dish} 需要的主要食材：\n" + "\n".join(
            f"{index}. {item}" for index, item in enumerate(ingredients[:12], start=1)
        ) + f"\n来源：{source}"

    if intent == "steps":
        steps = recipe.get("steps") or []
        if not steps:
            return f"资料里没有找到 {dish} 的做法步骤。\n来源：{source}"
        return f"{dish} 的做法：\n" + "\n".join(
            f"{index}. {item}" for index, item in enumerate(steps[:12], start=1)
        ) + f"\n来源：{source}"

    summary = recipe.get("summary") or ""
    reason = recipe.get("recommend_reason") or ""
    ingredients = "、".join((recipe.get("ingredients") or [])[:8])
    steps = "；".join((recipe.get("steps") or [])[:5])
    return (
        f"{dish}：{summary}\n"
        f"推荐理由：{reason}\n"
        f"估算价格：{price_min} 到 {price_max} 元\n"
        f"主要食材：{ingredients}\n"
        f"步骤预览：{steps}\n"
        f"来源：{source}"
    )


def similar_recipes(reference_recipe, question, max_results=5):
    """根据参考菜找类似菜，并支持简单口味/餐次约束。"""
    question_text = compact_text(question)
    reference_text = compact_text(
        " ".join(
            [
                str(reference_recipe.get("dish") or ""),
                str(reference_recipe.get("name") or ""),
                " ".join(reference_recipe.get("ingredients") or []),
                " ".join(reference_recipe.get("synonyms") or []),
            ]
        )
    )
    core_words = [
        "西红柿",
        "番茄",
        "鸡蛋",
        "辣椒",
        "猪肉",
        "牛肉",
        "鸡肉",
        "五花肉",
        "腊肉",
        "豆腐",
        "土豆",
        "排骨",
        "鱼",
        "虾",
        "面",
        "饭",
        "粥",
        "汤",
    ]
    reference_core_words = [word for word in core_words if word in reference_text]
    candidates = []
    for recipe in load_recipes():
        if recipe.get("id") == reference_recipe.get("id"):
            continue
        if not is_usable_recipe_option(recipe):
            continue

        score = cheaper_relation_score(reference_recipe, recipe)
        recipe_text = compact_text(
            " ".join(
                [
                    str(recipe.get("dish") or ""),
                    str(recipe.get("name") or ""),
                    " ".join(recipe.get("ingredients") or []),
                    " ".join(recipe.get("synonyms") or []),
                ]
            )
        )
        shared_core_words = [
            word for word in reference_core_words if word in recipe_text
        ]
        score += len(shared_core_words) * 8

        if recipe.get("category") == reference_recipe.get("category"):
            score += 3
        if any(tag in question_text for tag in recipe.get("meal_tags") or []):
            score += 3
        if any(tag in question_text for tag in recipe.get("taste_tags") or []):
            score += 3
        if "简单" in question_text and recipe.get("difficulty") == "简单":
            score += 4
        if "便宜" in question_text:
            price_min, price_max = price_range(recipe)
            if price_max is not None and price_max <= 50:
                score += 4

        if reference_core_words and not shared_core_words:
            score -= 6

        if score >= 6:
            candidates.append((recipe_card(recipe, score=score), score))

    candidates.sort(key=lambda item: item[1], reverse=True)
    return [item[0] for item in candidates[:max_results]]


def format_similar_answer(reference_recipe, question):
    """格式化类似菜推荐。"""
    options = similar_recipes(reference_recipe, question)
    if not options:
        return f"暂时没有找到和 {reference_recipe.get('dish')} 足够相似的菜。"

    lines = [f"参考菜：{reference_recipe.get('dish')}。类似推荐："]
    for index, item in enumerate(options, start=1):
        lines.append(
            f"{index}. {item.get('dish')}｜{item.get('price_cny')}｜"
            f"{item.get('recommend_reason') or item.get('summary')}"
        )
        lines.append(f"   来源：{item.get('source')} 第 {item.get('id')} 条")
    return "\n".join(lines)


def format_cheaper_answer(tool_result):
    """把更便宜替代菜工具结果整理成可读文本。"""
    try:
        data = json.loads(tool_result)
    except json.JSONDecodeError:
        return tool_result

    reference = data.get("reference") or {}
    options = data.get("cheaper_options") or []
    if not options:
        return f"暂时没有找到比 {reference.get('dish') or '这道菜'} 更便宜的同类菜。"

    lines = [
        f"参考菜：{reference.get('dish')}，价格：{reference.get('price_cny')}。",
        "更便宜的选择：",
    ]
    for index, item in enumerate(options, start=1):
        lines.append(
            f"{index}. {item.get('dish')}｜{item.get('price_cny')}｜"
            f"{item.get('recommend_reason') or item.get('summary')}"
        )
        lines.append(f"   来源：{item.get('source')} 第 {item.get('id')} 条")

    return "\n".join(lines)


def answer_cheaper_followup(question, history):
    """回答“有没有更便宜的”这类追问。"""
    dishes = resolve_reference_dishes(question, history)
    if not dishes:
        return "你想和哪道菜比较价格？请告诉我菜名，比如：有没有比西红柿炒鸡蛋更便宜的。"

    if len(dishes) > 1 and selected_ordinal(question) is None and not extract_dishes_from_question(question):
        return clarify_reference(dishes, "更便宜替代菜")

    tool_result = find_cheaper_recipes.invoke({"reference_dish": dishes[0]})
    return format_cheaper_answer(tool_result)


def answer_followup(question, history):
    """回答当前支持的多轮追问。"""
    intent = detect_followup_intent(question)
    if intent == "cheaper":
        return answer_cheaper_followup(question, history)

    dishes = resolve_reference_dishes(question, history)
    if not dishes:
        return "你想问哪道菜？请告诉我菜名，或者先让我推荐一道菜。"

    intent_names = {
        "price": "价格",
        "ingredients": "食材",
        "steps": "做法",
        "similar": "类似推荐",
        "detail": "详细信息",
    }
    if len(dishes) > 1 and selected_ordinal(question) is None and not extract_dishes_from_question(question):
        return clarify_reference(dishes, intent_names.get(intent, "信息"))

    recipe = find_best_recipe(dishes[0])
    if intent == "similar":
        if not recipe:
            return f"没有找到参考菜：{dishes[0]}"
        return format_similar_answer(recipe, question)

    return format_recipe_detail(recipe, intent or "detail")
