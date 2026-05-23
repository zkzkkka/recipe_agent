"""Agent 工具。

这个文件集中定义 Agent 可以调用的工具。
工具分两类：
- Retriever Tool：适合语义检索知识库。
- 普通 Tool：适合按菜名、预算、食材等结构化条件查询。
"""

import json

from langchain_core.tools import tool
from langchain_core.tools import create_retriever_tool

from recipe_agent.data import load_recipes
from recipe_agent.config import RECIPES_FILE
from recipe_agent.retrievers import build_hybrid_retriever


MAX_TOOL_RESULTS = 5


def compact_text(text):
    """去掉空白并转成字符串，方便中文包含判断。"""
    return "".join(str(text or "").split())


def price_range(recipe):
    """读取菜谱价格区间。"""
    price = recipe.get("estimated_price_cny") or {}
    return price.get("min"), price.get("max")


def recipe_card(recipe, score=0):
    """把菜谱压缩成工具返回用的卡片。"""
    price_min, price_max = price_range(recipe)
    return {
        "score": score,
        "id": recipe.get("id"),
        "dish": recipe.get("dish"),
        "name": recipe.get("name"),
        "category": recipe.get("category"),
        "price_cny": f"{price_min}到{price_max}元",
        "summary": recipe.get("summary"),
        "meal_tags": recipe.get("meal_tags") or [],
        "difficulty": recipe.get("difficulty"),
        "cooking_time": recipe.get("cooking_time"),
        "taste_tags": recipe.get("taste_tags") or [],
        "dish_type": recipe.get("dish_type"),
        "nutrition_tags": recipe.get("nutrition_tags") or [],
        "diet_goal_tags": recipe.get("diet_goal_tags") or [],
        "audience_tags": recipe.get("audience_tags") or [],
        "health_score": recipe.get("health_score"),
        "planning_priority": recipe.get("planning_priority"),
        "is_main_dish": recipe.get("is_main_dish"),
        "synonyms": recipe.get("synonyms") or [],
        "recommend_reason": recipe.get("recommend_reason"),
        "ingredients": (recipe.get("ingredients") or [])[:8],
        "steps_preview": (recipe.get("steps") or [])[:5],
        "source": RECIPES_FILE.name,
    }


def format_tool_result(items):
    """把工具结果格式化为 JSON 字符串。"""
    if not items:
        return "没有找到符合条件的菜谱。"
    return json.dumps(items, ensure_ascii=False, indent=2)


def average_price(recipe):
    """计算价格区间均值。"""
    price_min, price_max = price_range(recipe)
    if price_min is None or price_max is None:
        return None
    return (price_min + price_max) / 2


def is_usable_recipe_option(recipe):
    """判断菜谱是否适合作为推荐候选。"""
    bad_flags = {"too_simple_for_recipe", "weak_recipe_detail"}
    flags = set(recipe.get("quality_flags") or [])
    if flags & bad_flags:
        return False

    title = compact_text(f"{recipe.get('dish')}{recipe.get('name')}")
    bad_words = [
        "半加工",
        "实验中",
        "番茄酱",
        "冷冻",
        "黄豆粉",
        "教程",
        "合集",
        "记录",
        "作品",
    ]
    if any(word in title for word in bad_words):
        return False

    return bool(recipe.get("meal_tags") or recipe.get("ingredients"))


def cheaper_relation_score(reference, candidate):
    """计算替代菜和参考菜的接近程度。"""
    score = 0
    if candidate.get("category") == reference.get("category"):
        score += 3

    reference_meals = set(reference.get("meal_tags") or [])
    candidate_meals = set(candidate.get("meal_tags") or [])
    score += len(reference_meals & candidate_meals) * 2

    reference_tastes = set(reference.get("taste_tags") or [])
    candidate_tastes = set(candidate.get("taste_tags") or [])
    score += len(reference_tastes & candidate_tastes)

    if candidate.get("is_main_dish") == reference.get("is_main_dish"):
        score += 1
    return score


def recipe_match_score(dish_name, recipe):
    """根据菜名、同义名和常见问法计算匹配分数。"""
    query = compact_text(dish_name)
    dish = compact_text(recipe.get("dish"))
    name = compact_text(recipe.get("name"))
    keywords = compact_text(" ".join(recipe.get("keywords") or []))
    synonyms = compact_text(" ".join(recipe.get("synonyms") or []))
    user_queries = compact_text(" ".join(recipe.get("user_queries") or []))
    searchable_text = dish + name + keywords + synonyms + user_queries

    score = 0
    if query and query == dish:
        score += 100
    if query and query in dish:
        score += 50
    if query and query in name:
        score += 30
    if query and query in synonyms:
        score += 60
    if query and query in keywords:
        score += 10
    if query and query in user_queries:
        score += 20
    if query and query in searchable_text:
        score += 5
    return score


def build_recipe_search_tool():
    """创建菜谱知识库检索工具。"""
    return create_retriever_tool(
        build_hybrid_retriever(),
        name="recipe_knowledge_search",
        description=(
            "查询菜谱知识库。"
            "适合回答菜品做法、食材、价格、分类、来源、点餐推荐等问题。"
            "当用户询问具体菜品或餐饮推荐时应该使用。"
        ),
    )


@tool
def get_recipe_detail(dish_name: str) -> str:
    """根据菜名查找菜谱详情。dish_name 是用户提到的具体菜名。"""
    query = compact_text(dish_name)
    matches = []

    for recipe in load_recipes():
        score = recipe_match_score(query, recipe)

        if score > 0:
            matches.append(recipe_card(recipe, score=score))

    matches.sort(key=lambda item: item["score"], reverse=True)
    return format_tool_result(matches[:MAX_TOOL_RESULTS])


@tool
def find_cheaper_recipes(reference_dish: str, max_results: int = 5) -> str:
    """根据参考菜名寻找更便宜的替代菜。reference_dish 是用户提到的参考菜名。"""
    recipes = load_recipes()
    reference_matches = []
    for recipe in recipes:
        score = recipe_match_score(reference_dish, recipe)
        if score > 0:
            reference_matches.append((recipe, score))

    if not reference_matches:
        return f"没有找到参考菜：{reference_dish}"

    reference_matches.sort(key=lambda item: item[1], reverse=True)
    reference = reference_matches[0][0]
    reference_avg = average_price(reference)
    if reference_avg is None:
        return f"参考菜没有可用价格：{reference_dish}"

    candidates = []
    for recipe in recipes:
        if recipe.get("id") == reference.get("id"):
            continue
        if not is_usable_recipe_option(recipe):
            continue
        candidate_avg = average_price(recipe)
        if candidate_avg is None or candidate_avg >= reference_avg:
            continue
        relation_score = cheaper_relation_score(reference, recipe)
        if relation_score <= 0:
            continue
        card = recipe_card(recipe, score=round(reference_avg - candidate_avg, 2))
        candidates.append((card, relation_score, candidate_avg))

    candidates.sort(key=lambda item: (-item[1], item[2]))
    result = {
        "reference": recipe_card(reference),
        "cheaper_options": [item[0] for item in candidates[:max_results]],
    }
    return json.dumps(result, ensure_ascii=False, indent=2)


@tool
def recommend_by_budget(budget_cny: int, keyword: str = "") -> str:
    """按人民币预算推荐菜谱。budget_cny 是预算金额，keyword 可填写菜名、食材或需求。"""
    query = compact_text(keyword)
    matches = []

    for recipe in load_recipes():
        price_min, price_max = price_range(recipe)
        if price_min is None or price_max is None:
            continue

        score = 0
        if price_min <= budget_cny <= price_max:
            score += 50
        else:
            distance = min(abs(budget_cny - price_min), abs(budget_cny - price_max))
            if distance <= 10:
                score += max(0, 20 - distance)

        text = compact_text(
            " ".join(
                [
                    str(recipe.get("dish") or ""),
                    str(recipe.get("name") or ""),
                    str(recipe.get("category") or ""),
                    str(recipe.get("summary") or ""),
                    " ".join(recipe.get("ingredients") or []),
                ]
            )
        )
        if query and query in text:
            score += 20

        if score > 0:
            matches.append(recipe_card(recipe, score=score))

    matches.sort(key=lambda item: item["score"], reverse=True)
    return format_tool_result(matches[:MAX_TOOL_RESULTS])


@tool
def search_by_ingredient(ingredient: str, max_price_cny: int | None = None) -> str:
    """按食材搜索菜谱。ingredient 是食材名，max_price_cny 可选，表示最高预算。"""
    query = compact_text(ingredient)
    matches = []

    for recipe in load_recipes():
        price_min, price_max = price_range(recipe)
        if max_price_cny is not None and price_min is not None and price_min > max_price_cny:
            continue

        text = compact_text(
            " ".join(
                [
                    str(recipe.get("dish") or ""),
                    str(recipe.get("name") or ""),
                    str(recipe.get("summary") or ""),
                    " ".join(recipe.get("ingredients") or []),
                ]
            )
        )

        if query and query in text:
            score = 30
            if max_price_cny is not None and price_max is not None and price_max <= max_price_cny:
                score += 20
            matches.append(recipe_card(recipe, score=score))

    matches.sort(key=lambda item: item["score"], reverse=True)
    return format_tool_result(matches[:MAX_TOOL_RESULTS])


@tool
def list_categories() -> str:
    """列出当前菜谱数据集里的菜品分类。"""
    categories = sorted({recipe.get("category") for recipe in load_recipes() if recipe.get("category")})
    return json.dumps(categories, ensure_ascii=False, indent=2)


def build_meal_plan(meal_name, days=7, simple=True):
    """生成指定餐次的不重样计划。"""
    candidates = []
    exclude_words = [
        "作品",
        "合集",
        "记录",
        "点心",
        "熬油",
        "鸡油",
        "半加工",
        "方法",
    ]
    dessert_words = ["奶昔", "甜品", "蛋糕", "饼干", "冰淇淋", "苹果泥", "月饼", "蓝莓", "奶茶"]
    side_words = ["酸辣汁", "蘸料", "调料", "酱汁", "料汁"]
    other_meal_words = {
        "早餐": ["午餐", "晚餐"],
        "午餐": ["早餐", "晚餐"],
        "晚餐": ["早餐", "午餐"],
    }
    fallback_categories = {"家常料理", "汤羹", "海鲜水产", "肉类家常菜", "蔬菜素食"}

    def collect(require_meal_word):
        collected = []
        for recipe in load_recipes():
            category = recipe.get("category")
            meal_tags = recipe.get("meal_tags") or []
            if not require_meal_word and meal_name in {"午餐", "晚餐"}:
                if category not in fallback_categories or not recipe.get("is_main_dish"):
                    continue

            title_text = compact_text(
                " ".join(
                    [
                        str(recipe.get("dish") or ""),
                        str(recipe.get("name") or ""),
                        " ".join(recipe.get("keywords") or []),
                    ]
                )
            )
            text = compact_text(
                " ".join(
                    [
                        str(recipe.get("dish") or ""),
                        str(recipe.get("name") or ""),
                        str(recipe.get("summary") or ""),
                        str(recipe.get("description") or ""),
                        " ".join(recipe.get("keywords") or []),
                    ]
                )
            )
            if require_meal_word and meal_name not in meal_tags:
                continue
            if any(word in text for word in exclude_words):
                continue
            if any(word in title_text for word in other_meal_words.get(meal_name, [])):
                continue
            if meal_name in {"午餐", "晚餐"} and any(word in title_text for word in dessert_words):
                continue
            if meal_name in {"午餐", "晚餐"} and any(word in title_text for word in side_words):
                continue

            ingredients = recipe.get("ingredients") or []
            steps = recipe.get("steps") or []
            if not ingredients or not steps:
                continue
            if meal_name in {"午餐", "晚餐"} and not recipe.get("is_main_dish"):
                continue
            if recipe.get("dish_type") in {"甜品", "饮品", "调料/配菜"} and meal_name in {"午餐", "晚餐"}:
                continue

            score = 0
            if require_meal_word:
                score += 20
            if meal_name in meal_tags:
                score += 20
            if recipe.get("difficulty") == "简单":
                score += 10
            if recipe.get("cooking_time") == "10-15分钟":
                score += 8
            if simple:
                score += max(0, 20 - len(ingredients))
                score += max(0, 20 - len(steps))
            score += int((recipe.get("planning_priority") or 0) / 5)
            score += 10

            collected.append(recipe_card(recipe, score=score))

        return collected

    candidates.extend(collect(require_meal_word=True))
    if meal_name in {"午餐", "晚餐"}:
        candidates.extend(collect(require_meal_word=False))

    unique_candidates = {}
    for item in candidates:
        dish = item.get("dish")
        if dish not in unique_candidates or item["score"] > unique_candidates[dish]["score"]:
            unique_candidates[dish] = item

    candidates = list(unique_candidates.values())
    candidates.sort(key=lambda item: item["score"], reverse=True)

    seen_dishes = set()
    plan = []
    for item in candidates:
        dish = item.get("dish")
        if dish in seen_dishes:
            continue
        seen_dishes.add(dish)
        plan.append(item)
        if len(plan) >= days:
            break

    return format_tool_result(plan)


def build_daily_diet_plan(days=7, goal=""):
    """生成每天包含早午晚三餐的饮食计划。"""
    goal_text = compact_text(goal)
    light_goal = any(word in goal_text for word in ["减肥", "减脂", "瘦", "低脂", "清淡", "健康"])

    def filter_items(items, meal_name):
        if not light_goal:
            return items

        filtered = []
        bad_categories = {"烘焙甜品"}
        bad_words = ["蛋糕", "甜品", "雪糕", "糖", "奶茶", "奶昔", "蜜饯", "糕"]
        for item in items:
            title = compact_text(f"{item.get('dish')}{item.get('name')}")
            if item.get("category") in bad_categories:
                continue
            if item.get("dish_type") in {"甜品", "饮品", "调料/配菜"}:
                continue
            if any(word in title for word in bad_words):
                continue
            if meal_name in {"午餐", "晚餐"} and not item.get("is_main_dish"):
                continue
            if light_goal and item.get("health_score") is not None and item.get("health_score") < 45:
                continue
            filtered.append(item)
        return filtered or items

    breakfast_items = filter_items(
        json.loads(build_meal_plan("早餐", days=days * 4, simple=True)),
        "早餐",
    )
    lunch_items = filter_items(
        json.loads(build_meal_plan("午餐", days=days * 4, simple=True)),
        "午餐",
    )
    dinner_items = filter_items(
        json.loads(build_meal_plan("晚餐", days=days * 4, simple=True)),
        "晚餐",
    )
    plan = []

    def pick_item(items, start_index, used_dishes, used_plan_dishes):
        for offset in range(len(items)):
            item = items[(start_index + offset) % len(items)]
            dish = item.get("dish")
            if dish not in used_dishes and dish not in used_plan_dishes:
                return item
        for offset in range(len(items)):
            item = items[(start_index + offset) % len(items)]
            if item.get("dish") not in used_dishes:
                return item
        return items[start_index % len(items)]

    used_plan_dishes = set()
    for index in range(days):
        used_today = set()
        breakfast = pick_item(breakfast_items, index, used_today, used_plan_dishes)
        used_today.add(breakfast.get("dish"))
        used_plan_dishes.add(breakfast.get("dish"))
        lunch = pick_item(lunch_items, index, used_today, used_plan_dishes)
        used_today.add(lunch.get("dish"))
        used_plan_dishes.add(lunch.get("dish"))
        dinner = pick_item(dinner_items, index + 1, used_today, used_plan_dishes)
        used_plan_dishes.add(dinner.get("dish"))
        note = "偏清淡、少油少糖，晚餐可适当减量。" if light_goal else "注意三餐搭配，按个人食量调整分量。"
        plan.append(
            {
                "day": index + 1,
                "breakfast": breakfast,
                "lunch": lunch,
                "dinner": dinner,
                "note": note,
            }
        )

    return json.dumps(plan, ensure_ascii=False, indent=2)


@tool
def build_breakfast_plan(days: int = 7, simple: bool = True) -> str:
    """生成不重样早餐计划。days 是天数；simple 表示优先选择步骤少、食材少的菜谱。"""
    return build_meal_plan("早餐", days=days, simple=simple)


@tool
def build_lunch_plan(days: int = 7, simple: bool = True) -> str:
    """生成不重样午餐计划。days 是天数；simple 表示优先选择步骤少、食材少的菜谱。"""
    return build_meal_plan("午餐", days=days, simple=simple)


@tool
def build_dinner_plan(days: int = 7, simple: bool = True) -> str:
    """生成不重样晚餐计划。days 是天数；simple 表示优先选择步骤少、食材少的菜谱。"""
    return build_meal_plan("晚餐", days=days, simple=simple)


@tool
def build_full_day_diet_plan(days: int = 7, goal: str = "") -> str:
    """生成包含早餐、午餐、晚餐的多天饮食计划。days 是天数；goal 可填写减肥、减脂、清淡等目标。"""
    return build_daily_diet_plan(days=days, goal=goal)


def build_tools():
    """创建 Agent 使用的全部工具。"""
    return [
        build_recipe_search_tool(),
        get_recipe_detail,
        find_cheaper_recipes,
        recommend_by_budget,
        search_by_ingredient,
        list_categories,
        build_breakfast_plan,
        build_lunch_plan,
        build_dinner_plan,
        build_full_day_diet_plan,
    ]
