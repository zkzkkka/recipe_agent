"""菜谱数据清洗和增强规则。

这些规则不调用大模型，只根据菜谱标题、分类、食材和步骤做稳定判断。
目标是给推荐和餐次规划提供更可靠的结构化字段。
"""


LOW_QUALITY_WORDS = ["作品", "合集", "记录", "打卡", "日记", "碎碎念"]
SIDE_WORDS = ["酸辣汁", "蘸料", "调料", "酱汁", "料汁", "方法", "蘸水", "调味油"]
DESSERT_WORDS = ["月饼", "蛋糕", "饼干", "冰淇淋", "甜品", "雪糕", "布丁", "慕斯", "蜜饯"]
DRINK_WORDS = ["奶茶", "奶昔", "果汁", "饮品", "饮料", "豆浆", "玉米汁", "米糊"]
STAPLE_WORDS = ["饭", "面", "粥", "粉", "馒头", "包子", "饺子", "馄饨", "饼", "三明治"]
SOUP_WORDS = ["汤", "羹", "粥", "炖"]
BREAKFAST_WORDS = ["早餐", "早饭", "三明治", "粥", "馒头", "包子", "豆浆", "米糊", "鸡蛋饼"]
LUNCH_WORDS = ["午餐", "午饭", "便当", "盖饭", "炒饭", "面条", "菜包饭"]
DINNER_WORDS = ["晚餐", "晚饭", "夜宵", "汤", "粥", "家常菜"]
MEAT_WORDS = ["猪肉", "牛肉", "羊肉", "鸡肉", "鸭肉", "五花肉", "腊肉", "肉馅", "排骨", "肉"]
SEAFOOD_WORDS = ["鱼", "虾", "蟹", "贝", "鱿鱼", "鲍鱼", "海鲜"]
EGG_DAIRY_WORDS = ["鸡蛋", "蛋黄", "蛋清", "牛奶", "奶酪", "芝士", "酸奶"]
VEGETABLE_WORDS = ["青菜", "白菜", "菠菜", "西兰花", "萝卜", "南瓜", "土豆", "番茄", "西红柿", "豆角", "黄瓜", "玉米", "菌菇", "蘑菇"]
HIGH_SUGAR_WORDS = ["白糖", "冰糖", "红糖", "蜂蜜", "糖浆", "炼乳", "奶油"]
FRIED_WORDS = ["炸", "油炸", "煎炸", "拔丝"]
STEAM_BOIL_WORDS = ["蒸", "煮", "炖", "焖", "烫", "拌", "凉拌"]
CHILD_WORDS = ["宝宝", "儿童", "孩子", "小朋友", "辅食", "婴儿"]
FITNESS_WORDS = ["减肥", "减脂", "低脂", "低卡", "瘦身", "健身", "轻食"]
MAIN_DISH_CATEGORIES = {"家常料理", "汤羹", "海鲜水产", "肉类家常菜", "蔬菜素食"}
SYNONYM_RULES = {
    "西红柿": ["番茄"],
    "番茄": ["西红柿"],
    "土豆": ["马铃薯"],
    "马铃薯": ["土豆"],
    "鸡蛋": ["蛋"],
    "牛肉": ["肥牛"],
    "红薯": ["地瓜"],
    "地瓜": ["红薯"],
    "青瓜": ["黄瓜"],
    "黄瓜": ["青瓜"],
    "意面": ["意大利面"],
    "意大利面": ["意面"],
    "虾仁": ["虾"],
    "猪肉": ["肉"],
}


def compact_text(text):
    """去掉空白并转成字符串。"""
    return "".join(str(text or "").split())


def recipe_text(recipe):
    """拼出用于规则判断的完整文本。"""
    return compact_text(
        " ".join(
            [
                str(recipe.get("dish") or ""),
                str(recipe.get("name") or ""),
                str(recipe.get("category") or ""),
                str(recipe.get("summary") or ""),
                str(recipe.get("description") or ""),
                " ".join(recipe.get("keywords") or []),
                " ".join(recipe.get("ingredients") or []),
            ]
        )
    )


def title_text(recipe):
    """拼出标题相关文本。"""
    return compact_text(
        " ".join(
            [
                str(recipe.get("dish") or ""),
                str(recipe.get("name") or ""),
                " ".join(recipe.get("keywords") or []),
            ]
        )
    )


def has_any(text, words):
    """判断文本是否包含任意关键词。"""
    return any(word in text for word in words)


def quality_flags(recipe):
    """返回菜谱质量标记。"""
    text = recipe_text(recipe)
    title = title_text(recipe)
    ingredients = recipe.get("ingredients") or []
    steps = recipe.get("steps") or []
    flags = []

    if has_any(title, LOW_QUALITY_WORDS):
        flags.append("low_quality_title")
    if has_any(title, SIDE_WORDS):
        flags.append("side_or_sauce")
    if has_any(title, DRINK_WORDS):
        flags.append("drink")
    if has_any(title, DESSERT_WORDS):
        flags.append("dessert")
    if not ingredients:
        flags.append("missing_ingredients")
    if not steps:
        flags.append("missing_steps")
    if len(ingredients) <= 1 and len(steps) <= 1:
        flags.append("too_simple_for_recipe")
    if "适合用于菜谱问答" in text and len(steps) <= 1:
        flags.append("weak_recipe_detail")

    return flags


def should_keep_recipe(recipe):
    """判断是否保留到增强版数据集。"""
    flags = quality_flags(recipe)
    hard_drop_flags = {
        "low_quality_title",
        "missing_ingredients",
        "missing_steps",
    }
    return not any(flag in hard_drop_flags for flag in flags)


def infer_meal_tags(recipe):
    """推断适合的餐次标签。"""
    text = recipe_text(recipe)
    tags = []

    if has_any(text, BREAKFAST_WORDS):
        tags.append("早餐")
    if has_any(text, LUNCH_WORDS):
        tags.append("午餐")
    if has_any(text, DINNER_WORDS):
        tags.append("晚餐")

    if is_main_dish(recipe):
        for tag in ["午餐", "晚餐"]:
            if tag not in tags:
                tags.append(tag)

    return tags


def infer_dish_type(recipe):
    """推断菜品类型。"""
    text = recipe_text(recipe)
    title = title_text(recipe)
    category = recipe.get("category")

    if has_any(title, DRINK_WORDS):
        return "饮品"
    if has_any(title, DESSERT_WORDS) or category == "烘焙甜品":
        return "甜品"
    if has_any(title, SIDE_WORDS):
        return "调料/配菜"
    if has_any(title, SOUP_WORDS):
        return "汤粥"
    if has_any(title, STAPLE_WORDS):
        return "主食"
    if has_any(text, MEAT_WORDS + SEAFOOD_WORDS + VEGETABLE_WORDS):
        return "菜品"
    return "其他"


def infer_nutrition_tags(recipe):
    """推断粗粒度营养/食材标签。"""
    text = recipe_text(recipe)
    tags = []
    rules = [
        ("含肉", MEAT_WORDS),
        ("海鲜", SEAFOOD_WORDS),
        ("蛋奶", EGG_DAIRY_WORDS),
        ("蔬菜", VEGETABLE_WORDS),
        ("主食", STAPLE_WORDS),
        ("汤粥", SOUP_WORDS),
        ("高糖", HIGH_SUGAR_WORDS),
        ("油炸", FRIED_WORDS),
    ]
    for tag, words in rules:
        if has_any(text, words):
            tags.append(tag)
    return tags


def infer_diet_goal_tags(recipe):
    """推断适合的饮食目标标签。"""
    text = recipe_text(recipe)
    dish_type = infer_dish_type(recipe)
    nutrition_tags = infer_nutrition_tags(recipe)
    tags = []

    if has_any(text, FITNESS_WORDS):
        tags.append("减脂")
    if (
        dish_type not in {"甜品", "饮品", "调料/配菜"}
        and "高糖" not in nutrition_tags
        and "油炸" not in nutrition_tags
        and (has_any(text, STEAM_BOIL_WORDS) or "清淡" in infer_taste_tags(recipe))
    ):
        tags.append("减脂")
    if "含肉" in nutrition_tags or "海鲜" in nutrition_tags or "蛋奶" in nutrition_tags:
        tags.append("高蛋白")
    if "蔬菜" in nutrition_tags:
        tags.append("多蔬菜")
    if dish_type in {"汤粥", "主食"} and "高糖" not in nutrition_tags:
        tags.append("清淡饮食")

    return sorted(set(tags))


def infer_audience_tags(recipe):
    """推断适用人群标签。"""
    text = recipe_text(recipe)
    tags = []
    if has_any(text, CHILD_WORDS):
        tags.append("儿童")
    if has_any(text, FITNESS_WORDS):
        tags.append("减脂人群")
    if recipe.get("difficulty") == "简单" or infer_difficulty(recipe) == "简单":
        tags.append("新手")
    return tags


def health_score(recipe):
    """给减脂/健康饮食场景一个粗略分数，分数越高越适合。"""
    score = 50
    dish_type = infer_dish_type(recipe)
    nutrition_tags = infer_nutrition_tags(recipe)
    taste_tags = infer_taste_tags(recipe)

    if dish_type in {"甜品", "饮品", "调料/配菜"}:
        score -= 25
    if "高糖" in nutrition_tags:
        score -= 20
    if "油炸" in nutrition_tags:
        score -= 20
    if "蔬菜" in nutrition_tags:
        score += 12
    if "含肉" in nutrition_tags or "海鲜" in nutrition_tags or "蛋奶" in nutrition_tags:
        score += 8
    if "清淡" in taste_tags:
        score += 10
    if has_any(recipe_text(recipe), STEAM_BOIL_WORDS):
        score += 8
    if dish_type == "汤粥":
        score += 6
    return max(0, min(100, score))


def planning_priority(recipe):
    """给餐饮规划排序用的优先级。"""
    score = health_score(recipe)
    dish_type = infer_dish_type(recipe)
    if recipe.get("is_main_dish") or is_main_dish(recipe):
        score += 15
    if dish_type in {"菜品", "主食", "汤粥"}:
        score += 8
    if dish_type in {"甜品", "饮品", "调料/配菜"}:
        score -= 20
    if "low_quality_title" in quality_flags(recipe):
        score -= 30
    return max(0, min(120, score))


def infer_difficulty(recipe):
    """根据食材和步骤数量推断难度。"""
    ingredients = recipe.get("ingredients") or []
    steps = recipe.get("steps") or []
    total = len(ingredients) + len(steps)

    if total <= 8:
        return "简单"
    if total <= 18:
        return "中等"
    return "复杂"


def infer_cooking_time(recipe):
    """估算制作时间。"""
    steps = recipe.get("steps") or []
    ingredients = recipe.get("ingredients") or []

    if len(steps) <= 3 and len(ingredients) <= 6:
        return "10-15分钟"
    if len(steps) <= 7:
        return "20-30分钟"
    return "30-60分钟"


def infer_taste_tags(recipe):
    """推断口味标签。"""
    text = recipe_text(recipe)
    tags = []
    taste_rules = [
        ("微辣", ["微辣", "辣椒", "尖椒", "干辣椒", "酸辣"]),
        ("清淡", ["清淡", "少油", "低脂", "减脂", "蒸", "汤", "粥"]),
        ("酸甜", ["酸甜", "番茄", "西红柿", "糖醋", "茄汁"]),
        ("甜口", ["甜", "蜂蜜", "白糖", "冰糖", "奶昔"]),
        ("咸鲜", ["生抽", "蚝油", "酱油", "盐"]),
    ]
    for tag, words in taste_rules:
        if has_any(text, words):
            tags.append(tag)
    return tags


def infer_synonyms(recipe):
    """根据菜名和常见词规则生成同义表达。"""
    dish = str(recipe.get("dish") or "")
    name = str(recipe.get("name") or "")
    seeds = {text for text in [dish, name] if text}
    synonyms = set(seeds)

    for _ in range(3):
        new_values = set()
        for value in synonyms:
            for source, replacements in SYNONYM_RULES.items():
                if source in value:
                    for replacement in replacements:
                        new_values.add(value.replace(source, replacement))
        synonyms.update(new_values)

    if dish and dish != name:
        synonyms.add(name)

    return sorted(synonym for synonym in synonyms if synonym and synonym != dish)


def generate_user_queries(recipe):
    """生成用户可能会问的常见问题。"""
    dish = recipe.get("dish")
    if not dish:
        return []

    queries = [
        f"{dish}怎么做？",
        f"{dish}需要哪些食材？",
        f"{dish}的步骤是什么？",
        f"{dish}大概多少钱？",
    ]

    for meal_tag in recipe.get("meal_tags") or []:
        queries.append(f"{meal_tag}想吃{dish}可以吗？")

    if recipe.get("difficulty") == "简单":
        queries.append(f"新手适合做{dish}吗？")

    for goal_tag in recipe.get("diet_goal_tags") or []:
        queries.append(f"{goal_tag}期间可以吃{dish}吗？")

    for audience_tag in recipe.get("audience_tags") or []:
        queries.append(f"{audience_tag}适合吃{dish}吗？")

    for taste_tag in recipe.get("taste_tags") or []:
        queries.append(f"有没有{taste_tag}一点的{dish}做法？")

    return queries[:10]


def generate_recommend_reason(recipe):
    """生成简短推荐理由。"""
    dish = recipe.get("dish")
    meal_tags = "、".join(recipe.get("meal_tags") or [])
    taste_tags = "、".join(recipe.get("taste_tags") or [])
    difficulty = recipe.get("difficulty")
    cooking_time = recipe.get("cooking_time")
    diet_goal_tags = "、".join(recipe.get("diet_goal_tags") or [])

    parts = []
    if difficulty:
        parts.append(f"难度{difficulty}")
    if cooking_time:
        parts.append(f"预计{cooking_time}")
    if taste_tags:
        parts.append(f"口味偏{taste_tags}")
    if meal_tags:
        parts.append(f"适合{meal_tags}")
    if recipe.get("is_main_dish"):
        parts.append("可作为正餐主菜")
    if diet_goal_tags:
        parts.append(f"适合{diet_goal_tags}场景")

    if not parts:
        return f"{dish}可以作为日常菜谱参考。"
    return f"{dish}，" + "，".join(parts) + "。"


def is_main_dish(recipe):
    """判断是否适合作为午餐/晚餐主菜。"""
    title = title_text(recipe)
    category = recipe.get("category")
    ingredients = recipe.get("ingredients") or []
    steps = recipe.get("steps") or []

    if category not in MAIN_DISH_CATEGORIES:
        return False
    if has_any(title, SIDE_WORDS + DESSERT_WORDS + DRINK_WORDS):
        return False
    if infer_dish_type(recipe) in {"甜品", "饮品", "调料/配菜"}:
        return False
    if len(ingredients) < 3 or len(steps) < 2:
        return False
    return True


def enhance_recipe(recipe):
    """给单条菜谱补充结构化字段。"""
    enhanced = dict(recipe)
    enhanced["quality_flags"] = quality_flags(recipe)
    enhanced["meal_tags"] = infer_meal_tags(enhanced)
    enhanced["difficulty"] = infer_difficulty(enhanced)
    enhanced["cooking_time"] = infer_cooking_time(enhanced)
    enhanced["taste_tags"] = infer_taste_tags(enhanced)
    enhanced["is_main_dish"] = is_main_dish(enhanced)
    enhanced["dish_type"] = infer_dish_type(enhanced)
    enhanced["nutrition_tags"] = infer_nutrition_tags(enhanced)
    enhanced["diet_goal_tags"] = infer_diet_goal_tags(enhanced)
    enhanced["audience_tags"] = infer_audience_tags(enhanced)
    enhanced["health_score"] = health_score(enhanced)
    enhanced["planning_priority"] = planning_priority(enhanced)
    enhanced["synonyms"] = infer_synonyms(enhanced)
    enhanced["user_queries"] = generate_user_queries(enhanced)
    enhanced["recommend_reason"] = generate_recommend_reason(enhanced)
    return enhanced
