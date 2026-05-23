"""Document 构建。

LangChain 的 RAG 通常围绕 Document 工作：
- page_content 放正文内容，主要给模型看。
- metadata 放来源、编号、菜名、分类等结构化信息，主要给程序检索和引用来源用。
"""

from langchain_core.documents import Document

from recipe_agent.config import RECIPES_FILE
from recipe_agent.data import load_recipes


def limited_join(values, limit=None, separator="、"):
    """把列表转成字符串，可限制最多使用多少项。"""
    values = [str(value) for value in values or [] if value]
    if limit is not None:
        values = values[:limit]
    return separator.join(values)


def recipe_metadata(recipe):
    """构造 Document metadata。"""
    return {
        "source": RECIPES_FILE.name,
        "id": recipe.get("id"),
        "dish": recipe.get("dish"),
        "category": recipe.get("category"),
        "difficulty": recipe.get("difficulty"),
        "is_main_dish": recipe.get("is_main_dish"),
    }


def recipe_to_search_document(recipe):
    """把菜谱转成检索专用 Document。

    这个 Document 会进入 Chroma 向量库，所以只保留有助于匹配的关键字段。
    """
    ingredients = limited_join(recipe.get("ingredients"), limit=12)
    price = recipe.get("estimated_price_cny") or {}
    meal_tags = limited_join(recipe.get("meal_tags"))
    taste_tags = limited_join(recipe.get("taste_tags"))
    synonyms = limited_join(recipe.get("synonyms"), limit=8)
    user_queries = limited_join(recipe.get("user_queries"), limit=3, separator="；")
    nutrition_tags = limited_join(recipe.get("nutrition_tags"))
    diet_goal_tags = limited_join(recipe.get("diet_goal_tags"))
    audience_tags = limited_join(recipe.get("audience_tags"))

    page_content = f"""
菜品：{recipe.get("dish")}
名称：{recipe.get("name")}
同义菜名：{synonyms}
分类：{recipe.get("category")}
菜品类型：{recipe.get("dish_type")}
简介：{recipe.get("summary")}
推荐理由：{recipe.get("recommend_reason")}
食材：{ingredients}
估算价格：{price.get("min")} 到 {price.get("max")} 元
适合餐次：{meal_tags}
难度：{recipe.get("difficulty")}
预计时间：{recipe.get("cooking_time")}
口味标签：{taste_tags}
营养标签：{nutrition_tags}
饮食目标：{diet_goal_tags}
适用人群：{audience_tags}
健康分：{recipe.get("health_score")}
是否适合作为主菜：{recipe.get("is_main_dish")}
常见问法：{user_queries}
""".strip()

    return Document(page_content=page_content, metadata=recipe_metadata(recipe))


def recipe_to_answer_document(recipe):
    """把菜谱转成回答专用 Document。

    这个 Document 不进入向量库，只在检索命中后交给模型作为参考资料。
    """
    ingredients = limited_join(recipe.get("ingredients"), limit=20)
    steps = limited_join(recipe.get("steps"), limit=12, separator="；")
    price = recipe.get("estimated_price_cny") or {}
    meal_tags = limited_join(recipe.get("meal_tags"))
    taste_tags = limited_join(recipe.get("taste_tags"))
    synonyms = limited_join(recipe.get("synonyms"), limit=8)
    nutrition_tags = limited_join(recipe.get("nutrition_tags"))
    diet_goal_tags = limited_join(recipe.get("diet_goal_tags"))
    audience_tags = limited_join(recipe.get("audience_tags"))

    page_content = f"""
菜品：{recipe.get("dish")}
名称：{recipe.get("name")}
同义菜名：{synonyms}
分类：{recipe.get("category")}
菜品类型：{recipe.get("dish_type")}
简介：{recipe.get("summary")}
推荐理由：{recipe.get("recommend_reason")}
食材：{ingredients}
做法步骤：{steps}
估算价格：{price.get("min")} 到 {price.get("max")} 元
适合餐次：{meal_tags}
难度：{recipe.get("difficulty")}
预计时间：{recipe.get("cooking_time")}
口味标签：{taste_tags}
营养标签：{nutrition_tags}
饮食目标：{diet_goal_tags}
适用人群：{audience_tags}
健康分：{recipe.get("health_score")}
是否适合作为主菜：{recipe.get("is_main_dish")}
""".strip()

    return Document(page_content=page_content, metadata=recipe_metadata(recipe))


def recipe_to_document(recipe):
    """兼容旧调用：默认返回回答专用 Document。"""
    return recipe_to_answer_document(recipe)


def load_search_documents(limit=None):
    """读取菜谱并转换为检索专用 Document 列表。"""
    return [recipe_to_search_document(recipe) for recipe in load_recipes(limit=limit)]


def load_documents(limit=None):
    """读取菜谱并转换为回答专用 Document 列表。"""
    return [recipe_to_answer_document(recipe) for recipe in load_recipes(limit=limit)]
