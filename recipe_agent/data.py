"""数据读取。

这个文件只负责读取原始菜谱 JSON，不负责切片、向量化或回答问题。
"""

import json

from recipe_agent.config import RECIPES_FILE


def load_recipes(limit=None):
    """读取菜谱数据。"""
    with open(RECIPES_FILE, "r", encoding="utf-8") as file:
        recipes = json.load(file)

    if limit is None:
        return recipes
    return recipes[:limit]

