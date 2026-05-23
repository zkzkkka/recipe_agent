"""生成菜谱数据质量报告。

运行：
python scripts/data_quality_report.py
"""

import json
import sys
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from recipe_agent.config import RECIPES_FILE


REPORT_FILE = PROJECT_ROOT / "data" / "data_quality_report.json"


def counter_for(recipes, key):
    """统计普通字段分布。"""
    return Counter(recipe.get(key) for recipe in recipes)


def tag_counter_for(recipes, key):
    """统计列表标签字段分布。"""
    return Counter(tag for recipe in recipes for tag in (recipe.get(key) or []))


def pick_examples(recipes, predicate, limit=10):
    """抽取可疑样例。"""
    examples = []
    for recipe in recipes:
        if not predicate(recipe):
            continue
        examples.append(
            {
                "id": recipe.get("id"),
                "dish": recipe.get("dish"),
                "name": recipe.get("name"),
                "category": recipe.get("category"),
                "dish_type": recipe.get("dish_type"),
                "quality_flags": recipe.get("quality_flags") or [],
                "health_score": recipe.get("health_score"),
                "meal_tags": recipe.get("meal_tags") or [],
                "ingredients_count": len(recipe.get("ingredients") or []),
                "steps_count": len(recipe.get("steps") or []),
            }
        )
        if len(examples) >= limit:
            break
    return examples


def build_report(recipes):
    """构造数据质量报告。"""
    quality_flags = tag_counter_for(recipes, "quality_flags")
    dish_types = counter_for(recipes, "dish_type")
    meal_tags = tag_counter_for(recipes, "meal_tags")
    diet_goal_tags = tag_counter_for(recipes, "diet_goal_tags")
    nutrition_tags = tag_counter_for(recipes, "nutrition_tags")
    audience_tags = tag_counter_for(recipes, "audience_tags")

    low_health = [
        recipe
        for recipe in recipes
        if recipe.get("health_score") is not None and recipe.get("health_score") < 40
    ]
    no_meal = [recipe for recipe in recipes if not recipe.get("meal_tags")]
    no_diet_goal = [recipe for recipe in recipes if not recipe.get("diet_goal_tags")]

    report = {
        "source": str(RECIPES_FILE),
        "total": len(recipes),
        "field_distribution": {
            "dish_type": dish_types,
            "meal_tags": meal_tags,
            "diet_goal_tags": diet_goal_tags,
            "nutrition_tags": nutrition_tags,
            "audience_tags": audience_tags,
            "quality_flags": quality_flags,
        },
        "summary": {
            "low_health_count": len(low_health),
            "no_meal_tags_count": len(no_meal),
            "no_diet_goal_tags_count": len(no_diet_goal),
            "quality_flagged_count": sum(
                1 for recipe in recipes if recipe.get("quality_flags")
            ),
        },
        "examples": {
            "low_health": pick_examples(
                recipes,
                lambda recipe: recipe.get("health_score") is not None
                and recipe.get("health_score") < 40,
            ),
            "no_meal_tags": pick_examples(
                recipes,
                lambda recipe: not recipe.get("meal_tags"),
            ),
            "no_diet_goal_tags": pick_examples(
                recipes,
                lambda recipe: not recipe.get("diet_goal_tags"),
            ),
            "weak_recipe_detail": pick_examples(
                recipes,
                lambda recipe: "weak_recipe_detail" in (recipe.get("quality_flags") or []),
            ),
            "dessert_or_drink": pick_examples(
                recipes,
                lambda recipe: recipe.get("dish_type") in {"甜品", "饮品"},
            ),
        },
    }
    return report


def make_json_safe(value):
    """把 Counter 等对象转成 JSON 可写类型。"""
    if isinstance(value, Counter):
        return dict(value.most_common())
    if isinstance(value, dict):
        return {key: make_json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [make_json_safe(item) for item in value]
    return value


def main():
    """生成并保存报告。"""
    recipes = json.loads(RECIPES_FILE.read_text(encoding="utf-8"))
    report = make_json_safe(build_report(recipes))
    REPORT_FILE.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"source: {RECIPES_FILE}")
    print(f"report: {REPORT_FILE}")
    print(f"total: {report['total']}")
    print("summary:")
    for key, value in report["summary"].items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
