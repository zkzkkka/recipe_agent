"""生成增强版菜谱 JSON。

运行：
python scripts/enhance_recipes.py
"""

import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from recipe_agent.data_quality import enhance_recipe, should_keep_recipe


SOURCE_FILE = PROJECT_ROOT / "data" / "recipe_sample_1000_clean.json"
OUTPUT_FILE = PROJECT_ROOT / "data" / "recipe_sample_1000_enhanced.json"


def main():
    """生成增强版数据。"""
    recipes = json.loads(SOURCE_FILE.read_text(encoding="utf-8"))
    enhanced = [enhance_recipe(recipe) for recipe in recipes if should_keep_recipe(recipe)]
    OUTPUT_FILE.write_text(
        json.dumps(enhanced, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"source: {SOURCE_FILE}")
    print(f"output: {OUTPUT_FILE}")
    print(f"before: {len(recipes)}")
    print(f"after: {len(enhanced)}")
    print(f"removed: {len(recipes) - len(enhanced)}")


if __name__ == "__main__":
    main()

