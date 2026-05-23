"""调试 RAG 召回效果。

运行方式：
python scripts/debug_rag.py
"""

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from recipe_agent.rag import retrieve_and_rerank


QUESTIONS = [
    "西红柿炒鸡蛋怎么做？",
    "番茄炒蛋需要哪些食材？",
    "我想吃一个简单便宜的早餐",
    "推荐一份35元左右的单人午餐，要有肉，微辣",
    "有没有清淡一点的晚餐？",
    "拔丝地瓜多少钱？",
    "想做鸡蛋相关的菜",
    "有什么适合小朋友吃的菜？",
]


def main():
    for question in QUESTIONS:
        print(f"\n=== {question}")
        docs = retrieve_and_rerank(question)
        for index, document in enumerate(docs, start=1):
            metadata = document.metadata
            print(
                f"{index}. id={metadata.get('id')} "
                f"dish={metadata.get('dish')} "
                f"category={metadata.get('category')}"
            )


if __name__ == "__main__":
    main()
