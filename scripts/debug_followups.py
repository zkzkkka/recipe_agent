"""调试多轮追问处理。"""

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from recipe_agent.followups import answer_followup, extract_dishes_from_text, is_followup


def main():
    history_one = [
        {
            "question": "推荐一道菜",
            "answer": "菜名：西红柿炒鸡蛋\n价格：25到50元",
        }
    ]
    history_many = [
        {
            "question": "推荐几道菜",
            "answer": (
                "1. 炒腊肉｜34到66元｜适合午餐\n"
                "2. 油豆腐塞肉｜27到54元｜适合午餐\n"
                "3. 土豆烧五花肉｜34到66元｜适合午餐"
            ),
        }
    ]
    cases = [
        ("这个多少钱？", history_one),
        ("它需要什么食材？", history_one),
        ("这道菜怎么做？", history_one),
        ("有没有类似的？", history_one),
        ("第二个怎么做？", history_many),
        ("这个多少钱？", []),
    ]

    print("history_many dishes:", extract_dishes_from_text(history_many[0]["answer"]))
    for question, history in cases:
        print(f"\n=== {question} is_followup={is_followup(question)}")
        print(answer_followup(question, history)[:700])


if __name__ == "__main__":
    main()
