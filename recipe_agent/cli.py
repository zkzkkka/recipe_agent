"""命令行入口。

支持三种模式：
- auto：自动判断走 RAG 还是 Agent。
- rag：固定 RAG 链，适合学习和可控问答。
- agent：create_agent 智能体，适合演示工具调用和多轮对话。
"""

import argparse
import json
import sys

from recipe_agent.agent import ask_agent, build_agent, stream_agent
from recipe_agent.followups import answer_followup, is_followup
from recipe_agent.models import get_chat_model
from recipe_agent.rag import answer_with_rag, stream_answer_with_rag
from recipe_agent.router import choose_mode
from recipe_agent.tools import (
    build_breakfast_plan,
    build_dinner_plan,
    build_full_day_diet_plan,
    build_lunch_plan,
)


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def build_parser():
    """创建命令行参数解析器。"""
    parser = argparse.ArgumentParser(description="LangChain 食谱助手")
    parser.add_argument(
        "--mode",
        choices=["auto", "rag", "agent"],
        default="auto",
        help="运行模式：auto 自动判断，rag 是固定 RAG 链，agent 是 create_agent 智能体。",
    )
    parser.add_argument(
        "--no-stream",
        action="store_true",
        help="关闭默认流式输出。",
    )
    parser.add_argument("question", nargs="*", help="用户问题")
    return parser


def read_question(args):
    """从命令行参数或交互输入中读取问题。"""
    question = " ".join(args.question).strip()
    if question:
        return question
    return input("请输入问题：").strip()


def read_interactive_question():
    """读取一轮交互式问题。"""
    return input("\n你：").strip()


def run_rag(question, stream=True):
    """运行固定 RAG 链。"""
    if stream:
        chunks = []
        for chunk in stream_answer_with_rag(question):
            chunks.append(chunk)
            print(chunk, end="", flush=True)
        print()
        return "".join(chunks)

    answer = answer_with_rag(question)
    print(answer)
    return answer


def detect_meal_plan_request(question):
    """判断是否是餐次计划类问题，并返回餐次名称。"""
    plan_words = ["计划", "规划", "安排"]
    day_words = ["七天", "7天", "一周", "多天"]
    diet_words = ["饮食", "三餐", "一日三餐", "减肥", "减脂", "瘦身", "低脂"]
    is_plan = (
        any(word in question for word in plan_words)
        or any(word in question for word in day_words)
        or any(word in question for word in diet_words)
    )
    if not is_plan:
        return None
    for meal_name in ["早餐", "午餐", "晚餐"]:
        if meal_name in question:
            return meal_name
    if any(word in question for word in diet_words):
        return "全天饮食"
    return None


def build_meal_plan_prompt(question, meal_name, tool_result):
    """构造餐次计划总结 prompt。"""
    if meal_name == "全天饮食":
        return (
            "你是餐饮助手。请只根据工具结果，为用户整理一份清晰的多天三餐饮食计划。\n"
            "要求：\n"
            "1. 工具结果是 JSON 数组，每个数组元素对应一天。\n"
            "2. 每天必须包含早餐、午餐、晚餐，不要只输出早餐。\n"
            "3. 只能输出工具结果中已有的菜，不要编造新菜。\n"
            "4. 如果用户目标是减肥或减脂，提醒少油少糖、控制晚餐分量，但不要给医疗承诺。\n"
            "5. 每天说明三餐菜名、简单理由、价格和来源。\n\n"
            f"用户问题：{question}\n\n"
            f"工具结果：\n{tool_result}\n"
        )

    return (
        f"你是餐饮助手。请只根据工具结果，为用户整理一份清晰的{meal_name}计划。\n"
        "要求：\n"
        "1. 工具结果是 JSON 数组，每个数组元素对应一天。\n"
        "2. 只能输出工具结果中已有的菜，不要编造新菜。\n"
        "3. 输出天数必须等于工具结果条数，不要额外增加第八天、第九天。\n"
        "4. steps_preview 只是步骤预览，不要把步骤拆成新的菜。\n"
        "5. 每天说明菜名、简单理由、价格和来源。\n\n"
        f"用户问题：{question}\n\n"
        f"工具结果：\n{tool_result}\n"
    )


def run_meal_plan(question, meal_name, stream=True):
    """确定性调用餐次计划工具，并生成回答。"""
    tool_map = {
        "早餐": build_breakfast_plan,
        "午餐": build_lunch_plan,
        "晚餐": build_dinner_plan,
        "全天饮食": build_full_day_diet_plan,
    }
    tool = tool_map[meal_name]
    if meal_name == "全天饮食":
        tool_args = {"days": 7, "goal": question}
    else:
        tool_args = {"days": 7, "simple": True}
    print("\n调用工具：")
    print(tool.name)
    print("工具参数：")
    print(json.dumps(tool_args, ensure_ascii=False, indent=2))

    tool_result = tool.invoke(tool_args)
    print("\n工具结果摘要：")
    print(tool_result[:500] + ("\n...（工具结果已截断）" if len(tool_result) > 500 else ""))

    prompt = build_meal_plan_prompt(question, meal_name, tool_result)
    print("\nAI：")

    if stream:
        chunks = []
        for chunk in get_chat_model().stream(prompt):
            content = getattr(chunk, "content", "")
            if content:
                chunks.append(content)
                print(content, end="", flush=True)
        print()
        return "".join(chunks)

    answer = get_chat_model().invoke(prompt).content
    print(answer)
    return answer


def print_agent_stream(agent, question, thread_id="demo-user"):
    """打印 Agent 流式事件。"""
    answer_started = False
    answer_chunks = []

    for event in stream_agent(agent, question, thread_id=thread_id):
        if event["type"] == "tool_call":
            print("\n调用工具：")
            print(event["name"])
            print("工具参数：")
            print(json.dumps(event["args"], ensure_ascii=False, indent=2))
            continue

        if event["type"] == "tool_result":
            print("\n工具结果摘要：")
            print(event["content"])
            print("\nAI：")
            answer_started = True
            continue

        if event["type"] == "token":
            if not answer_started:
                print("\nAI：")
                answer_started = True
            answer_chunks.append(event["content"])
            print(event["content"], end="", flush=True)

    print()
    return "".join(answer_chunks)


def run_agent_interactive(stream=True):
    """运行 Agent 多轮对话。"""
    agent = build_agent()
    thread_id = "demo-user"
    print(f"当前 thread_id：{thread_id}")
    print("输入 exit 退出。")

    while True:
        question = input("\n你：").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            print("问题不能为空。")
            continue

        if stream:
            print_agent_stream(agent, question, thread_id=thread_id)
        else:
            print("\nAI：")
            print(ask_agent(agent, question, thread_id=thread_id))


def run_agent_once(question, stream=True):
    """运行一次 Agent 问答。"""
    agent = build_agent()
    if stream:
        return print_agent_stream(agent, question, thread_id="demo-user")
    else:
        answer = ask_agent(agent, question, thread_id="demo-user")
        print(answer)
        return answer


def build_contextual_question(question, history, max_turns=3):
    """把最近几轮对话补进问题里，帮助 Agent 理解“刚才/刚刚”。"""
    if not history:
        return question

    recent = history[-max_turns:]
    lines = []
    for index, turn in enumerate(recent, start=1):
        lines.append(f"第 {index} 轮用户问题：{turn['question']}")
        lines.append(f"第 {index} 轮助手回答：{turn['answer']}")

    return (
        "下面是最近对话历史：\n"
        + "\n".join(lines)
        + "\n\n请结合以上历史回答用户当前问题：\n"
        + question
    )


def needs_previous_context(question):
    """判断问题是否依赖上一轮上下文。"""
    context_keywords = [
        "刚才",
        "刚刚",
        "上次",
        "上一个",
        "前面",
        "刚推荐",
        "你推荐",
        "类似",
        "其他类似",
    ]
    return any(keyword in question for keyword in context_keywords)


def answer_auto(question, agent, thread_id="demo-user", stream=True, history=None):
    """自动选择 RAG 或 Agent 回答一轮问题。"""
    history = history if history is not None else []
    decision = choose_mode(question)
    print(f"自动选择模式：{decision.mode}（{decision.reason}）")

    if is_followup(question):
        answer = answer_followup(question, history)
        print("\nAI：")
        print(answer)
        return answer

    meal_name = detect_meal_plan_request(question)
    if meal_name:
        return run_meal_plan(question, meal_name, stream=stream)

    if decision.mode == "agent":
        if needs_previous_context(question) and not history:
            answer = "我这里还没有上一轮推荐记录。你可以先让我推荐一道菜，或者直接告诉我想参考哪道菜。"
            print("\nAI：")
            print(answer)
            return answer

        agent_question = build_contextual_question(question, history)
        if stream:
            return print_agent_stream(agent, agent_question, thread_id=thread_id)
        else:
            print("\nAI：")
            answer = ask_agent(agent, agent_question, thread_id=thread_id)
            print(answer)
            return answer

    print("\nAI：")
    return run_rag(question, stream=stream)


def run_auto_interactive(stream=True):
    """默认多轮模式：每一轮自动判断 RAG 或 Agent。"""
    agent = build_agent()
    thread_id = "demo-user"
    print("LangChain 食谱助手已启动。")
    print(f"当前 thread_id：{thread_id}")
    print("输入 exit 退出。")
    history = []

    while True:
        question = read_interactive_question()
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            print("问题不能为空。")
            continue

        answer = answer_auto(
            question,
            agent,
            thread_id=thread_id,
            stream=stream,
            history=history,
        )
        if answer:
            history.append(
                {
                    "question": question,
                    "answer": answer,
                }
            )


def main():
    """命令行主入口。"""
    args = build_parser().parse_args()

    if not args.question:
        if args.mode == "auto":
            run_auto_interactive(stream=not args.no_stream)
            return 0
        if args.mode == "agent":
            run_agent_interactive(stream=not args.no_stream)
            return 0

    question = read_question(args)
    if not question:
        print("问题不能为空。")
        return 1

    mode = args.mode
    if mode == "auto":
        agent = build_agent()
        answer_auto(
            question,
            agent,
            thread_id="demo-user",
            stream=not args.no_stream,
            history=[],
        )
        return 0

    if mode == "agent":
        run_agent_once(question, stream=not args.no_stream)
    else:
        run_rag(question, stream=not args.no_stream)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
