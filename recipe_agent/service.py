"""可复用的问答服务层。

CLI 和 FastAPI 都可以调用这里的函数，避免把业务逻辑写死在命令行里。
"""

from recipe_agent.agent import ask_agent, build_agent, stream_agent
from recipe_agent.cli import (
    build_contextual_question,
    detect_meal_plan_request,
    needs_previous_context,
    run_meal_plan,
)
from recipe_agent.graph import run_recipe_graph, stream_recipe_graph
from recipe_agent.rag import answer_with_rag, stream_answer_with_rag
from recipe_agent.router import choose_mode
from recipe_agent.state_store import get_history as load_history
from recipe_agent.state_store import save_turn


AGENT = build_agent()


def get_history(thread_id):
    """从 SQLite 读取指定会话的历史。"""
    return load_history(thread_id)


def remember(thread_id, question, answer):
    """把一轮问答历史保存到 SQLite。"""
    save_turn(thread_id, question, answer)


def answer_chat(question, mode="auto", thread_id="demo-user"):
    """一次性回答，使用 LangGraph 编排业务流程。"""
    history = get_history(thread_id)
    result = run_recipe_graph(
        question=question,
        mode=mode,
        thread_id=thread_id,
        history=history,
    )
    remember(thread_id, question, result["answer"])
    return result


def stream_chat(question, mode="auto", thread_id="demo-user"):
    """流式回答，使用 LangGraph 产出节点事件和文本。"""
    history = get_history(thread_id)
    chunks = []

    for event in stream_recipe_graph(
        question=question,
        mode=mode,
        thread_id=thread_id,
        history=history,
    ):
        if event["type"] == "route":
            if mode == "auto":
                yield f"自动选择模式：{event['mode']}（{event['reason']}）\n\n"
            continue
        if event["type"] == "tool_call":
            yield f"\n调用工具：{event['name']}\n"
            continue
        if event["type"] == "tool_result":
            yield "\n工具返回完成。\n\n"
            continue
        if event["type"] == "token":
            chunks.append(event["content"])
            yield event["content"]

    remember(thread_id, question, "".join(chunks))
