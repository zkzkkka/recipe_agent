"""LangGraph 编排层。

这个文件把问答流程拆成显式节点：
route -> followup / meal_plan / rag / context_guard / agent

它和 create_agent 的区别是：
- create_agent 负责工具调用循环。
- 这里的 StateGraph 负责业务流程编排和状态传递。
"""

from functools import lru_cache
from typing import Any, TypedDict

from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph

from recipe_agent.agent import ask_agent, build_agent, stream_agent
from recipe_agent.cli import (
    build_contextual_question,
    detect_meal_plan_request,
    needs_previous_context,
    run_meal_plan,
)
from recipe_agent.followups import answer_followup, is_followup
from recipe_agent.rag import answer_with_rag, stream_answer_with_rag
from recipe_agent.router import choose_mode


class RecipeGraphState(TypedDict, total=False):
    """食谱助手图状态。"""

    question: str
    mode: str
    thread_id: str
    history: list[dict[str, str]]
    selected_mode: str
    reason: str
    meal_name: str | None
    answer: str


AGENT = build_agent()


def write_stream(event: dict[str, Any]):
    """向 LangGraph custom stream 写入事件。"""
    try:
        writer = get_stream_writer()
        writer(event)
    except Exception:
        pass


def route_node(state: RecipeGraphState) -> RecipeGraphState:
    """判断当前问题应该进入哪个大分支。"""
    mode = state.get("mode", "auto")
    question = state["question"]

    if mode == "auto":
        decision = choose_mode(question)
        selected_mode = decision.mode
        reason = decision.reason
    else:
        selected_mode = mode
        reason = f"用户指定 {mode} 模式。"

    write_stream(
        {
            "type": "route",
            "mode": selected_mode,
            "reason": reason,
            "requested_mode": mode,
        }
    )

    return {
        **state,
        "selected_mode": selected_mode,
        "reason": reason,
        "meal_name": detect_meal_plan_request(question),
    }


def select_branch(state: RecipeGraphState) -> str:
    """根据状态选择下一个节点。"""
    question = state["question"]
    history = state.get("history") or []

    if is_followup(question):
        return "followup"

    if state.get("meal_name"):
        return "meal_plan"

    if state.get("selected_mode") == "rag":
        return "rag"

    if needs_previous_context(question) and not history:
        return "context_guard"

    return "agent"


def followup_node(state: RecipeGraphState) -> RecipeGraphState:
    """处理多轮追问。"""
    answer = answer_followup(
        state["question"],
        state.get("history") or [],
    )
    write_stream({"type": "token", "content": answer})
    return {
        **state,
        "selected_mode": "agent",
        "reason": state.get("reason") or "多轮追问，使用上下文解析和确定性工具。",
        "answer": answer,
    }


def meal_plan_node(state: RecipeGraphState) -> RecipeGraphState:
    """处理早餐、午餐、晚餐规划。"""
    meal_name = state.get("meal_name")
    answer = run_meal_plan(state["question"], meal_name, stream=False)
    write_stream({"type": "token", "content": answer})
    return {
        **state,
        "selected_mode": "agent",
        "reason": state.get("reason") or "餐次规划问题，使用规划工具。",
        "answer": answer,
    }


def rag_node(state: RecipeGraphState) -> RecipeGraphState:
    """运行固定 RAG 链。"""
    chunks = []
    for chunk in stream_answer_with_rag(state["question"]):
        chunks.append(chunk)
        write_stream({"type": "token", "content": chunk})

    return {
        **state,
        "selected_mode": "rag",
        "answer": "".join(chunks),
    }


def context_guard_node(state: RecipeGraphState) -> RecipeGraphState:
    """缺少上下文时先请求用户补充。"""
    answer = "我这里还没有上一轮推荐记录。你可以先让我推荐一道菜，或者直接告诉我想参考哪道菜。"
    write_stream({"type": "token", "content": answer})
    return {
        **state,
        "selected_mode": "agent",
        "answer": answer,
    }


def agent_node(state: RecipeGraphState) -> RecipeGraphState:
    """把问题交给 create_agent，由 Agent 决定直接回答或调用工具。"""
    question = build_contextual_question(
        state["question"],
        state.get("history") or [],
    )
    chunks = []
    for event in stream_agent(
        AGENT,
        question,
        thread_id=state.get("thread_id", "demo-user"),
    ):
        write_stream(event)
        if event["type"] == "token":
            chunks.append(event["content"])

    return {
        **state,
        "selected_mode": "agent",
        "answer": "".join(chunks),
    }


@lru_cache(maxsize=1)
def build_recipe_graph():
    """创建并缓存食谱助手 LangGraph。"""
    graph = StateGraph(RecipeGraphState)
    graph.add_node("route", route_node)
    graph.add_node("followup", followup_node)
    graph.add_node("meal_plan", meal_plan_node)
    graph.add_node("rag", rag_node)
    graph.add_node("context_guard", context_guard_node)
    graph.add_node("agent", agent_node)

    graph.add_edge(START, "route")
    graph.add_conditional_edges(
        "route",
        select_branch,
        {
            "followup": "followup",
            "meal_plan": "meal_plan",
            "rag": "rag",
            "context_guard": "context_guard",
            "agent": "agent",
        },
    )
    for node_name in ["followup", "meal_plan", "rag", "context_guard", "agent"]:
        graph.add_edge(node_name, END)

    return graph.compile()


def run_recipe_graph(
    question: str,
    mode: str = "auto",
    thread_id: str = "demo-user",
    history: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """运行食谱助手图并返回结果。"""
    graph = build_recipe_graph()
    result = graph.invoke(
        {
            "question": question,
            "mode": mode,
            "thread_id": thread_id,
            "history": history or [],
        }
    )
    return {
        "mode": result.get("selected_mode", mode),
        "reason": result.get("reason", ""),
        "answer": result.get("answer", ""),
    }


def stream_recipe_graph(
    question: str,
    mode: str = "auto",
    thread_id: str = "demo-user",
    history: list[dict[str, str]] | None = None,
):
    """流式运行食谱助手图，产出 route、tool_call、tool_result、token 事件。"""
    graph = build_recipe_graph()
    inputs = {
        "question": question,
        "mode": mode,
        "thread_id": thread_id,
        "history": history or [],
    }
    for event in graph.stream(inputs, stream_mode="custom"):
        yield event
