"""LangChain Agent。

这个文件使用 create_agent 创建智能体。
和固定 RAG Chain 不同，Agent 会自己决定是否调用工具。
"""

from langchain.agents import create_agent
from langchain_core.messages import ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from recipe_agent.models import get_chat_model
from recipe_agent.tools import build_tools


def build_agent():
    """创建带短期对话记忆的 LangChain Agent。"""
    return create_agent(
        model=get_chat_model(),
        tools=build_tools(),
        checkpointer=InMemorySaver(),
        system_prompt=(
            "你是一个餐饮助手。"
            "你可以根据问题选择合适工具："
            "查具体菜名用 get_recipe_detail；"
            "按预算推荐用 recommend_by_budget；"
            "按食材搜索用 search_by_ingredient；"
            "查分类用 list_categories；"
            "规划多天早餐用 build_breakfast_plan；"
            "规划多天午餐用 build_lunch_plan；"
            "规划多天晚餐用 build_dinner_plan；"
            "规划减肥、减脂、全天饮食或一日三餐用 build_full_day_diet_plan；"
            "开放式菜谱知识问答用 recipe_knowledge_search。"
            "请只根据工具返回的资料回答，不要编造资料里没有的信息。"
            "如果资料包含来源，请在回答末尾写出来源。"
        ),
    )


def ask_agent(agent, question, thread_id="demo-user"):
    """向 Agent 提问。"""
    result = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": question,
                }
            ]
        },
        config={
            "configurable": {
                "thread_id": thread_id,
            }
        },
    )
    return result["messages"][-1].content


def compact_tool_output(content, max_length=500):
    """压缩工具输出，避免命令行里打印太长。"""
    text = str(content or "").strip()
    if len(text) <= max_length:
        return text
    return text[:max_length] + "\n...（工具结果已截断）"


def stream_agent(agent, question, thread_id="demo-user"):
    """流式运行 Agent，并产出工具调用事件和最终回答 token。"""
    inputs = {
        "messages": [
            {
                "role": "user",
                "content": question,
            }
        ]
    }
    config = {
        "configurable": {
            "thread_id": thread_id,
        }
    }
    shown_tool_call_ids = set()

    for message, metadata in agent.stream(
        inputs,
        config=config,
        stream_mode="messages",
    ):
        tool_calls = getattr(message, "tool_calls", []) or []
        for tool_call in tool_calls:
            tool_call_id = tool_call.get("id")
            if tool_call_id in shown_tool_call_ids:
                continue
            shown_tool_call_ids.add(tool_call_id)
            yield {
                "type": "tool_call",
                "name": tool_call.get("name"),
                "args": tool_call.get("args") or {},
            }

        if isinstance(message, ToolMessage):
            yield {
                "type": "tool_result",
                "name": message.name,
                "content": compact_tool_output(message.content),
            }
            continue

        content = getattr(message, "content", "")
        if content:
            yield {
                "type": "token",
                "content": content,
            }
