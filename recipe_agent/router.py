"""模式路由。

Router 负责根据用户问题判断应该走固定 RAG，还是走 Agent。
这一步不是最终回答问题，只是做路线选择。
"""

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from recipe_agent.models import get_chat_model


class RouteDecision(BaseModel):
    """路由判断结果。"""

    mode: str = Field(description="只能是 rag 或 agent")
    reason: str = Field(default="", description="简短说明为什么选择这个模式")


def choose_mode_by_rule(question):
    """用简单规则判断明显应该走哪个模式。"""
    context_keywords = [
        "继续",
        "刚刚",
        "刚才",
        "上次",
        "上一个",
        "前面",
        "刚推荐",
        "你推荐",
        "类似",
        "其他类似",
    ]
    task_keywords = [
        "我喜欢什么",
        "记住",
        "多轮",
        "计划",
        "规划",
        "比较",
        "分类",
        "有哪些类",
        "有哪些菜品",
        "列出",
        "推荐",
        "适合",
        "简单",
        "方便",
        "不重样",
        "预算",
        "左右",
        "以内",
        "便宜",
        "经济",
        "实惠",
        "早餐",
        "午餐",
        "晚餐",
        "一人",
        "单人",
        "孩子",
        "老人",
        "减脂",
        "清淡",
        "微辣",
        "类似",
    ]
    ordinary_recipe_keywords = [
        "做法",
        "怎么做",
        "步骤",
        "食材",
        "价格",
        "多少钱",
        "需要什么",
        "怎么炒",
        "怎么煮",
        "怎么蒸",
    ]

    if any(keyword in question for keyword in context_keywords):
        return RouteDecision(mode="agent", reason="问题依赖上一轮上下文。")
    if any(keyword in question for keyword in task_keywords):
        return RouteDecision(mode="agent", reason="问题需要工具调用或多步处理。")
    if any(keyword in question for keyword in ordinary_recipe_keywords):
        return RouteDecision(mode="rag", reason="这是普通单道菜谱详情问答。")

    return RouteDecision(mode="agent", reason="默认优先进入 Agent，由 Agent 判断是否调用工具。")


def build_router_chain():
    """创建路由判断 chain。"""
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """
你负责给餐饮助手选择运行模式。

可选模式：
1. rag：只适合非常普通的单道菜谱详情问答，例如“西红柿炒鸡蛋怎么做”“拔丝地瓜需要哪些食材”。
2. agent：适合大多数问题，包括推荐、预算、早餐/午餐/晚餐建议、规划、比较、多轮上下文、分类查询、需要连续使用工具的问题。

规则：
- 默认优先选择 agent。
- 只有用户明确问某一道菜的做法、步骤、食材或价格时，选择 rag。
- “推荐/适合/简单/方便/预算/早餐/午餐/晚餐/规划/比较/类似/分类”等问题选择 agent。
- 如果问题依赖前文、包含“继续、刚才、上一个、我喜欢什么”等上下文表达，选择 agent。
- 如果用户要求多步处理、规划、比较多个选择，选择 agent。
- mode 只能返回 rag 或 agent。
""",
            ),
            ("user", "{question}"),
        ]
    )
    return prompt | get_chat_model().with_structured_output(RouteDecision)


def choose_mode(question):
    """根据用户问题选择 rag 或 agent。"""
    rule_decision = choose_mode_by_rule(question)
    if rule_decision:
        return rule_decision

    try:
        decision = build_router_chain().invoke({"question": question})
    except Exception as error:
        return RouteDecision(
            mode="agent",
            reason=f"Router 输出解析失败，回退到默认 Agent：{type(error).__name__}",
        )

    if decision.mode not in {"rag", "agent"}:
        return RouteDecision(mode="agent", reason="路由结果无效，回退到默认 Agent。")
    if not decision.reason:
        decision.reason = "Router 选择了该模式。"
    return decision
