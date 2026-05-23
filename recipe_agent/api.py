"""FastAPI 接口。

启动：
uvicorn recipe_agent.api:app --host 127.0.0.1 --port 8000
"""

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from recipe_agent.service import answer_chat, stream_chat


app = FastAPI(title="LangChain 食谱助手 API")
WEB_DIR = Path(__file__).resolve().parents[1] / "web"


class ChatRequest(BaseModel):
    """聊天请求。"""

    question: str = Field(description="用户问题")
    mode: str = Field(default="auto", description="auto、rag 或 agent")
    thread_id: str = Field(default="demo-user", description="会话 ID")


@app.get("/health")
def health():
    """健康检查。"""
    return {"status": "ok"}


@app.post("/chat")
def chat(request: ChatRequest):
    """一次性返回完整回答。"""
    return answer_chat(
        question=request.question,
        mode=request.mode,
        thread_id=request.thread_id,
    )


@app.post("/chat/stream")
def chat_stream(request: ChatRequest):
    """流式返回回答。"""
    return StreamingResponse(
        stream_chat(
            question=request.question,
            mode=request.mode,
            thread_id=request.thread_id,
        ),
        media_type="text/plain; charset=utf-8",
    )


app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
