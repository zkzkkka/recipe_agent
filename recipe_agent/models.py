"""模型工厂。

这个文件负责创建 LangChain 使用的聊天模型和 embedding 模型。
目前使用本地 Ollama，因此需要先启动 Ollama，并确保模型已经 pull 到本地。
"""

from langchain_ollama import ChatOllama, OllamaEmbeddings

from recipe_agent.config import CHAT_MODEL, EMBED_MODEL


def get_chat_model():
    """创建聊天模型。"""
    return ChatOllama(
        model=CHAT_MODEL,
        temperature=0,
    )


def get_embeddings():
    """创建向量模型。"""
    return OllamaEmbeddings(model=EMBED_MODEL)

