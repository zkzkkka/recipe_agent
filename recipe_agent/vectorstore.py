"""Chroma 向量库。

这个文件负责创建或加载本地 Chroma。
第一次运行会把菜谱 chunks 转成向量并保存，后续运行直接加载本地向量库。
"""

from langchain_chroma import Chroma

from recipe_agent.config import CHROMA_DIR, COLLECTION_NAME
from recipe_agent.models import get_embeddings
from recipe_agent.splitters import build_chunks


def build_vectorstore():
    """从 chunks 创建 Chroma 向量库。"""
    chunks = build_chunks(limit=None)
    return Chroma.from_documents(
        documents=chunks,
        embedding=get_embeddings(),
        collection_name=COLLECTION_NAME,
        persist_directory=str(CHROMA_DIR),
        collection_metadata={
            "hnsw:space": "cosine",
        },
    )


def load_vectorstore():
    """加载已经存在的 Chroma 向量库。"""
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=str(CHROMA_DIR),
    )


def get_vectorstore():
    """如果向量库存在就加载，否则创建。"""
    if CHROMA_DIR.exists():
        return load_vectorstore()
    return build_vectorstore()
