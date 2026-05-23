"""检索器。

这里构建 Hybrid Retriever：
- BM25 适合关键词和菜名精确匹配。
- Chroma 适合语义相似检索。
- EnsembleRetriever 负责融合两类检索结果。
"""

import re
import sys

from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever

from recipe_agent.config import RETRIEVER_K
from recipe_agent.splitters import build_chunks
from recipe_agent.vectorstore import get_vectorstore


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def chinese_preprocess(text):
    """给 BM25 使用的简易中文分词。"""
    tokens = []
    for part in re.findall(r"[A-Za-z0-9]+|[\u4e00-\u9fff]", text):
        tokens.append(part.lower())
    return tokens


def build_bm25_retriever():
    """创建 BM25 关键词检索器。"""
    retriever = BM25Retriever.from_documents(
        build_chunks(limit=None),
        preprocess_func=chinese_preprocess,
    )
    retriever.k = RETRIEVER_K
    return retriever


def build_chroma_retriever():
    """创建 Chroma 向量检索器。"""
    return get_vectorstore().as_retriever(search_kwargs={"k": RETRIEVER_K})


def build_hybrid_retriever():
    """创建混合检索器。"""
    return EnsembleRetriever(
        retrievers=[build_bm25_retriever(), build_chroma_retriever()],
        weights=[0.6, 0.4],
    )
