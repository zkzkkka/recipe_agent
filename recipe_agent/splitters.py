"""文本切片。

这个文件负责把较长的 Document 切成 chunk。
切片后的 chunk 才更适合放进向量库检索。
"""

from langchain_text_splitters import RecursiveCharacterTextSplitter

from recipe_agent.documents import load_search_documents


def build_chunks(limit=None):
    """构建进入检索器和向量库的 chunks。

    检索专用 Document 已经去掉了长步骤和不重要字段，默认保持一条菜谱一个
    chunk，避免切出只有价格或标签的小碎片。只有极少数过长文本才继续切分。
    """
    documents = load_search_documents(limit=limit)
    long_documents = [
        document for document in documents if len(document.page_content) > 900
    ]
    normal_documents = [
        document for document in documents if len(document.page_content) <= 900
    ]
    if not long_documents:
        return normal_documents

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=100,
    )
    return normal_documents + splitter.split_documents(long_documents)
