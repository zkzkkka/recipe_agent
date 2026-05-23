"""格式化工具。

这个文件负责把检索到的 Document 转成模型容易阅读的上下文文本。
"""


def format_docs(documents):
    """把 Document 列表格式化为 RAG 上下文。"""
    blocks = []
    for document in documents:
        metadata = document.metadata
        source = metadata.get("source")
        item_id = metadata.get("id")
        dish = metadata.get("dish")
        blocks.append(
            f"来源：{source} 第 {item_id} 条；菜品：{dish}\n"
            f"{document.page_content}"
        )
    return "\n\n---\n\n".join(blocks)

