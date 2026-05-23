"""项目配置。

这个文件集中保存模型名、数据路径、Chroma 路径等配置。
后续如果要换模型、换数据集、换向量库目录，优先改这里。
"""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
STATE_DB_FILE = DATA_DIR / "agent_state.sqlite3"
RECIPES_FILE = DATA_DIR / "recipe_sample_1000_enhanced.json"
CHROMA_DIR = PROJECT_ROOT / "chroma_db_enhanced_v6"

CHAT_MODEL = "qwen2.5:3b"
EMBED_MODEL = "nomic-embed-text"
COLLECTION_NAME = "recipe_chunks"

CHUNK_SIZE = 300
CHUNK_OVERLAP = 50

RETRIEVER_K = 5
FINAL_K = 3
