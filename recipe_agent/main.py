"""包内启动文件。

推荐从项目根目录运行：

python -m recipe_agent.main

如果直接运行这个文件，也会自动把项目根目录加入 Python 搜索路径。
"""

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from recipe_agent.cli import main


if __name__ == "__main__":
    raise SystemExit(main())
