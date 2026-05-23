# LangChain 食谱助手

这是一个整理后的正式项目版本，用来把前面学过的 LangChain 组件串起来：

```text
Document -> Splitter -> Embedding -> Chroma
Retriever -> Hybrid Retriever -> Rerank
Router -> RAG Chain -> Streaming
Tool -> create_agent -> LangGraph -> SQLite State
```

## 运行前提

需要先启动 Ollama，并确保本地已有模型：

```powershell
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
```

安装 Python 依赖：

```powershell
pip install -r requirements.txt
```

## 默认自动模式

```powershell
cd "E:\agent\recipe_langchain_agent"
& "E:\agent\.venv314\Scripts\python.exe" -m recipe_agent.main "西红柿炒鸡蛋怎么做？"
```

默认使用 auto 模式：先判断走 RAG 还是 Agent。
当前策略是 Agent 优先：推荐、预算、早餐/午餐/晚餐建议、规划、比较、分类、多轮上下文等问题会进入 Agent；
只有非常普通的单道菜谱详情问题，例如“西红柿炒鸡蛋怎么做”“拔丝地瓜需要哪些食材”，才直接走 RAG。

如果不带问题运行，会进入默认多轮模式：

```powershell
& "E:\agent\.venv314\Scripts\python.exe" -m recipe_agent.main
```

程序会一直等待输入，直到输入 `exit` 或 `quit` 退出。每一轮都会自动判断走 RAG 还是 Agent。

## 非流式 RAG 模式

```powershell
& "E:\agent\.venv314\Scripts\python.exe" -m recipe_agent.main --mode rag --no-stream "西红柿炒鸡蛋怎么做？"
```

## Agent 多轮模式

```powershell
& "E:\agent\.venv314\Scripts\python.exe" -m recipe_agent.main --mode agent
```

Agent 模式默认流式输出，并会显示工具调用过程：

```text
调用工具：
get_recipe_detail
工具参数：
{
  "dish_name": "西红柿炒鸡蛋"
}

工具结果摘要：
...

AI：
...
```

如果想关闭流式输出和工具过程展示：

```powershell
& "E:\agent\.venv314\Scripts\python.exe" -m recipe_agent.main --mode agent --no-stream "西红柿炒鸡蛋怎么做？"
```

## FastAPI 接口

启动 API：

```powershell
cd "E:\agent\recipe_langchain_agent"
& "E:\agent\.venv314\Scripts\python.exe" -m uvicorn recipe_agent.api:app --host 127.0.0.1 --port 8000
```

启动后可以直接打开前端页面：

```text
http://127.0.0.1:8000/
```

健康检查：

```powershell
curl.exe http://127.0.0.1:8000/health
```

一次性回答：

```powershell
curl.exe -X POST http://127.0.0.1:8000/chat `
  -H "Content-Type: application/json" `
  -d "{\"question\":\"西红柿炒鸡蛋怎么做？\",\"mode\":\"auto\",\"thread_id\":\"demo-user\"}"
```

流式回答：

```powershell
curl.exe -X POST http://127.0.0.1:8000/chat/stream `
  -H "Content-Type: application/json" `
  -d "{\"question\":\"帮我规划七天午餐，要求不重样\",\"mode\":\"auto\",\"thread_id\":\"demo-user\"}"
```

## 当前 Agent 工具

```text
recipe_knowledge_search   语义检索菜谱知识库
get_recipe_detail         根据菜名查找菜谱详情
find_cheaper_recipes      根据参考菜名寻找更便宜替代菜
recommend_by_budget       根据预算推荐菜谱
search_by_ingredient      根据食材搜索菜谱
list_categories           列出当前菜谱分类
build_breakfast_plan      生成多天早餐计划
build_lunch_plan          生成多天午餐计划
build_dinner_plan         生成多天晚餐计划
build_full_day_diet_plan  生成包含早午晚三餐的饮食计划
```

## 数据增强

项目默认读取增强版数据：

```text
data/recipe_sample_1000_enhanced.json
```

增强字段包括：

```text
meal_tags       适合餐次
difficulty      难度
cooking_time    预计制作时间
taste_tags      口味标签
dish_type       菜品类型
nutrition_tags  营养标签
diet_goal_tags  饮食目标标签
audience_tags   适用人群
health_score    健康/减脂适合度评分
planning_priority 规划优先级
is_main_dish    是否适合作为主菜
quality_flags   数据质量标记
synonyms        同义菜名
user_queries    常见问法
recommend_reason 推荐理由
```

如果修改了原始数据，可以重新生成增强版：

```powershell
& "E:\agent\.venv314\Scripts\python.exe" scripts\enhance_recipes.py
```

## 数据质量报告

可以生成数据质量报告，查看菜品类型、餐次、饮食目标、质量标记等分布：

```powershell
& "E:\agent\.venv314\Scripts\python.exe" scripts\data_quality_report.py
```

报告输出到：

```text
data/data_quality_report.json
```

## 状态持久化

项目使用 SQLite 保存会话历史和结构化状态：

```text
data/agent_state.sqlite3
```

该文件是本地运行状态，不建议提交到 Git。

## 目录说明

```text
data/                         原始菜谱 JSON 数据
scripts/enhance_recipes.py    生成增强版菜谱数据
scripts/data_quality_report.py 生成数据质量报告
chroma_db_enhanced_v*/        第一次运行后生成的本地 Chroma 向量库
recipe_agent/main.py          项目启动入口
recipe_agent/config.py        配置
recipe_agent/data_quality.py  数据清洗和字段增强规则
recipe_agent/models.py        LLM 和 Embedding
recipe_agent/data.py          数据读取
recipe_agent/documents.py     JSON 转 Document
recipe_agent/splitters.py     文本切片
recipe_agent/vectorstore.py   Chroma 向量库
recipe_agent/retrievers.py    混合检索
recipe_agent/rerank.py        重排序
recipe_agent/rag.py           RAG 链和流式输出
recipe_agent/router.py        自动判断 RAG / Agent
recipe_agent/tools.py         Agent 工具
recipe_agent/agent.py         create_agent 智能体
recipe_agent/graph.py         LangGraph 流程编排
recipe_agent/service.py       可复用问答服务层
recipe_agent/state_store.py   SQLite 状态持久化
recipe_agent/api.py           FastAPI HTTP 接口
recipe_agent/cli.py           命令行交互
web/index.html                浏览器聊天前端
```
