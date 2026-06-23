"""
Agent 的五件工具

这是 Agent 最核心的设计环节。工具定义的质量直接决定 Agent 的行为质量。

▍为什么工具描述如此重要？
LLM 靠阅读函数的 docstring 来决定何时调用、传什么参数。
描述模糊 → Agent 不会用；描述错误 → Agent 乱用。

▍好工具的三条原则：
1. 单一职责：一个工具只做一件事
2. 清晰边界：明确说明"什么时候用这个，什么时候别用"
3. 结构化输出：返回内容要带着元数据（来源、分数等），方便 Agent 判断质量
"""
from langchain_core.tools import tool
from src.document.retriever import retrieve
from src.document.embedder import list_indexed_documents
from src.character.memory import search_character_memory, search_dialogue_memory, get_memory_stats
from src.config import WEB_SEARCH_RESULTS, RETRIEVAL_K


# ============================================================
# 工具 1：搜索知识库
# ============================================================
@tool
def search_knowledge_base(query: str) -> str:
    """
    在本地知识库中搜索与查询相关的文档片段。

    什么时候用：
    - 用户问的问题可能在已索引的文档中有答案
    - 需要查找某个概念的定义、某个话题的详细信息
    - 需要对比多个文档的观点

    什么时候不用：
    - 查询的是最新的实时信息（应该用 search_web）
    - 只是一般的闲聊问候

    参数：
    - query: 搜索查询，用自然语言描述想找什么
    """
    results = retrieve(query, k=4)

    if not results:
        return "知识库中未找到相关内容。"

    lines = [f"找到 {len(results)} 个相关片段：\n"]
    for i, r in enumerate(results, 1):
        lines.append(
            f"[{i}] 来源: {r['source']} | 相关度: {r['score']:.2f}\n"
            f"{r['content']}\n"
        )
    return "\n".join(lines)


# ============================================================
# 工具 2：搜索互联网
# ============================================================
@tool
def search_web(query: str) -> str:
    """
    搜索互联网获取最新信息。

    什么时候用：
    - 知识库中没有相关内容，或者内容已过时
    - 用户问的是实时信息（"最新"、"今天"、"最近"、"现在"）
    - 需要补充知识库之外的知识
    - 需要验证某个事实

    什么时候不用：
    - 知识库已经提供了足够完整的答案
    - 查询私人、本地的话题

    参数：
    - query: 搜索关键词（用英文搜索效果更好）
    """
    try:
        from duckduckgo_search import DDGS
        with DDGS() as ddgs:
            raw_results = list(ddgs.text(query, max_results=WEB_SEARCH_RESULTS))
    except Exception:
        # DuckDuckGo 可能被墙，返回提示而不是崩溃
        return (
            "互联网搜索暂时不可用（网络限制）。请尝试其他搜索关键词，"
            "或者依靠知识库中的内容回答问题。"
        )

    if not raw_results:
        return "未搜索到相关网页结果。"

    lines = [f"搜索到 {len(raw_results)} 条网页结果：\n"]
    for i, r in enumerate(raw_results, 1):
        lines.append(
            f"[{i}] {r.get('title', '无标题')}\n"
            f"    摘要: {r.get('body', '无摘要')[:200]}\n"
            f"    链接: {r.get('href', '无链接')}\n"
        )
    return "\n".join(lines)


# ============================================================
# 工具 3：获取文档原文
# ============================================================
@tool
def get_document_section(source_name: str, query: str = "") -> str:
    """
    获取知识库中某个文档的完整相关内容。

    与 search_knowledge_base 的区别：
    - search_knowledge_base：在整个知识库中模糊搜索，返回零散片段
    - get_document_section：只在一个文档中查找，适合深入阅读某个特定文档

    什么时候用：
    - 用户指定了要看某个文档（"把XX文档的内容给我看"）
    - search_knowledge_base 返回了某文档的片段，但需要看更多上下文

    参数：
    - source_name: 文档文件名
    - query: 可选，在文档中查找的关键词。不传则返回文档主要部分
    """
    results = retrieve(query or source_name, k=6, source_filter=source_name)

    # 如果指定文件名没找到，回退到全库搜索
    if not results:
        results = retrieve(query or source_name, k=6)

    if not results:
        return f"未找到文档 '{source_name}' 的相关内容。"

    lines = [f"文档 '{source_name}' 的相关内容：\n"]
    for i, r in enumerate(results, 1):
        lines.append(f"--- 片段 {i} (相关度: {r['score']:.2f}) ---\n{r['content']}\n")
    return "\n".join(lines)


# ============================================================
# 工具 4：列出已索引文档
# ============================================================
@tool
def list_documents() -> str:
    """
    列出知识库中所有已索引的文档。

    什么时候用：
    - 用户问"有哪些文档"、"知识库有什么"
    - 在回答用户问题前，需要了解知识库的范围
    - 用户的问题不够具体，需要先展示可用的文档
    """
    docs = list_indexed_documents()
    if not docs:
        return "知识库中还没有任何文档。请先上传文档。"

    lines = [f"知识库中共有 {len(docs)} 个文档：\n"]
    for d in docs:
        lines.append(f"- {d['source']} ({d['chunk_count']} chunks, 类型: {d['type']})")
    return "\n".join(lines)


# ============================================================
# 工具 5：搜索角色对话记忆
# ============================================================
@tool
def search_character_dialogue(speaker: str, query: str) -> str:
    """
    搜索某个游戏角色的对话记忆，找出该角色关于某个话题说过什么。

    什么时候用：
    - 用户问某个角色对某件事的看法/态度
    - 用户问角色的过去经历、性格特点
    - 用户想了解角色的说话风格
    - 需要查找角色在特定场景中的台词

    什么时候不用：
    - 查询的是现实世界的知识（应该用 search_knowledge_base 或 search_web）
    - 用户没有指定具体角色

    参数：
    - speaker: 角色名（如"文乃"、"美岬"）
    - query: 搜索话题，用自然语言描述想了解什么
    """
    stats = get_memory_stats()
    if not stats.get("imported"):
        return "角色对话记忆尚未导入。请先在「角色记忆管理」中导入游戏对话数据。"

    results = search_character_memory(query, speaker, k=RETRIEVAL_K)

    if not results:
        available = ", ".join(stats.get("speakers", {}).keys())
        return (
            f"未找到「{speaker}」关于「{query}」的对话记忆。\n"
            f"可用角色：{available}"
        )

    lines = [f"「{speaker}」关于「{query}」的 {len(results)} 条记忆：\n"]
    for i, r in enumerate(results, 1):
        lines.append(
            f"[{i}] {r['content']}\n"
            f"    相关度: {r['score']:.2f} | 路线: {r['route']} | {r['file']}\n"
        )
    return "\n".join(lines)


# ============================================================
# 工具 6：搜索游戏场景
# ============================================================
@tool
def search_game_scenes(query: str, speaker: str = "") -> str:
    """
    搜索游戏对话场景，不限角色或可选过滤角色。

    与 search_character_dialogue 的区别：
    - search_character_dialogue：聚焦单个角色的记忆
    - search_game_scenes：搜索整个游戏对话库，适合查找场景描述、事件、多人对话

    什么时候用：
    - 用户问某个事件/场景（"XX事件是怎么回事"）
    - 需要了解剧情的上下文
    - 查找多个角色之间的互动

    参数：
    - query: 搜索话题
    - speaker: 可选，限定角色。不传则搜索全部角色
    """
    stats = get_memory_stats()
    if not stats.get("imported"):
        return "角色对话记忆尚未导入。请先在「角色记忆管理」中导入游戏对话数据。"

    s = speaker.strip() if speaker else None
    results = search_dialogue_memory(query, k=RETRIEVAL_K, speaker=s)

    if not results:
        scope = f"「{speaker}」" if speaker else "所有角色"
        return f"未找到与「{query}」相关的场景对话。（搜索范围: {scope}）"

    scope = f"「{speaker}」" if speaker else "所有角色"
    lines = [f"场景搜索「{query}」({scope}) — {len(results)} 条结果：\n"]
    for i, r in enumerate(results, 1):
        lines.append(
            f"[{i}] {r['content']}\n"
            f"    相关度: {r['score']:.2f} | 路线: {r['route']} | {r['file']}\n"
        )
    return "\n".join(lines)


# ============================================================
# 所有工具列表（供 Agent 使用）
# ============================================================
ALL_TOOLS = [
    search_knowledge_base,
    search_web,
    get_document_section,
    list_documents,
    search_character_dialogue,
    search_game_scenes,
]
