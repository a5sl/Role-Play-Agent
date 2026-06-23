"""
检索器 —— 把查询转为向量，在 ChromaDB 中找最相关的 chunks。

▎这是 RAG 的核心链路：
用户问题 → Embedding → 向量相似度搜索 → Top-K chunks → 拼接成上下文 → 送给 Claude

▎检索质量决定了 Agent 回答质量的上限。
如果检索到的 chunks 不相关，Claude 再强也给不出好答案。
这就是为什么"分块策略 + Embedding 模型 + 检索参数"值得你反复实验。
"""
from typing import List, Dict, Any, Optional
from .embedder import embed_query, get_collection
from src.config import RETRIEVAL_K


def retrieve(
    query: str,
    k: int = RETRIEVAL_K,
    source_filter: Optional[str] = None,
    collection_name: str = "knowledge_base",
) -> List[Dict[str, Any]]:
    """
    语义检索：根据查询文本返回最相关的文档 chunks。

    参数：
    - query: 自然语言查询
    - k: 返回最相关的前 k 个 chunks
    - source_filter: 可选，限定只在某个文档中检索
    - collection_name: ChromaDB collection 名

    返回：
    [
        {
            "content": "文档片段文本...",
            "source": "报告.pdf",
            "page": 3,
            "chunk_index": 12,
            "score": 0.87   # 相似度分数（越高越相关）
        },
        ...
    ]
    """
    collection = get_collection(collection_name)

    # 生成查询向量
    query_embedding = embed_query(query)

    # 构建过滤条件
    where_filter = None
    if source_filter:
        where_filter = {"source": source_filter}

    # 执行检索
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=k,
        where=where_filter,
        include=["documents", "metadatas", "distances"]
    )

    # 整理结果
    formatted = []
    if results["ids"] and results["ids"][0]:
        for i, doc_id in enumerate(results["ids"][0]):
            distance = results["distances"][0][i] if results["distances"] else 0

            # L2 squared on normalized vectors: range [0, 4] → 转换为 [0, 1] 相似度
            similarity = max(0.0, 1.0 - distance / 2.0)

            formatted.append({
                "content": results["documents"][0][i],
                "source": results["metadatas"][0][i].get("source", "unknown"),
                "page": results["metadatas"][0][i].get("page", None),
                "chunk_index": results["metadatas"][0][i].get("chunk_index", None),
                "score": round(similarity, 4),
            })

    return formatted


def retrieve_with_context(
    query: str,
    k: int = RETRIEVAL_K,
    collection_name: str = "knowledge_base",
) -> str:
    """
    检索并拼接成一段上下文文本，直接喂给 Claude。

    这是 RAG 的"最后一公里"：
    原始检索结果 → 格式化为 Claude 能理解的 Prompt 片段
    """
    results = retrieve(query, k=k, collection_name=collection_name)

    if not results:
        return "（知识库中未找到相关内容）"

    parts = []
    for i, r in enumerate(results, 1):
        source_info = f"{r['source']}"
        if r.get("page"):
            source_info += f" 第{r['page']}页"
        parts.append(
            f"[片段 {i}] 来源: {source_info} (相关度: {r['score']:.2f})\n"
            f"{r['content']}"
        )

    return "\n\n---\n\n".join(parts)
