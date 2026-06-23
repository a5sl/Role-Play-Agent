"""
嵌入与向量存储 —— 将文本转为向量并存入 ChromaDB。

▎这是 Agent "理解"文档的方式：

1. 用户问："Agent 有哪些核心概念？"
2. 这句话被转成向量 [0.12, -0.34, 0.56, ...] （384 个数字）
3. ChromaDB 在向量空间中找距离最近的 chunks
4. 返回语义上最相关的内容

▎关键认知：
Agent 并不"理解"文档内容 —— 是 Embedding 模型把语义相似度
转化成了向量空间中的几何距离。越近 = 越相关。

▎为什么 Embedding 和 Chat 模型要分开？
- Embedding 模型：专做一件事——把文本转成向量。小而快，本地运行。
- Chat 模型（Claude）：做推理、生成、工具调用。大而强，云端运行。
把两者分开是最佳实践：检索用便宜的 Embedding，生成用强的大模型。
"""
import os
from typing import List, Optional, Dict, Any
from chromadb import PersistentClient
from chromadb.config import Settings
from langchain_core.documents import Document
from sentence_transformers import SentenceTransformer
from src.config import VECTOR_DB_DIR, EMBEDDING_MODEL

# ============================================================
# ChromaDB 客户端（模块级单例，避免重复初始化）
# ============================================================
_chroma_client: Optional[PersistentClient] = None


def _get_chroma_client() -> PersistentClient:
    """获取 ChromaDB 客户端（懒加载单例）"""
    global _chroma_client
    if _chroma_client is None:
        os.makedirs(str(VECTOR_DB_DIR), exist_ok=True)
        _chroma_client = PersistentClient(
            path=str(VECTOR_DB_DIR),
            settings=Settings(anonymized_telemetry=False)
        )
    return _chroma_client


# ============================================================
# Embedding 模型（模块级单例，首次加载 ~80MB，后续复用）
# ============================================================
_embedding_model: Optional[SentenceTransformer] = None


def _get_embedding_model() -> SentenceTransformer:
    """获取 Embedding 模型（懒加载单例）"""
    global _embedding_model
    if _embedding_model is None:
        print(f"[...] Loading embedding model: {EMBEDDING_MODEL}...")
        _embedding_model = SentenceTransformer(EMBEDDING_MODEL)
        print(f"   [OK] Loaded (dim: {_embedding_model.get_embedding_dimension()})")
    return _embedding_model


# ============================================================
# 公开 API
# ============================================================

def embed_texts(texts: List[str]) -> List[List[float]]:
    """将文本列表转为向量列表"""
    model = _get_embedding_model()
    embeddings = model.encode(texts, normalize_embeddings=True)
    return embeddings.tolist()


def embed_query(query: str) -> List[float]:
    """将查询文本转为单个向量"""
    model = _get_embedding_model()
    embedding = model.encode([query], normalize_embeddings=True)
    return embedding[0].tolist()


def get_collection(collection_name: str = "knowledge_base"):
    """
    获取或创建 ChromaDB collection。

    Collection 类似于关系数据库中的"表"。
    我们默认用一个 collection 存所有文档，
    通过 metadata 中的 source 字段区分不同文档。
    """
    client = _get_chroma_client()
    return client.get_or_create_collection(name=collection_name)


def add_documents(chunks: List[Document], collection_name: str = "knowledge_base"):
    """
    将文档 chunks 嵌入后存入 ChromaDB。

    参数：
    - chunks: 分块后的 Document 列表
    - collection_name: 存入哪个 collection

    这一步做的事：
    1. 提取所有 chunk 的文本
    2. 用 Embedding 模型转为向量
    3. 把文本 + 向量 + metadata 一起存入 ChromaDB
    """
    collection = get_collection(collection_name)

    texts = [doc.page_content for doc in chunks]
    metadatas = [doc.metadata for doc in chunks]
    ids = [
        f"{doc.metadata.get('source', 'unknown')}_chunk_{doc.metadata.get('chunk_index', i)}"
        for i, doc in enumerate(chunks)
    ]

    print(f"[embed] Embedding {len(texts)} chunks...")
    embeddings = embed_texts(texts)

    collection.add(
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas,
        ids=ids,
    )
    print(f"[OK] Stored in ChromaDB (collection: {collection_name})")


def delete_document(source_name: str, collection_name: str = "knowledge_base"):
    """
    从向量库中删除某个文档的所有 chunks。
    通过 metadata 中的 source 字段过滤。
    """
    collection = get_collection(collection_name)
    # ChromaDB 的 get 可以按 metadata 过滤
    results = collection.get(
        where={"source": source_name}
    )
    if results["ids"]:
        collection.delete(ids=results["ids"])
        print(f"[del] Deleted {len(results['ids'])} chunks (doc: {source_name})")
    else:
        print(f"[!] Document not found: {source_name}")


def list_indexed_documents(collection_name: str = "knowledge_base") -> List[Dict[str, Any]]:
    """
    列出向量库中已索引的所有文档。
    返回每个文档的统计信息。
    """
    collection = get_collection(collection_name)
    results = collection.get()

    if not results["ids"]:
        return []

    # 按 source 分组统计
    doc_stats = {}
    for meta in results["metadatas"]:
        source = meta.get("source", "unknown")
        if source not in doc_stats:
            doc_stats[source] = {"source": source, "chunk_count": 0, "type": meta.get("type", "unknown")}
        doc_stats[source]["chunk_count"] += 1

    return list(doc_stats.values())
