"""
Character Memory Store — 角色对话记忆的向量存储与检索

Phase 6: 将清洗后的游戏对话导入 ChromaDB，支持按角色/场景进行语义检索。
这是 Phase 7（角色 Agent）的基础设施。

设计原则：
- 复用 document/embedder.py 的 Embedding 模型和 ChromaDB 客户端
- 使用独立 collection（character_memory）与知识库文档分离
- 每条 chunk 携带角色、文件、路线、章节等元数据，支持精确过滤
"""
import json
from typing import List, Dict, Any, Optional

from src.document.embedder import embed_texts, embed_query, get_collection, _get_chroma_client
from src.config import RETRIEVAL_K


# ============================================================
# 导入
# ============================================================

def import_dialogues(
    jsonl_path: str,
    collection_name: str = "character_memory",
    batch_size: int = 500,
    max_lines: int = 0,
) -> Dict[str, Any]:
    """
    将清洗后的对话 JSONL 导入 ChromaDB。

    每条对话作为一个 chunk，文本格式为 "[speaker]: text"。
    元数据包含 speaker, file, route, chapter, scene, line_number。

    返回统计信息。
    """
    # 加载 JSONL
    lines = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                lines.append(json.loads(line))

    if max_lines and max_lines > 0:
        lines = lines[:max_lines]

    total = len(lines)
    print(f"[memory] Loading {total} dialogue lines from {jsonl_path}")

    collection = get_collection(collection_name)

    speakers = set()
    routes = set()
    files = set()
    texts = []
    metadatas = []
    ids = []

    for i, entry in enumerate(lines):
        speaker = entry.get("speaker", "") or "旁白"
        text = entry.get("text", "")

        formatted = f"[{speaker}]: {text}" if speaker != "旁白" else text

        texts.append(formatted)
        metadatas.append({
            "speaker": speaker,
            "file": entry.get("file", ""),
            "segment_id": entry.get("segment_id", ""),
            "route": entry.get("route", ""),
            "chapter": entry.get("chapter", ""),
            "scene": entry.get("scene", ""),
            "line_number": entry.get("line_number", 0),
            "text_type": entry.get("text_type", ""),
        })
        ids.append(f"dialogue_{entry.get('segment_id', i)}")
        speakers.add(speaker)
        routes.add(entry.get("route", ""))
        files.add(entry.get("file", ""))

    # 批量嵌入
    print(f"[memory] Embedding {total} lines (batches of {batch_size})...")
    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        batch_texts = texts[start:end]
        batch_metadatas = metadatas[start:end]
        batch_ids = ids[start:end]

        embeddings = embed_texts(batch_texts)
        collection.add(
            documents=batch_texts,
            embeddings=embeddings,
            metadatas=batch_metadatas,
            ids=batch_ids,
        )

        if end % (batch_size * 2) == 0 or end == total:
            print(f"  ... {end}/{total} embedded")

    stats = {
        "imported": total,
        "speakers": sorted(speakers),
        "routes": sorted(routes),
        "files": len(files),
        "collection": collection_name,
    }
    print(f"[OK] Imported {total} lines ({len(speakers)} speakers, "
          f"{len(routes)} routes, {len(files)} files)")
    return stats


# ============================================================
# 检索
# ============================================================

def search_character_memory(
    query: str,
    speaker: str,
    k: int = RETRIEVAL_K,
    collection_name: str = "character_memory",
) -> List[Dict[str, Any]]:
    """
    检索特定角色的对话记忆。

    搜索与 query 语义相似的对话片段，限定为指定 speaker。
    """
    collection = get_collection(collection_name)
    query_embedding = embed_query(query)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=k,
        where={"speaker": speaker},
        include=["documents", "metadatas", "distances"],
    )

    return _format_results(results)


def search_dialogue_memory(
    query: str,
    k: int = RETRIEVAL_K,
    speaker: Optional[str] = None,
    route: Optional[str] = None,
    collection_name: str = "character_memory",
) -> List[Dict[str, Any]]:
    """
    搜索对话记忆（可选按角色/路线过滤）。
    """
    collection = get_collection(collection_name)
    query_embedding = embed_query(query)

    # 构建过滤条件
    where = None
    if speaker and route:
        where = {"$and": [{"speaker": speaker}, {"route": route}]}
    elif speaker:
        where = {"speaker": speaker}
    elif route:
        where = {"route": route}

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=k,
        where=where,
        include=["documents", "metadatas", "distances"],
    )

    return _format_results(results)


def _format_results(results) -> List[Dict[str, Any]]:
    """统一格式化 ChromaDB 查询结果"""
    formatted = []
    if results["ids"] and results["ids"][0]:
        for i in range(len(results["ids"][0])):
            distance = results["distances"][0][i] if results["distances"] else 0
            # L2 squared on normalized vectors: range [0, 4] → 转换为 [0, 1] 相似度
            similarity = max(0.0, 1.0 - distance / 2.0)
            meta = results["metadatas"][0][i]
            formatted.append({
                "content": results["documents"][0][i],
                "speaker": meta.get("speaker", ""),
                "file": meta.get("file", ""),
                "segment_id": meta.get("segment_id", ""),
                "route": meta.get("route", ""),
                "chapter": meta.get("chapter", ""),
                "text_type": meta.get("text_type", ""),
                "score": round(similarity, 4),
            })

    return formatted


def retrieve_character_context(
    query: str,
    speaker: str,
    k: int = RETRIEVAL_K,
    collection_name: str = "character_memory",
) -> str:
    """
    检索并格式化为上下文字符串，可直接注入 LLM Prompt。
    供 Phase 7 Character Agent 的 Dynamic Context 使用。
    """
    results = search_character_memory(query, speaker, k, collection_name)

    if not results:
        return f"（未找到 {speaker} 关于「{query}」的对话记忆）"

    parts = [f"[{speaker} 的记忆 — 「{query}」]"]
    for i, r in enumerate(results, 1):
        parts.append(
            f"[{i}] {r['content']}  "
            f"(相关度: {r['score']:.2f}, {r['file']})"
        )

    return "\n".join(parts)


# ============================================================
# 管理
# ============================================================

def get_memory_stats(collection_name: str = "character_memory") -> Dict[str, Any]:
    """
    获取已导入对话的记忆统计信息。
    """
    collection = get_collection(collection_name)
    results = collection.get()

    if not results["ids"]:
        return {"imported": False, "total_lines": 0, "collection": collection_name}

    speaker_counts: Dict[str, int] = {}
    route_counts: Dict[str, int] = {}
    for meta in results["metadatas"]:
        sp = meta.get("speaker", "unknown")
        speaker_counts[sp] = speaker_counts.get(sp, 0) + 1
        rt = meta.get("route", "unknown")
        route_counts[rt] = route_counts.get(rt, 0) + 1

    return {
        "imported": True,
        "total_lines": len(results["ids"]),
        "speakers": speaker_counts,
        "routes": route_counts,
        "collection": collection_name,
    }


def list_characters(collection_name: str = "character_memory") -> List[str]:
    """列出所有已导入的角色名"""
    stats = get_memory_stats(collection_name)
    if not stats["imported"]:
        return []
    return sorted(stats["speakers"].keys())


def delete_memory(collection_name: str = "character_memory"):
    """删除整个记忆 collection"""
    client = _get_chroma_client()
    try:
        client.delete_collection(collection_name)
        print(f"[del] Deleted collection: {collection_name}")
    except Exception as e:
        print(f"[!] Failed to delete collection: {e}")
