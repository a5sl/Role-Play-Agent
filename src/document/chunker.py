"""
文本分块器 —— 把长文档切成适合检索的小块。

这是 RAG 系统中最重要的工程决策之一。为什么？

▎Agent 的终极约束：上下文窗口
Claude 的上下文窗口很大（~200K tokens），但你不能把所有文档都塞进去。
不是因为塞不下，而是因为：
1. Token 越多 → API 调用越贵、越慢
2. 无关内容会"淹没"关键信息（迷失在中间问题）

所以你必须检索，而检索的前提是：文档被合理地分成了小块。

▎chunk_size 和 overlap 的选择逻辑：
- 1000 字符 ≈ 250-300 tokens（中英文混合）
- 200 字符 overlap 保证相邻 chunk 共享部分上下文
- 这样相邻两个 chunk 不会因为切割线恰好在关键句子中间而丢失信息
"""
from typing import List
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.config import CHUNK_SIZE, CHUNK_OVERLAP


def get_splitter() -> RecursiveCharacterTextSplitter:
    """
    创建文本分块器。

    为什么是 RecursiveCharacterTextSplitter？
    它按优先级依次尝试分隔符：\n\n → \n → 空格 → 字符
    这样会尽量在段落、句子边界处切割，保持语义完整性。
    """
    return RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", "。", "，", " ", ""],
        length_function=len,
        is_separator_regex=False,
    )


def chunk_documents(documents: List[Document]) -> List[Document]:
    """
    将 Document 列表切分为更小的 chunks。

    返回值中的每个 chunk 会继承原始 metadata，
    并额外添加 chunk_index 以便追溯。
    """
    splitter = get_splitter()
    chunks = splitter.split_documents(documents)

    # 给每个 chunk 加索引，方便 debug 和引用
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = i

    return chunks


def print_chunk_stats(chunks: List[Document]):
    """辅助函数：打印分块统计信息，帮助你理解分块效果"""
    if not chunks:
        print("[!] No chunks generated")
        return

    lengths = [len(c.page_content) for c in chunks]
    print(f"[stats] Chunk statistics:")
    print(f"   Total chunks: {len(chunks)}")
    print(f"   Avg length: {sum(lengths)/len(lengths):.0f} chars")
    print(f"   Min: {min(lengths)} chars")
    print(f"   Max: {max(lengths)} chars")

    # Show first chunk preview
    print(f"\n[preview] First chunk:")
    print(f"   Source: {chunks[0].metadata.get('source', 'unknown')}")
    print(f"   {chunks[0].page_content[:150]}...")
