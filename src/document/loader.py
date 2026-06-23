"""
文档加载器 —— 把各种格式的文档统一转为 LangChain Document 对象。

为什么这很重要？
不同的文档格式（PDF、Markdown、纯文本）有不同的解析方式，
但下游的分块、嵌入、检索不应该关心格式差异。
加载器的职责就是消除这种差异，产出统一的 Document 列表。
"""
from pathlib import Path
from typing import List
from langchain_core.documents import Document


def load_pdf(file_path: str) -> List[Document]:
    """
    加载 PDF 文件，每页作为一个独立 Document。

    PDF 解析的隐性难点：
    - 有些 PDF 是扫描版（图片），pypdf 读不出文字
    - 分栏排版的 PDF，提取顺序可能混乱
    - 这些在简单场景下不常见，但要知道它们存在
    """
    from pypdf import PdfReader

    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"文件不存在: {file_path}")

    reader = PdfReader(str(file_path))
    docs = []

    for i, page in enumerate(reader.pages):
        text = page.extract_text()
        if text and text.strip():
            docs.append(Document(
                page_content=text.strip(),
                metadata={
                    "source": file_path.name,
                    "page": i + 1,
                    "type": "pdf"
                }
            ))

    if not docs:
        raise ValueError(f"PDF 文件中未能提取到文字: {file_path.name}")

    return docs


def load_text(file_path: str) -> List[Document]:
    """
    加载纯文本或 Markdown 文件。

    对于小文件（< CHUNK_SIZE），直接作为一个 Document；
    大文件会在后续分块阶段处理。
    """
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"文件不存在: {file_path}")

    # 尝试多种编码（Windows 常见问题）
    for encoding in ["utf-8", "gbk", "gb2312", "latin-1"]:
        try:
            with open(file_path, "r", encoding=encoding) as f:
                text = f.read()
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError(f"无法识别文件编码: {file_path.name}")

    if not text.strip():
        raise ValueError(f"文件内容为空: {file_path.name}")

    return [Document(
        page_content=text,
        metadata={
            "source": file_path.name,
            "type": "text"
        }
    )]


def load_document(file_path: str) -> List[Document]:
    """统一入口：根据后缀自动选择加载器"""
    ext = Path(file_path).suffix.lower()

    if ext == ".pdf":
        return load_pdf(file_path)
    elif ext in [".txt", ".md", ".markdown"]:
        return load_text(file_path)
    else:
        raise ValueError(f"不支持的文件格式: {ext}。支持: PDF, TXT, MD")
