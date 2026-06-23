"""
Phase 1: 最简 RAG 管线（CLI 入口）

这条链路是后续所有 Agent 能力的"地基"：

  用户提问 → 向量检索 → 拼接上下文 → Claude 生成回答

看起来简单，但每个环节都有坑：
- 检索到的 chunk 不够相关怎么办？（→ 调 chunk_size、换 embedding 模型）
- 上下文太长撑爆窗口怎么办？（→ 控制 k 值、压缩 chunk）
- Claude 忽略检索内容乱编怎么办？（→ 调 Prompt 约束、调 temperature）

先跑通这条链路，理解每个参数的影响，再在 Phase 2 引入 Agent 循环。
"""
from src.config import MODEL_NAME, TEMPERATURE, MAX_TOKENS, DEEPSEEK_BASE_URL, get_api_key
from src.document.retriever import retrieve_with_context

# OpenAI SDK（DeepSeek 兼容 OpenAI 格式）
from openai import OpenAI


def build_prompt(question: str, context: str) -> str:
    """
    构造发送给 Claude 的完整 Prompt。

    这是 RAG 最重要的"隐形代码"——System Prompt 设计。
    同样的检索结果，不同的 Prompt 可以得到完全不同的回答质量。

    核心原则：
    1. 明确角色："你是一个基于知识库回答问题的助手"
    2. 给出约束："只根据提供的资料回答，不知道就说不知道"
    3. 要求引用："回答时标注信息来源"
    """
    return f"""你是一个基于知识库回答问题的助手。

## 规则
- 只根据下面提供的「参考资料」来回答问题
- 如果参考资料不足以回答问题，请明确说"知识库中暂无相关信息"
- 回答时请引用具体的来源（文档名）
- 保持简洁、准确

## 参考资料
{context}

## 用户问题
{question}

## 你的回答"""  # noqa: W291


def ask(question: str) -> str:
    """
    Phase 1 核心函数：输入问题，返回基于知识库的回答。

    流程：
    1. 在向量库中检索最相关的内容
    2. 将检索结果拼接到 Prompt 中
    3. 调用 Claude 生成回答
    """
    # 1. 检索
    print(f"\n[search] Retrieving relevant content for: {question}")
    context = retrieve_with_context(question)

    # 2. 构建 Prompt
    prompt = build_prompt(question, context)

    # 3. 调用 DeepSeek
    api_key = get_api_key()
    client = OpenAI(api_key=api_key, base_url=DEEPSEEK_BASE_URL)

    print(f"[llm] Calling {MODEL_NAME}...")
    response = client.chat.completions.create(
        model=MODEL_NAME,
        max_tokens=MAX_TOKENS,
        temperature=TEMPERATURE,
        messages=[{"role": "user", "content": prompt}],
    )

    return response.choices[0].message.content


def main():
    """CLI 交互入口"""
    print("=" * 50)
    print("Phase 1: RAG Knowledge Base (CLI)")
    print("Type 'exit' to quit, 'docs' to list indexed documents")
    print("=" * 50)

    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not question:
            continue

        if question.lower() == "exit":
            print("Bye!")
            break

        if question.lower() == "docs":
            from src.document.embedder import list_indexed_documents
            docs = list_indexed_documents()
            if docs:
                for d in docs:
                    print(f"  - {d['source']} ({d['chunk_count']} chunks, type: {d['type']})")
            else:
                print("  (knowledge base is empty)")
            continue

        try:
            answer = ask(question)
            print(f"\nAssistant:\n{answer}")
        except Exception as e:
            print(f"\n[error] {e}")


if __name__ == "__main__":
    main()
