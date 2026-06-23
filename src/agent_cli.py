"""
Phase 2: Agent CLI — Think → Act → Observe → Repeat

与 Phase 1 的区别：
- Phase 1: 固定"检索→回答"管线，LLM 没有选择权
- Phase 2: Agent 自主决定用什么工具、什么顺序、什么时候停

运行方式: python -m src.agent_cli
"""
import sys
sys.stdout.reconfigure(encoding='utf-8')

from src.agent.core import Agent


def main():
    agent = Agent()

    print("=" * 50)
    print("Phase 2: ReAct Agent (CLI)")
    print("Agent has 4 tools: search_kb, search_web, get_doc, list_docs")
    print("Type 'exit' to quit, 'reset' to clear conversation")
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
        if question.lower() == "reset":
            agent.reset()
            print("[OK] Conversation reset.")
            continue

        try:
            result = agent.run(question)
            print(f"\nAssistant:\n{result['answer']}")
        except Exception as e:
            print(f"\n[Error] {e}")


if __name__ == "__main__":
    main()
