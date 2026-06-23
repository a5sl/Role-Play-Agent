"""
Phase 7: 角色扮演 CLI —— Persona Card + 记忆检索 + 情感触发

用法：
  python -m src.rp_cli
  python -m src.rp_cli data/personas/美岬.yaml
"""
import sys
from pathlib import Path
sys.stdout.reconfigure(encoding='utf-8')

from src.agent.rp_agent import RpAgent
from src.character.persona import load_persona_from_yaml


def main():
    # 选择角色
    if len(sys.argv) > 1:
        persona_path = sys.argv[1]
    else:
        persona_path = input("Persona YAML path [data/personas/luna.yaml]: ").strip()
        if not persona_path:
            persona_path = "data/personas/luna.yaml"

    if not Path(persona_path).exists():
        print(f"[!] File not found: {persona_path}")
        return

    card = load_persona_from_yaml(persona_path)
    agent = RpAgent(card, verbose=True)

    print(f"\n{'='*50}")
    print(f"  {card.name} ({card.role})")
    print(f"  Phase 7: memory + triggers active")
    print(f"  Type 'exit' | 'context' for debug info")
    print(f"{'='*50}")
    print(f"\n{card.name}: {card.self_intro}")

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break

        if not user_input:
            continue

        if user_input.lower() == "exit":
            print(f"{card.name}: 啊，要走了吗？下次再来找我聊天哦！")
            break

        if user_input.lower() == "context":
            info = agent.get_debug_info()
            print(f"\n[Debug]")
            print(f"  Mood: {info['emotional_state']}")
            print(f"  Tokens: ~{info['estimated_tokens']} | Messages: {info['message_count']}")
            print(f"  Memory available: {info['memory_available']}")
            print(f"  Has summary: {info['has_summary']}")
            if info['last_triggers']:
                print(f"  Triggers matched:")
                for t in info['last_triggers']:
                    print(f"    - {t['trigger']} → {t['reaction']}")
            if info['last_memory']:
                print(f"  Memory retrieved:")
                for m in info['last_memory']:
                    print(f"    [{m['score']:.2f}] {m['content'][:80]}...")
            continue

        reply = agent.reply(user_input)
        print(f"\n{card.name}: {reply}")


if __name__ == "__main__":
    main()
