"""
Phase 6 CLI: 对话记忆管理

用法：
  # 导入对话
  python -m src.character.memory_cli import data/cleaned/NUKITASHI/route_fk.jsonl
  python -m src.character.memory_cli import data/cleaned/NUKITASHI/all_dialogues.jsonl --max 5000
  python -m src.character.memory_cli import data/cleaned/NUKITASHI/route_c.jsonl --collection nukitashi_c

  # 查看统计
  python -m src.character.memory_cli stats
  python -m src.character.memory_cli stats --collection nukitashi_c

  # 搜索
  python -m src.character.memory_cli search --speaker 文乃 "过去的生活"
  python -m src.character.memory_cli search "战斗场景"
  python -m src.character.memory_cli search --speaker 美岬 --k 6 "岛上的生活"

  # 删除
  python -m src.character.memory_cli delete
  python -m src.character.memory_cli delete --collection nukitashi_c
"""
import sys
from pathlib import Path
sys.stdout.reconfigure(encoding='utf-8')

from src.character.memory import (
    import_dialogues,
    search_character_memory,
    search_dialogue_memory,
    get_memory_stats,
    list_characters,
    delete_memory,
)


def cmd_import(args: list):
    """导入对话 JSONL"""
    if not args:
        print("Usage: python -m src.character.memory_cli import <jsonl_path> [options]")
        print("Options: --max N  --collection NAME")
        return

    path = args[0]
    if not Path(path).exists():
        print(f"[!] File not found: {path}")
        return

    max_lines = 0
    collection = "character_memory"
    remaining = args[1:]
    i = 0
    while i < len(remaining):
        if remaining[i] == "--max" and i + 1 < len(remaining):
            max_lines = int(remaining[i + 1])
            i += 2
        elif remaining[i] == "--collection" and i + 1 < len(remaining):
            collection = remaining[i + 1]
            i += 2
        else:
            i += 1

    stats = import_dialogues(path, collection_name=collection, max_lines=max_lines)
    print()
    print("Import complete:")
    print(f"  Total lines: {stats['imported']}")
    print(f"  Speakers:    {', '.join(stats['speakers'][:20])}" +
          (f" ... +{len(stats['speakers']) - 20} more" if len(stats['speakers']) > 20 else ""))
    print(f"  Routes:      {', '.join(stats['routes'])}")
    print(f"  Files:       {stats['files']}")


def cmd_stats(args: list):
    """查看记忆统计"""
    collection = "character_memory"
    remaining = list(args)
    i = 0
    while i < len(remaining):
        if remaining[i] == "--collection" and i + 1 < len(remaining):
            collection = remaining[i + 1]
            i += 2
        else:
            i += 1

    stats = get_memory_stats(collection)
    if not stats.get("imported"):
        print("No dialogue memory imported yet.")
        print(f"Use: python -m src.character.memory_cli import <jsonl_path>")
        return

    print(f"Collection: {collection}")
    print(f"Total lines: {stats['total_lines']}")
    print()
    print("Speakers (top 30):")
    for sp, count in sorted(stats["speakers"].items(), key=lambda x: -x[1])[:30]:
        bar = "█" * min(50, count // 20)
        print(f"  {sp:<12} {count:>6} {bar}")
    print()
    print("Routes:")
    for rt, count in sorted(stats["routes"].items()):
        print(f"  {rt}: {count}")


def cmd_search(args: list):
    """搜索对话记忆"""
    collection = "character_memory"
    speaker = None
    k = 4
    remaining = list(args)
    i = 0
    while i < len(remaining):
        if remaining[i] == "--speaker" and i + 1 < len(remaining):
            speaker = remaining[i + 1]
            i += 2
        elif remaining[i] == "--collection" and i + 1 < len(remaining):
            collection = remaining[i + 1]
            i += 2
        elif remaining[i] == "--k" and i + 1 < len(remaining):
            k = int(remaining[i + 1])
            i += 2
        else:
            i += 1

    # 最后一个非 flag 参数是 query
    query = remaining[-1] if remaining else ""

    if not query:
        print("Usage: python -m src.character.memory_cli search [--speaker NAME] [--k N] <query>")
        return

    stats = get_memory_stats(collection)
    if not stats.get("imported"):
        print("No dialogue memory imported yet.")
        return

    if speaker:
        print(f"Search: 「{speaker}」 about 「{query}」\n")
        results = search_character_memory(query, speaker, k, collection)
    else:
        print(f"Search: 「{query}」 (all speakers)\n")
        results = search_dialogue_memory(query, k, speaker=None, collection_name=collection)

    if not results:
        print("No results found.")
        return

    for i, r in enumerate(results, 1):
        print(f"[{i}] {r['content']}")
        print(f"    score={r['score']:.4f} | speaker={r['speaker']} | "
              f"route={r['route']} | {r['file']}")
        print()


def cmd_delete(args: list):
    """删除记忆"""
    collection = "character_memory"
    remaining = list(args)
    i = 0
    while i < len(remaining):
        if remaining[i] == "--collection" and i + 1 < len(remaining):
            collection = remaining[i + 1]
            i += 2
        else:
            i += 1

    confirm = input(f"Delete ALL dialogue memory in '{collection}'? [y/N]: ")
    if confirm.lower() == "y":
        delete_memory(collection)
        print("Done.")
    else:
        print("Cancelled.")


def cmd_characters(args: list):
    """列出已导入角色"""
    collection = "character_memory"
    remaining = list(args)
    i = 0
    while i < len(remaining):
        if remaining[i] == "--collection" and i + 1 < len(remaining):
            collection = remaining[i + 1]
            i += 2
        else:
            i += 1

    chars = list_characters(collection)
    if not chars:
        print("No characters imported yet.")
        return

    print(f"Characters in '{collection}' ({len(chars)} total):")
    for c in chars:
        print(f"  - {c}")


# ============================================================
# 主入口
# ============================================================

COMMANDS = {
    "import": cmd_import,
    "stats": cmd_stats,
    "search": cmd_search,
    "delete": cmd_delete,
    "characters": cmd_characters,
}


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        print("Available commands:")
        for name in COMMANDS:
            print(f"  {name}")
        return

    cmd = sys.argv[1]
    args = sys.argv[2:]

    if cmd in COMMANDS:
        COMMANDS[cmd](args)
    else:
        print(f"Unknown command: {cmd}")
        print(f"Available: {', '.join(COMMANDS.keys())}")


if __name__ == "__main__":
    main()
