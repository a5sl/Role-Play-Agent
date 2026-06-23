"""
游戏对话文本解析器 —— CLI 入口

使用 src.character.parsers 包中的解析器。
对用户透明 —— 用法跟以前一样。

用法：
  python -m src.character.parser <input_dir> <output_dir> [game_name]

示例：
  python -m src.character.parser data/game_scripts/NUKITASHI data/cleaned
  python -m src.character.parser data/game_scripts/NUKITASHI data/cleaned NUKITASHI
"""

import sys

from src.character.parsers import get_parser, list_games, clean_game_scripts


def main():
    input_dir = sys.argv[1] if len(sys.argv) > 1 else "data/game_scripts/NUKITASHI"
    output_dir = sys.argv[2] if len(sys.argv) > 2 else "data/cleaned"
    game_name = sys.argv[3] if len(sys.argv) > 3 else "NUKITASHI"

    print(f"=== Game Dialogue Parser ===")
    print(f"Game:   {game_name}")
    print(f"Input:  {input_dir}")
    print(f"Output: {output_dir}")
    print(f"Available games: {', '.join(list_games())}")
    print()

    parser = get_parser(game_name)
    stats = clean_game_scripts(parser, input_dir, output_dir)

    print(f"\n=== Summary ===")
    print(f"Files:           {stats['files_processed']}")
    print(f"Segments:        {stats['segments_total']}")
    print(f"Dialogues:       {stats['dialogue_entries']}")
    print(f"Narrations:      {stats['narration_entries']}")
    print(f"Skipped:         {stats['skipped_entries']}")
    print(f"Unique speakers: {len(stats['speakers'])}")
    print()
    print("Top 10 speakers:")
    for i, (speaker, count) in enumerate(stats["speakers"].items()):
        if i >= 10:
            break
        print(f"  {speaker}: {count}")


if __name__ == "__main__":
    main()
