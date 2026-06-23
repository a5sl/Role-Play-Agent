"""
游戏对话解析器 —— 多游戏支持

每个游戏只需实现 GameParser 抽象基类，
清洗管线、数据模型、下游检索全部复用。

添加新游戏：
1. 创建 parsers/<game>_parser.py，继承 GameParser
2. 实现 parse_file() 方法，返回 List[dict]
3. 在 _PARSER_REGISTRY 注册
"""

from src.character.parsers.base import GameParser, DialogueEntry, clean_game_scripts
from src.character.parsers.nukitashi_ast import NukitashiASTParser

# 解析器注册表 —— 游戏名 → Parser 类
_PARSER_REGISTRY = {
    "NUKITASHI": NukitashiASTParser,
}

def get_parser(game_name: str) -> GameParser:
    """根据游戏名获取对应的解析器实例"""
    cls = _PARSER_REGISTRY.get(game_name)
    if cls is None:
        available = ", ".join(_PARSER_REGISTRY.keys())
        raise ValueError(
            f"Unknown game: {game_name}. Available: {available}"
        )
    return cls()

def list_games() -> list[str]:
    """列出所有已支持的游戏"""
    return list(_PARSER_REGISTRY.keys())
