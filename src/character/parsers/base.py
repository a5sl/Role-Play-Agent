"""
游戏对话解析器 —— 抽象基类 + 通用清洗管线

设计原则：
- GameParser 是游戏无关的接口
- clean_game_scripts 是游戏无关的批处理管线
- DialogueEntry 是游戏无关的数据模型
- 每个游戏只需实现 parse_file() → List[dict]

未来添加新游戏时，只需新建一个继承 GameParser 的类。
"""

import json
import re
from abc import ABC, abstractmethod
from pathlib import Path
from collections import defaultdict
from typing import Optional


# ============================================================
# 通用数据模型（所有游戏共享）
# ============================================================

class DialogueEntry:
    """清洗后的对话/旁白记录 —— 游戏无关"""

    __slots__ = (
        "file", "segment_id", "speaker", "speaker_code",
        "text", "text_type", "chapter", "route", "scene",
        "line_number",
    )

    def __init__(
        self,
        file: str = "",
        segment_id: str = "",
        speaker: str = "",
        speaker_code: str = "",
        text: str = "",
        text_type: str = "narration",
        chapter: str = "",
        route: str = "",
        scene: str = "",
        line_number: int = 0,
    ):
        self.file = file
        self.segment_id = segment_id
        self.speaker = speaker
        self.speaker_code = speaker_code
        self.text = text
        self.text_type = text_type
        self.chapter = chapter
        self.route = route
        self.scene = scene
        self.line_number = line_number

    def to_dict(self) -> dict:
        return {
            "file": self.file,
            "segment_id": self.segment_id,
            "speaker": self.speaker,
            "speaker_code": self.speaker_code,
            "text": self.text,
            "text_type": self.text_type,
            "chapter": self.chapter,
            "route": self.route,
            "scene": self.scene,
            "line_number": self.line_number,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "DialogueEntry":
        return cls(**{k: data.get(k, "") for k in cls.__slots__})


# ============================================================
# 抽象基类
# ============================================================

class GameParser(ABC):
    """
    游戏对话解析器基类。

    子类必须实现：
    - game_name: 游戏标识符（用于目录命名）
    - route_map:  路线代码 → 可读名称
    - speaker_map: 说话人 → 角色代码
    - parse_file(): 解析单个文件，返回 List[dict]
    """

    # ---- 子类必须覆写的属性 ----
    game_name: str = "unknown"
    route_map: dict[str, str] = {}
    speaker_map: dict[str, str] = {}

    def __init__(self):
        self.stats = {
            "files_processed": 0,
            "segments_total": 0,
            "dialogue_entries": 0,
            "narration_entries": 0,
            "skipped_entries": 0,
            "speakers": defaultdict(int),
        }

    # ---- 子类必须实现的方法 ----

    @abstractmethod
    def parse_file(self, filepath: str) -> list[dict]:
        """
        解析单个游戏脚本文件。

        Args:
            filepath: 脚本文件的路径

        Returns:
            List[dict]: 包含 DialogueEntry 各字段的字典列表
        """
        ...

    # ---- 可选覆写 ----

    def get_route_name(self, route_code: str) -> str:
        """路线代码 → 可读名称"""
        return self.route_map.get(route_code, route_code)

    def get_speaker_code(self, speaker: str) -> str:
        """说话人名 → 角色代码"""
        return self.speaker_map.get(speaker, "")

    def get_file_extension(self) -> str:
        """返回此游戏脚本的文件扩展名"""
        return ".ast"

    def post_process_entry(self, entry: dict) -> Optional[dict]:
        """
        后处理单条记录。返回 None 表示丢弃此条。

        子类可覆写此方法来过滤或修改条目。
        """
        return entry

    # ---- 通用方法（通常不需要覆写） ----

    def parse_directory(self, input_dir: str) -> list[dict]:
        """
        解析目录下所有匹配的脚本文件。

        Args:
            input_dir: 包含脚本文件的目录

        Returns:
            List[dict]: 所有文件的对话记录
        """
        input_path = Path(input_dir)
        ext = self.get_file_extension()
        files = sorted(input_path.glob(f"*{ext}"))

        all_entries = []
        for filepath in files:
            entries = self.parse_file(str(filepath))
            all_entries.extend(entries)

        return all_entries


# ============================================================
# 通用清洗管线（所有游戏共享）
# ============================================================

def clean_game_scripts(
    parser: GameParser,
    input_dir: str,
    output_dir: str,
) -> dict:
    """
    清洗指定游戏的脚本数据。

    流程：
    1. 用 parser 解析 input_dir 下所有脚本
    2. 按路线分组
    3. 输出 JSONL 文件到 output_dir/game_name/

    Args:
        parser: 游戏解析器实例
        input_dir: 原始脚本目录
        output_dir: 输出根目录（会在其下创建 game_name/ 子目录）

    Returns:
        dict: 统计信息
    """
    game_output = Path(output_dir) / parser.game_name
    game_output.mkdir(parents=True, exist_ok=True)

    # 解析所有文件
    all_entries = []
    route_entries = defaultdict(list)

    input_path = Path(input_dir)
    ext = parser.get_file_extension()
    ast_files = sorted(input_path.glob(f"*{ext}"))

    for filepath in ast_files:
        print(f"  Parsing: {filepath.name}")
        entries = parser.parse_file(str(filepath))
        all_entries.extend(entries)

        for entry in entries:
            route = entry.get("route", "unknown")
            route_entries[route].append(entry)

    # 输出：每个路线一个 JSONL
    for route, entries in sorted(route_entries.items()):
        route_name = parser.get_route_name(route)
        out_file = game_output / f"route_{route}.jsonl"
        _write_jsonl(out_file, entries)
        print(f"  -> {out_file.name} ({len(entries)} entries) [{route_name}]")

    # 输出：全量合并
    all_file = game_output / "all_dialogues.jsonl"
    _write_jsonl(all_file, all_entries)
    print(f"  -> all_dialogues.jsonl ({len(all_entries)} total)")

    # 输出：统计
    stats_file = game_output / "speaker_stats.json"
    speaker_stats_data = {
        speaker: count
        for speaker, count in
        sorted(parser.stats["speakers"].items(), key=lambda x: -x[1])
    }
    stats_data = {
        "game": parser.game_name,
        "files_processed": parser.stats["files_processed"],
        "segments_total": parser.stats["segments_total"],
        "dialogue_entries": parser.stats["dialogue_entries"],
        "narration_entries": parser.stats["narration_entries"],
        "skipped_entries": parser.stats["skipped_entries"],
        "speakers": speaker_stats_data,
        "routes": {
            route: len(entries)
            for route, entries in sorted(route_entries.items())
        },
    }
    with open(stats_file, "w", encoding="utf-8") as f:
        json.dump(stats_data, ensure_ascii=False, indent=2, fp=f)
    print(f"  -> speaker_stats.json")

    return stats_data


# ============================================================
# 通用工具函数
# ============================================================

def _write_jsonl(filepath: Path, entries: list[dict]):
    """写入 JSONL 文件"""
    with open(filepath, "w", encoding="utf-8") as f:
        for entry in entries:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def load_cleaned_dialogues(jsonl_path: str) -> list[dict]:
    """加载清洗后的 JSONL 对话数据"""
    entries = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    return entries


def filter_by_speaker(entries: list[dict], speaker_name: str) -> list[dict]:
    """按说话人过滤对话"""
    return [e for e in entries if e["speaker"] == speaker_name]


def filter_by_route(entries: list[dict], route: str) -> list[dict]:
    """按路线过滤"""
    return [e for e in entries if e["route"] == route]


# ============================================================
# Lua 解析工具（.ast 格式通用，子类可复用）
# ============================================================

class LuaTableReader:
    """
    解析 Lua table 语法的辅助类。

    主要用于 .ast 文件格式的通用解析。
    不绑定特定游戏，任何使用 Lua table 语法的游戏脚本都可复用。
    """

    @staticmethod
    def find_segments(content: str) -> list[tuple[str, int]]:
        """查找所有 ["ID"] = { 格式的 segment 起始位置"""
        pattern = re.compile(r'\["(\w+)"\]\s*=\s*\{')
        return [(m.group(1), m.start()) for m in pattern.finditer(content)]

    @staticmethod
    def find_matching_brace(content: str, open_pos: int) -> int:
        """从 open_pos 处的 { 找到匹配的 } 位置（处理字符串、嵌套）"""
        if open_pos >= len(content) or content[open_pos] != '{':
            return -1

        depth = 1
        pos = open_pos + 1
        in_string = False
        string_char = None

        while pos < len(content) and depth > 0:
            ch = content[pos]

            if in_string:
                if ch == '\\':
                    pos += 1
                elif ch == string_char:
                    in_string = False
            else:
                if ch in ('"', "'"):
                    in_string = True
                    string_char = ch
                elif ch == '{':
                    depth += 1
                elif ch == '}':
                    depth -= 1

            pos += 1

        return pos - 1 if depth == 0 else -1

    @staticmethod
    def find_sub_block(content: str, parent_open_pos: int,
                       key: str) -> Optional[tuple[int, int]]:
        """
        在 parent { ... } 内找 key = { ... } 子块。
        返回 (open_pos, close_pos) 或 None。
        """
        parent_end = LuaTableReader.find_matching_brace(content, parent_open_pos)
        if parent_end == -1:
            return None

        parent_content = content[parent_open_pos:parent_end + 1]
        pattern = re.compile(r'\b' + re.escape(key) + r'\s*=\s*\{')
        m = pattern.search(parent_content)
        if not m:
            return None

        sub_open = parent_open_pos + m.end() - 1
        sub_end = LuaTableReader.find_matching_brace(content, sub_open)
        if sub_end == -1:
            return None

        return (sub_open, sub_end)

    @staticmethod
    def parse_entry_list(block_content: str) -> list[str]:
        """
        将 cn/ja/en = { ... } 内容拆分为条目字符串列表。

        每个条目是一个 { ... }，匹配大括号提取。
        """
        entries = []
        pos = 0
        length = len(block_content)

        while pos < length:
            ch = block_content[pos]

            if ch in ' \t\n\r,':
                pos += 1
                continue

            if ch == '{':
                entry_end = LuaTableReader.find_matching_brace(
                    block_content, pos
                )
                if entry_end == -1:
                    break

                entries.append(block_content[pos + 1:entry_end])
                pos = entry_end + 1
            else:
                pos += 1

        return entries

    @staticmethod
    def parse_text_entry(entry_content: str) -> Optional[dict]:
        """
        解析单个文本条目 { ... }，提取 speaker 和 text。

        规则：
        - name = {"speaker"} → speaker
        - 裸字符串 → text
        - {格式化指令} → 跳过
        """
        result = {"speaker": "", "text": ""}

        # 提取 name = {"..."}
        name_match = re.search(r'\bname\s*=\s*\{', entry_content)
        if name_match:
            name_open = name_match.end() - 1
            name_end = LuaTableReader.find_matching_brace(
                entry_content, name_open
            )
            if name_end != -1:
                name_inner = entry_content[name_open + 1:name_end]
                names = re.findall(r'"([^"]*)"', name_inner)
                if names and names[0].strip():
                    result["speaker"] = names[0]

        # 提取文本：移除所有 {...} 后找裸字符串
        no_braces = LuaTableReader._strip_nested_braces(entry_content)
        strings = re.findall(r'"([^"]*)"', no_braces)

        # 过滤格式化标签
        FORMAT_TAGS = {"rt2", "rt", "rt3", "exfont", "font", "ruby", "rb"}
        text_parts = [
            s for s in strings
            if s not in FORMAT_TAGS and not s.startswith("*")
        ]
        result["text"] = "".join(text_parts)

        # 跳过空条目
        if not result["text"]:
            return None

        return result

    @staticmethod
    def _strip_nested_braces(content: str) -> str:
        """移除内容中所有的 {...} 块，返回剩余部分"""
        result = []
        depth = 0
        for ch in content:
            if ch == '{':
                depth += 1
            elif ch == '}':
                depth -= 1
            elif depth == 0:
                result.append(ch)
        return "".join(result)
