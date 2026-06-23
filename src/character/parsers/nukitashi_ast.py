"""
NUKITASHI .ast 文件解析器

实现 GameParser，处理 NUKITASHI 游戏的 .ast Lua table 脚本。
从 cn (简体中文) 提取对话和旁白。

文件命名规则：章节_路线_幕.ast
例如：01_c_00.ast → 第1章 / 共通线 / 第0幕

角色路线代码：
  c  = 共通线        nk = 片桐濑濑奈
  hw = 渡会雏见      mh = 畔美岬
  fk = 文乃线（第5章）

参考：data/game_scripts/NUKITASHI/readme.md
"""

import re
from pathlib import Path
from typing import Optional

from src.character.parsers.base import GameParser, LuaTableReader


class NukitashiASTParser(GameParser):
    """NUKITASHI .ast 格式解析器"""

    game_name = "NUKITASHI"

    route_map = {
        "c":  "共通线",
        "nk": "片桐濑濑奈",
        "hw": "渡会雏见",
        "mh": "畔美岬",
        "fk": "文乃线（第五章）",
    }

    speaker_map = {
        "淳之介": "jun",
        "桐香":   "touka",
        "麻沙音": "asane",
        "奈々瀬": "nanase",
        "濑濑奈": "nanase",
        "ヒナミ": "hinami",
        "雏见":   "hinami",
        "美岬":   "misaki",
        "丝丝子": "inami",
        "スス子": "inami",
        "文乃":   "fumino",
        "礼":     "rei",
        "？？？": "unknown",
        "船内放送": "announcement",
        "非表示": "hidden",
    }

    # ---- 主解析入口 ----

    def parse_file(self, filepath: str) -> list[dict]:
        """
        解析单个 .ast 文件。

        Args:
            filepath: .ast 文件路径

        Returns:
            List[dict]: DialogueEntry 兼容的字典列表
        """
        path = Path(filepath)
        chapter, route, scene = self._parse_filename(path.stem)

        content = self._read_with_encoding_fallback(filepath)

        # 查找所有 segment
        segments = LuaTableReader.find_segments(content)
        self.stats["segments_total"] += len(segments)

        results = []
        for i, (seg_id, seg_start) in enumerate(segments):
            # segment 内容范围
            if i + 1 < len(segments):
                seg_end = segments[i + 1][1]
            else:
                seg_end = len(content)
            seg_content = content[seg_start:seg_end]

            # 行号
            line_match = re.search(r'line\s*=\s*(\d+)', seg_content)
            line_num = int(line_match.group(1)) if line_match else 0

            # 提取 cn 文本条目
            cn_entries = self._extract_cn_entries(seg_content)

            for entry in cn_entries:
                speaker = entry.get("speaker", "")
                text = entry.get("text", "").strip()

                if not text:
                    self.stats["skipped_entries"] += 1
                    continue

                speaker_code = self.get_speaker_code(speaker)
                text_type = "dialogue" if speaker else "narration"

                if speaker:
                    self.stats["dialogue_entries"] += 1
                    self.stats["speakers"][speaker] += 1
                else:
                    self.stats["narration_entries"] += 1

                record = {
                    "file": path.name,
                    "segment_id": seg_id,
                    "speaker": speaker,
                    "speaker_code": speaker_code,
                    "text": text,
                    "text_type": text_type,
                    "chapter": chapter,
                    "route": route,
                    "scene": scene,
                    "line_number": line_num,
                }

                processed = self.post_process_entry(record)
                if processed:
                    results.append(processed)

        self.stats["files_processed"] += 1
        return results

    # ---- 文件解析 ----

    @staticmethod
    def _parse_filename(stem: str) -> tuple[str, str, str]:
        """
        解析文件名：章节_路线_幕[_子路线]
        例如：
          "01_c_00"     → ("01", "c",  "00")
          "01_c_16_hw"  → ("01", "c",  "16_hw")
          "02_nk_01"    → ("02", "nk", "01")
        """
        parts = stem.split("_")
        chapter = parts[0] if len(parts) > 0 else "00"
        route = parts[1] if len(parts) > 1 else "unknown"
        scene = "_".join(parts[2:]) if len(parts) > 2 else "00"
        return chapter, route, scene

    @staticmethod
    def _read_with_encoding_fallback(filepath: str) -> str:
        """
        读取文件，自动处理编码。

        策略：UTF-8 → cp932(Shift-JIS) → UTF-8+替换
        """
        with open(filepath, "rb") as f:
            raw = f.read()

        for encoding in ("utf-8", "cp932"):
            try:
                return raw.decode(encoding)
            except UnicodeDecodeError:
                continue

        return raw.decode("utf-8", errors="replace")

    # ---- cn 文本提取 ----

    def _extract_cn_entries(self, seg_content: str) -> list[dict]:
        """
        从 segment 内容中提取 cn 文本条目。

        定位 text = { ... cn = { ... } ... }，
        解析每个 { speaker?, text, ... } 条目。
        """
        # 找 text = {
        text_match = re.search(r'\btext\s*=\s*\{', seg_content)
        if not text_match:
            return []

        text_block_open = text_match.end() - 1  # { 的位置

        cn_block = LuaTableReader.find_sub_block(
            seg_content, text_block_open, "cn"
        )
        if cn_block is None:
            return []

        cn_start, cn_end = cn_block
        cn_content = seg_content[cn_start + 1:cn_end]

        # 分解为条目列表
        entry_strings = LuaTableReader.parse_entry_list(cn_content)

        results = []
        for entry_str in entry_strings:
            parsed = LuaTableReader.parse_text_entry(entry_str)
            if parsed:
                results.append(parsed)

        return results
