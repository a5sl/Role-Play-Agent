"""
Trigger Scanner —— 从游戏对话中自动检测角色的情绪触发点

管线：
  对话 JSONL → 重建上下文窗口 → 启发式预过滤 → LLM 批量分析 → 聚合候选 trigger

设计原则：
- 游戏无关：接受任何来源的 DialogueEntry 列表，不绑定特定游戏
- 批量处理：多个上下文窗口合并为单次 LLM 调用，控制 API 成本
- 可审核：输出包含原文证据，方便人工确认或拒绝

用法：
  from src.character.trigger_scanner import TriggerScanner
  scanner = TriggerScanner(client, model="deepseek-v4-flash")
  triggers = scanner.scan_character(dialogues, speaker="文乃")
  scanner.save_results(triggers, "data/personas/triggers_fumino.json")
"""

import json
import re
import time
from pathlib import Path
from collections import defaultdict
from typing import Optional

from openai import OpenAI

from src.character.parsers.base import load_cleaned_dialogues, filter_by_speaker


# ============================================================
# Trigger Scanner
# ============================================================

class TriggerScanner:
    """
    从角色对话中自动检测情绪触发点。

    管线：
    1. 加载对话 + 按文件重建上下文窗口
    2. 启发式预过滤（表情符号、短回复、情绪词等）
    3. LLM 批量分析 → 结构化 JSON
    4. 聚合同类 trigger → 输出候选列表
    """

    def __init__(
        self,
        client: OpenAI,
        model: str = "deepseek-v4-flash",
        verbose: bool = True,
    ):
        self.client = client
        self.model = model
        self.verbose = verbose

        # 预过滤启发式规则
        self.emotion_keywords = [
            "沉默", "笑", "哭", "怒", "怕", "慌", "紧张", "难过",
            "生气", "开心", "兴奋", "害羞", "尴尬", "担心", "惊讶",
            "沮丧", "激动", "犹豫", "叹息", "叹气",
        ]
        self.short_response_max_len = 8  # 短回复阈值（字符数）

    # ================================================================
    # 主入口
    # ================================================================

    def scan_character(
        self,
        dialogues: list[dict],
        speaker: str,
        window_before: int = 5,
        window_after: int = 3,
        batch_size: int = 60,
        max_windows: int = 200,
    ) -> list[dict]:
        """
        扫描角色的全部对话，提取情绪触发点。

        Args:
            dialogues: 完整的对话列表（至少包含该角色所在路线的全部对话）
            speaker: 目标角色名
            window_before: 上下文窗口（前 N 句）
            window_after: 上下文窗口（后 N 句）
            batch_size: 每次 LLM 调用分析的窗口数
            max_windows: 最多分析的窗口数（角色对话太多时采样）

        Returns:
            List[dict]: 候选 trigger 列表，按频率降序排列
        """
        if self.verbose:
            print(f"\n[TriggerScanner] Scanning: {speaker}")
            print(f"  Total dialogues loaded: {len(dialogues)}")

        # Step 1: 构建上下文窗口
        windows = self._build_context_windows(
            dialogues, speaker, window_before, window_after
        )
        if self.verbose:
            print(f"  Context windows for '{speaker}': {len(windows)}")

        if not windows:
            print(f"  [!] No dialogue found for '{speaker}'")
            return []

        # Step 2: 预过滤 —— 优先分析更可能包含情绪变化的窗口
        filtered = self._pre_filter_windows(windows, speaker)
        if self.verbose:
            print(f"  After pre-filter (emotional candidates): {len(filtered)}")

        # Step 3: 采样（角色对话太多时）
        if len(filtered) > max_windows:
            # 保留预过滤排名靠前的
            filtered = filtered[:max_windows]
            if self.verbose:
                print(f"  Sampled to top {max_windows} candidates")

        # Step 4: LLM 批量分析
        all_triggers = []
        for i in range(0, len(filtered), batch_size):
            batch = filtered[i:i + batch_size]
            if self.verbose:
                print(f"  LLM batch {i // batch_size + 1}/{(len(filtered) - 1) // batch_size + 1} "
                      f"({len(batch)} windows)...")

            try:
                batch_results = self._scan_batch(batch, speaker)
                all_triggers.extend(batch_results)
            except Exception as e:
                print(f"  [!] Batch failed: {e}")
                continue

            # 速率限制（大批次时调用次数很少，轻量间隔即可）
            if i + batch_size < len(filtered):
                time.sleep(0.3)

        if self.verbose:
            print(f"  Raw trigger candidates: {len(all_triggers)}")

        # Step 5: 聚合
        aggregated = self._aggregate_triggers(all_triggers)
        if self.verbose:
            print(f"  Aggregated triggers: {len(aggregated)}")

        return aggregated

    # ================================================================
    # 上下文窗口构建
    # ================================================================

    def _build_context_windows(
        self,
        dialogues: list[dict],
        speaker: str,
        before: int,
        after: int,
    ) -> list[dict]:
        """
        重建对话上下文：将 dialogues 按来源文件分组，
        保持原文顺序，提取 target speaker 发言前后的窗口。
        """
        # 按文件分组（保持原始顺序）
        by_file = defaultdict(list)
        for d in dialogues:
            by_file[d.get("file", "unknown")].append(d)

        windows = []
        for filename, entries in by_file.items():
            for i, entry in enumerate(entries):
                if entry.get("speaker", "") != speaker:
                    continue

                start = max(0, i - before)
                end = min(len(entries), i + after + 1)
                context = entries[start:end]

                windows.append({
                    "focus_index": i - start,  # target 行在 context 中的位置
                    "focus_text": entry.get("text", ""),
                    "context": context,
                    "file": filename,
                    "segment_id": entry.get("segment_id", ""),
                })

        return windows

    # ================================================================
    # 预过滤
    # ================================================================

    def _pre_filter_windows(
        self,
        windows: list[dict],
        speaker: str,
    ) -> list[dict]:
        """
        启发式预过滤：优先保留更可能包含情绪变化的窗口。

        打分规则：
        - 角色回复很短（≤8 字） → +3（可能是回避/情绪反应）
        - 角色文本含情绪关键词 → +2
        - 角色文本含省略号 → +1
        - 上下文中有疑问句 → +1（可能在被追问）
        - 角色文本含括号注释（如 (笑)、(沉默)） → +3

        返回按得分降序排列的窗口列表。
        """
        scored = []
        for w in windows:
            score = 0
            text = w.get("focus_text", "")

            # 短回复
            if len(text) <= self.short_response_max_len:
                score += 3

            # 情绪关键词
            for kw in self.emotion_keywords:
                if kw in text:
                    score += 2
                    break

            # 省略号
            if "……" in text or "..." in text:
                score += 1

            # 括号注释（游戏内舞台指示）
            if re.search(r'[（(][^)）]*[)）]', text):
                score += 3

            # 上下文中有疑问句（被追问）
            for ctx_entry in w.get("context", []):
                ctx_text = ctx_entry.get("text", "")
                if "？" in ctx_text or "?" in ctx_text:
                    score += 1
                    break

            scored.append((score, w))

        # 按得分降序
        scored.sort(key=lambda x: -x[0])
        return [w for _, w in scored]

    # ================================================================
    # LLM 批量分析
    # ================================================================

    def _scan_batch(
        self,
        windows: list[dict],
        speaker: str,
    ) -> list[dict]:
        """
        将一批上下文窗口发送给 LLM，返回 trigger 分析结果。
        """
        # 构建 Prompt
        dialogues_text = self._format_windows(windows, speaker)
        system_prompt = self._get_system_prompt(speaker)

        response = self.client.chat.completions.create(
            model=self.model,
            temperature=0.2,
            max_tokens=8192,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": dialogues_text},
            ],
        )

        raw = response.choices[0].message.content
        return self._parse_llm_response(raw, windows)

    def _get_system_prompt(self, speaker: str) -> str:
        """LLM 系统提示 —— 定义标注任务（精简版，降成本）"""
        return f"""分析游戏对话，识别角色"{speaker}"的情绪触发点。

触发点 = 某话题/事件出现时，角色情绪发生可观察变化。
例：被问父母→沉默转移话题；被夸→害羞；提某人→语气变冷。

对每段对话标：
1. 角色情绪（平静/开心/悲伤/愤怒/紧张/回避/害羞/兴奋）
2. 是否变化？什么话题触发的？
3. 反应模式（行为描述，一两句话）
4. 是真正的触发点还是正常波动？

只输出JSON，格式：
```json
[{{"window_id":0,"has_trigger":true,"trigger_topic":"父母","emotion_before":"平静","emotion_after":"回避","reaction":"简短回答后转移话题","confidence":0.85}},{{"window_id":1,"has_trigger":false}}]
```
- window_id与输入编号对应
- has_trigger=false时只输出window_id和has_trigger
- trigger_topic简短2-6字
- reaction描述行为模式，非单次反应
- confidence: 0.0~1.0
"""

    def _format_windows(self, windows: list[dict], speaker: str) -> str:
        """将上下文窗口格式化为 LLM 可读的文本（紧凑版，降成本）"""
        parts = []
        for i, w in enumerate(windows):
            lines = [f"W{i}:"]
            for j, entry in enumerate(w["context"]):
                sp = entry.get("speaker", "") or "旁"
                txt = entry.get("text", "")
                marker = " <<<" if j == w["focus_index"] else ""
                lines.append(f"[{sp}]{txt}{marker}")
            parts.append("\n".join(lines))
        return "\n---\n".join(parts)

    def _parse_llm_response(
        self,
        raw: str,
        windows: list[dict],
    ) -> list[dict]:
        """解析 LLM 返回的 JSON，提取 trigger 候选"""
        # 尝试提取 JSON 块
        json_match = re.search(r'```(?:json)?\s*([\s\S]*?)\s*```', raw)
        if json_match:
            raw_json = json_match.group(1)
        else:
            # 尝试直接解析整个响应
            raw_json = raw.strip()
            # 去掉可能的 markdown 前缀/后缀
            if raw_json.startswith("["):
                raw_json = raw_json[:raw_json.rfind("]") + 1]

        try:
            items = json.loads(raw_json)
        except json.JSONDecodeError:
            # 尝试提取 JSON 数组
            array_match = re.search(r'\[[\s\S]*\]', raw)
            if array_match:
                try:
                    items = json.loads(array_match.group(0))
                except json.JSONDecodeError:
                    print(f"  [!] Failed to parse LLM response as JSON")
                    return []
            else:
                print(f"  [!] Failed to parse LLM response as JSON")
                return []

        triggers = []
        for item in items:
            if not isinstance(item, dict):
                continue
            if not item.get("has_trigger", False):
                continue

            window_id = item.get("window_id", -1)
            window = windows[window_id] if 0 <= window_id < len(windows) else None

            triggers.append({
                "trigger_topic": item.get("trigger_topic", ""),
                "emotion_before": item.get("emotion_before", ""),
                "emotion_after": item.get("emotion_after", ""),
                "reaction": item.get("reaction", ""),
                "confidence": item.get("confidence", 0.5),
                "note": item.get("note", ""),
                # 证据（来自原文）
                "evidence": {
                    "text": window["focus_text"] if window else "",
                    "file": window["file"] if window else "",
                    "segment_id": window["segment_id"] if window else "",
                },
            })

        return triggers

    # ================================================================
    # 聚合
    # ================================================================

    def _aggregate_triggers(self, raw_triggers: list[dict]) -> list[dict]:
        """
        聚合相似的 trigger 候选。

        规则：
        - 相同 trigger_topic → 合并
        - 取最高置信度的 reaction 作为描述
        - 记录频率和证据示例
        """
        groups = defaultdict(list)
        for t in raw_triggers:
            topic = t.get("trigger_topic", "").strip()
            if topic:
                # 标准化话题名
                normalized = self._normalize_topic(topic)
                groups[normalized].append(t)

        aggregated = []
        for topic, items in groups.items():
            # 取出现次数最多的 reaction
            reaction_counts = defaultdict(int)
            for item in items:
                reaction_counts[item.get("reaction", "")] += 1
            best_reaction = max(reaction_counts, key=reaction_counts.get)

            # 取最高置信度
            best_confidence = max(item.get("confidence", 0) for item in items)

            # 收集证据（最多 5 条）
            evidence_samples = []
            for item in items[:5]:
                ev = item.get("evidence", {})
                if ev.get("text"):
                    evidence_samples.append(ev)

            # 判断触发强度
            frequency = len(items)
            if frequency >= 5:
                strength = "strong"
            elif frequency >= 2:
                strength = "moderate"
            else:
                strength = "weak"

            aggregated.append({
                "trigger": topic,
                "reaction": best_reaction,
                "frequency": frequency,
                "confidence_avg": round(
                    sum(item.get("confidence", 0) for item in items) / len(items), 2
                ),
                "confidence_max": round(best_confidence, 2),
                "strength": strength,
                "emotion_shifts": list(set(
                    f"{item.get('emotion_before', '')} → {item.get('emotion_after', '')}"
                    for item in items if item.get("emotion_after")
                )),
                "evidence": evidence_samples,
            })

        # 按频率降序
        aggregated.sort(key=lambda x: (-x["frequency"], -x["confidence_avg"]))
        return aggregated

    @staticmethod
    def _normalize_topic(topic: str) -> str:
        """标准化话题名 —— 去空格、统一简繁体、处理同义词"""
        topic = topic.strip()
        # 简单的同义词映射（可扩展）
        synonyms = {
            "父亲": "父母",
            "母亲": "父母",
            "爸爸妈妈": "父母",
            "双亲": "父母",
            "个子": "身高",
            "个头": "身高",
            "体型": "身高/体型",
            "过往": "过去",
            "从前": "过去",
            "以前": "过去",
        }
        return synonyms.get(topic, topic)

    # ================================================================
    # 结果保存
    # ================================================================

    def save_results(
        self,
        triggers: list[dict],
        output_path: str,
        speaker: str = "",
    ):
        """保存 trigger 候选到 JSON 文件"""
        output = {
            "character": speaker,
            "generated_by": f"TriggerScanner (model={self.model})",
            "total_candidates": len(triggers),
            "triggers": triggers,
            "usage_guide": {
                "strong": "建议加入 Persona Card 的 emotional_triggers",
                "moderate": "建议人工审核后决定是否加入",
                "weak": "可选，可能是偶然的情绪波动",
            },
        }

        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(output, ensure_ascii=False, indent=2, fp=f)

        if self.verbose:
            print(f"\n  [OK] Results saved to: {path}")
            strong = sum(1 for t in triggers if t["strength"] == "strong")
            moderate = sum(1 for t in triggers if t["strength"] == "moderate")
            weak = sum(1 for t in triggers if t["strength"] == "weak")
            print(f"  Strong: {strong}, Moderate: {moderate}, Weak: {weak}")


# ============================================================
# 便捷函数
# ============================================================

def scan_game_character(
    client: OpenAI,
    model: str,
    jsonl_path: str,
    speaker: str,
    output_path: str,
    **kwargs,
) -> list[dict]:
    """
    一站式扫描：加载 JSONL → 过滤角色 → 扫描 → 保存。

    Args:
        client: OpenAI 客户端
        model: 模型名
        jsonl_path: 清洗后的对话 JSONL 文件
        speaker: 目标角色名
        output_path: 结果保存路径
        **kwargs: 传给 TriggerScanner.scan_character() 的额外参数

    Returns:
        List[dict]: 聚合后的 trigger 列表
    """
    dialogues = load_cleaned_dialogues(jsonl_path)
    scanner = TriggerScanner(client, model=model)
    triggers = scanner.scan_character(dialogues, speaker, **kwargs)
    scanner.save_results(triggers, output_path, speaker)
    return triggers


# ============================================================
# 口头禅分析
# ============================================================

def scan_catchphrase(
    client: OpenAI,
    model: str,
    jsonl_path: str,
    speaker: str,
    output_path: str = "",
    max_lines: int = 3000,
) -> dict:
    """
    从角色全部台词中识别最具标志性的口头禅/说话习惯。

    利用 1M 上下文，一次性发送角色的所有台词给 LLM，
    让它找出那句"只有这个角色会这样说话"的标志性表达。

    Args:
        client: OpenAI 客户端
        model: 模型名
        jsonl_path: 清洗后的对话 JSONL
        speaker: 目标角色名
        output_path: 结果保存路径（可选）
        max_lines: 最多发送的行数（台词太多的角色会均匀采样）

    Returns:
        dict: {"catchphrase", "type", "explanation", "evidence_lines"}
    """
    dialogues = load_cleaned_dialogues(jsonl_path)
    character_lines = [d["text"] for d in dialogues if d.get("speaker") == speaker]

    if not character_lines:
        print(f"  [!] No lines found for '{speaker}'")
        return {}

    total = len(character_lines)
    print(f"\n[Catchphrase Scanner] {speaker}: {total} lines")

    # 台词太多时均匀采样
    if total > max_lines:
        step = total / max_lines
        sampled = [character_lines[int(i * step)] for i in range(max_lines)]
        print(f"  Sampled {max_lines} / {total} lines")
    else:
        sampled = character_lines

    # 一行一句，构建输入
    all_lines_text = "\n".join(f"{i+1}. {line}" for i, line in enumerate(sampled))

    prompt = f"""以下是角色"{speaker}"在游戏中说的{len(sampled)}句话。请找出TA最具标志性的一个口头禅或说话习惯。

口头禅可以是：
- 反复出现的短语或句子
- 独特的句末语气词或句式
- 只有TA会用的感叹词
- 标志性的开场白或结束语
- 独特的自称或对他人的称呼

要求：
- 只找一句最标志性的
- 它不是最常说的，而是最能代表这个角色个性的
- 给出为什么这一句能代表TA

只输出一行JSON，不要其他内容：
{{"catchphrase":"...","type":"口头禅/句末语气/感叹词/自称/称呼/句式","explanation":"为什么这句代表TA","example_count":N}}"""

    response = client.chat.completions.create(
        model=model,
        temperature=0.3,
        max_tokens=512,
        messages=[
            {"role": "system", "content": "你是游戏角色语言分析专家。只输出一行JSON。"},
            {"role": "user", "content": prompt + "\n\n" + all_lines_text},
        ],
    )

    raw = response.choices[0].message.content.strip()

    # 提取 JSON（直接解析，失败则用正则兜底）
    result = {}
    try:
        result = json.loads(raw)
    except json.JSONDecodeError:
        json_match = re.search(r'\{[^{}]*\}', raw)
        if json_match:
            try:
                result = json.loads(json_match.group(0))
            except json.JSONDecodeError:
                result = {"catchphrase": raw, "type": "解析失败", "explanation": raw}
        else:
            result = {"catchphrase": raw, "type": "解析失败", "explanation": raw}

    result["speaker"] = speaker
    result["total_lines_analyzed"] = len(sampled)
    result["total_lines_available"] = total

    print(f"  -> {result.get('catchphrase', 'N/A')} [{result.get('type', '')}]")

    if output_path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(result, ensure_ascii=False, indent=2, fp=f)
        print(f"  [OK] Saved to: {path}")

    return result


# ============================================================
# Persona Card 生成
# ============================================================

def generate_persona_card(
    client: OpenAI,
    model: str,
    jsonl_path: str,
    speaker: str,
    output_path: str = "",
    trigger_path: str = "",
    catchphrase_path: str = "",
    max_dialogue_lines: int = 600,
) -> dict:
    """
    一键生成完整 Persona Card YAML 草稿。

    流程：
    1. 加载角色的全部台词 + 上下文
    2. 加载已有的 trigger / catchphrase 数据
    3. LLM 分析角色性格、说话风格、知识边界、人际关系
    4. 输出可直接编辑的 YAML

    Args:
        client: OpenAI 客户端
        model: 模型名
        jsonl_path: 清洗后的对话 JSONL
        speaker: 目标角色名
        output_path: YAML 输出路径
        trigger_path: 已有的 trigger 扫描结果（可选，自动合并）
        catchphrase_path: 已有的口头禅结果（可选，自动合并）
        max_dialogue_lines: 发给 LLM 分析的最大台词数
    """
    dialogues = load_cleaned_dialogues(jsonl_path)

    # 提取目标角色的上下文对话（每条含前后各 2 句）
    windows = _extract_windows_for_analysis(dialogues, speaker, before=2, after=2)
    total_windows = len(windows)

    if total_windows == 0:
        print(f"  [!] No dialogue found for '{speaker}'")
        return {}

    # 采样
    if total_windows > max_dialogue_lines:
        step = total_windows / max_dialogue_lines
        sampled = [windows[int(i * step)] for i in range(max_dialogue_lines)]
    else:
        sampled = windows

    print(f"\n[Persona Generator] {speaker}: {total_windows} context windows, "
          f"sampled {len(sampled)} for analysis")

    # 加载已有数据
    triggers_data = _load_json_safe(trigger_path) if trigger_path else {}
    catchphrase_data = _load_json_safe(catchphrase_path) if catchphrase_path else {}

    # 构建分析 prompt
    dialogue_sample = _format_windows_compact(sampled, speaker)

    prompt = _build_persona_prompt(
        speaker, len(sampled), total_windows,
        triggers_data, catchphrase_data,
        dialogue_sample,
    )

    response = client.chat.completions.create(
        model=model,
        temperature=0.4,
        max_tokens=4096,
        messages=[
            {"role": "system", "content": "你是游戏角色分析专家。根据角色对话，生成完整的角色设定卡。只输出指定格式的JSON。"},
            {"role": "user", "content": prompt},
        ],
    )

    raw = response.choices[0].message.content.strip()

    # 解析 JSON → Persona Card 数据
    card_data = _parse_persona_json(raw)
    if not card_data:
        print("  [!] Failed to parse LLM response as JSON")
        return {}

    # 合并已验证的 trigger / catchphrase 数据
    if triggers_data:
        card_data["emotional_triggers"] = _merge_triggers(
            card_data.get("emotional_triggers", []),
            triggers_data.get("triggers", []),
        )
    if catchphrase_data:
        cp = catchphrase_data.get("catchphrase", "")
        if cp and cp not in " ".join(card_data.get("voice", {}).get("speech_patterns", [])):
            card_data.setdefault("voice", {})
            card_data["voice"].setdefault("speech_patterns", [])
            card_data["voice"]["speech_patterns"].insert(
                0, f"口头禅：「{cp}」（{catchphrase_data.get('explanation', '')}）"
            )

    # 补充元数据
    card_data["name"] = speaker
    card_data["source_game"] = "NUKITASHI"
    card_data["_note"] = "此为 LLM 自动生成草稿，请人工审核修改后再使用"

    # 输出 YAML
    if output_path:
        yaml_text = _persona_to_yaml(card_data)
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(yaml_text)
        print(f"  [OK] Persona Card saved to: {path}")

    return card_data


def _extract_windows_for_analysis(
    dialogues: list[dict],
    speaker: str,
    before: int = 2,
    after: int = 2,
) -> list[dict]:
    """提取角色台词的上下文窗口，格式化为 LLM 可分析的文本块"""
    by_file = defaultdict(list)
    for d in dialogues:
        by_file[d.get("file", "unknown")].append(d)

    windows = []
    for filename, entries in by_file.items():
        for i, entry in enumerate(entries):
            if entry.get("speaker", "") != speaker:
                continue
            start = max(0, i - before)
            end = min(len(entries), i + after + 1)
            context = entries[start:end]
            windows.append({
                "focus_index": i - start,
                "context": context,
            })
    return windows


def _format_windows_compact(windows: list[dict], speaker: str) -> str:
    """紧凑格式化上下文窗口"""
    parts = []
    for w in windows:
        lines = []
        for j, entry in enumerate(w["context"]):
            sp = entry.get("speaker", "") or "旁"
            txt = entry.get("text", "")
            marker = " <<<" if j == w["focus_index"] else ""
            lines.append(f"[{sp}]{txt}{marker}")
        parts.append("\n".join(lines))
    return "\n---\n".join(parts)


def _build_persona_prompt(
    speaker: str,
    sampled_count: int,
    total_count: int,
    triggers_data: dict,
    catchphrase_data: dict,
    dialogue_sample: str,
) -> str:
    """构建 Persona Card 生成的 prompt"""
    trigger_hints = ""
    if triggers_data.get("triggers"):
        strong_triggers = [
            t for t in triggers_data["triggers"]
            if t.get("strength") in ("strong", "moderate")
        ]
        if strong_triggers:
            trigger_hints = "\n已验证的情绪触发点（请整合到 emotional_triggers）：\n"
            for t in strong_triggers[:8]:
                trigger_hints += f"- {t['trigger']}: {t['reaction']}\n"

    cp_hint = ""
    if catchphrase_data.get("catchphrase"):
        cp_hint = f"\n已验证的口头禅：{catchphrase_data['catchphrase']}"

    return f"""分析角色"{speaker}"的对话，生成完整的角色设定卡。

分析样本：{sampled_count} 个上下文窗口（共 {total_count} 个可用）{cp_hint}{trigger_hints}
请根据对话中的表现，推断以下内容并输出JSON：

{{
  "name": "{speaker}",
  "age": "推测年龄",
  "role": "角色身份",
  "self_intro": "用角色口吻写一句自我介绍（10-20字）",
  "core_traits": ["特质1", "特质2", "特质3"],
  "trait_expressions": [
    {{"trait": "特质1", "expression": "在对话中如何体现"}}
  ],
  "emotional_baseline": "角色默认情绪状态",
  "emotional_triggers": [
    {{"trigger": "触发话题", "reaction": "反应模式"}}
  ],
  "voice": {{
    "speech_patterns": ["说话习惯1", "说话习惯2"],
    "vocabulary_level": "日常口语/文学化/粗俗/正式",
    "sentence_length": "偏短/适中/偏长",
    "laughter_style": "(笑)/(苦笑)/(大笑)/etc",
    "forbidden_phrases": ["不能说的话"]
  }},
  "knowledge": {{
    "well_known": ["角色熟悉的话题"],
    "vaguely_known": ["角色略有了解的话题"],
    "unknown": ["角色不知道的话题"],
    "unknown_response": "不知道时的典型反应（用角色口吻）"
  }},
  "relationships": [
    {{"person": "名字", "relation": "关系", "dynamic": "互动模式"}}
  ],
  "rules": ["行为规则1", "行为规则2"],
  "few_shot_examples": [
    {{"user": "用户可能说的话", "character": "角色的典型回应"}}
  ]
}}

要求：
- 所有内容基于对话证据，不要编造对话中没有的性格或关系
- traits 控制在 3-4 个
- 只输出JSON，不要其他解释

对话样本：
{dialogue_sample}"""


def _parse_persona_json(raw: str) -> dict:
    """解析 LLM 返回的 Persona Card JSON"""
    # 尝试直接解析
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    # 提取 JSON 块
    json_match = re.search(r'```(?:json)?\s*([\s\S]*?)\s*```', raw)
    if json_match:
        try:
            return json.loads(json_match.group(1))
        except json.JSONDecodeError:
            pass
    # 提取花括号块
    brace_match = re.search(r'\{[\s\S]*\}', raw)
    if brace_match:
        try:
            return json.loads(brace_match.group(0))
        except json.JSONDecodeError:
            pass
    return {}


def _merge_triggers(
    llm_triggers: list[dict],
    scanned_triggers: list[dict],
) -> list[dict]:
    """合并 LLM 生成的 trigger 和扫描结果"""
    existing_topics = {t.get("trigger", "") for t in llm_triggers}
    for st in scanned_triggers:
        if st.get("strength") in ("strong", "moderate") and st["trigger"] not in existing_topics:
            llm_triggers.append({
                "trigger": st["trigger"],
                "reaction": st["reaction"],
            })
    return llm_triggers


def _load_json_safe(path: str) -> dict:
    """安全加载 JSON"""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _persona_to_yaml(data: dict, indent: int = 0) -> str:
    """将 Persona Card 数据转为 YAML 字符串（不依赖 PyYAML，保证格式可控）"""
    lines = []
    prefix = "  " * indent

    def emit(key, value):
        nonlocal lines
        if value is None or value == "":
            return
        if isinstance(value, bool):
            lines.append(f"{prefix}{key}: {'true' if value else 'false'}")
        elif isinstance(value, (int, float)):
            lines.append(f"{prefix}{key}: {value}")
        elif isinstance(value, str):
            if any(c in value for c in ('"', '\\', '\n', '#')):
                lines.append(f'{prefix}{key}: "{value}"')
            else:
                lines.append(f"{prefix}{key}: {value}")
        elif isinstance(value, list):
            if not value:
                lines.append(f"{prefix}{key}: []")
                return
            lines.append(f"{prefix}{key}:")
            for item in value:
                if isinstance(item, dict):
                    lines.append(f"{prefix}  - {_dict_to_flow_style(item)}")
                elif isinstance(item, str):
                    if any(c in item for c in ('"', '\\', '\n', '#', ':')):
                        lines.append(f'{prefix}  - "{item}"')
                    else:
                        lines.append(f"{prefix}  - {item}")
                else:
                    lines.append(f"{prefix}  - {item}")
        elif isinstance(value, dict):
            lines.append(f"{prefix}{key}:")
            for k, v in value.items():
                emit_list(k, v)
        else:
            lines.append(f"{prefix}{key}: {value}")

    def emit_list(key, value):
        nonlocal lines
        if isinstance(value, list):
            if not value:
                lines.append(f"  {prefix}{key}: []")
                return
            lines.append(f"  {prefix}{key}:")
            for item in value:
                if isinstance(item, dict):
                    lines.append(f"  {prefix}  - {_dict_to_flow_style(item)}")
                elif isinstance(item, str):
                    if any(c in item for c in ('"', '\\', '\n', '#')):
                        lines.append(f'  {prefix}  - "{item}"')
                    else:
                        lines.append(f"  {prefix}  - {item}")
                else:
                    lines.append(f"  {prefix}  - {item}")
        elif isinstance(value, dict):
            lines.append(f"  {prefix}{key}:")
            for k, v in value.items():
                emit_list(k, v)
        else:
            lines.append(f"  {prefix}{key}: {value}")

    def _dict_to_flow_style(d: dict) -> str:
        parts = []
        for k, v in d.items():
            if isinstance(v, str):
                v = v.replace('"', '\\"')
                parts.append(f'{k}: "{v}"')
            else:
                parts.append(f'{k}: {v}')
        return "{" + ", ".join(parts) + "}"

    # 按 Persona Card 的顺序输出各 section
    sections = [
        ("name", "aliases", "age", "role", "self_intro", "source_game"),
        ("core_traits", "trait_expressions", "emotional_baseline", "emotional_triggers"),
        ("voice",),
        ("knowledge",),
        ("relationships",),
        ("rules",),
        ("few_shot_examples",),
    ]

    lines.append(f"# {data.get('name', 'Character')} — {data.get('role', '')}")
    lines.append(f"# 自动生成草稿 — 请人工审核修改")
    note = data.pop("_note", "")
    if note:
        lines.append(f"# {note}")
    lines.append("")

    remaining = set(data.keys())
    for section in sections:
        for key in section:
            if key in data:
                emit(key, data[key])
                remaining.discard(key)
                lines.append("")

    # 输出未分类的字段
    for key in sorted(remaining):
        emit(key, data[key])

    return "\n".join(lines)


# ============================================================
# CLI
# ============================================================

if __name__ == "__main__":
    import sys
    from src.config import MODEL_NAME, DEEPSEEK_BASE_URL, get_api_key

    mode = "trigger"
    args = sys.argv[1:]

    if args and args[0] == "--catchphrase":
        mode = "catchphrase"
        args = args[1:]
    elif args and args[0] == "--all":
        mode = "all"
        args = args[1:]
    elif args and args[0] == "--persona":
        mode = "persona"
        args = args[1:]

    speaker = args[0] if args else "文乃"
    jsonl_path = args[1] if len(args) > 1 else "data/cleaned/NUKITASHI/all_dialogues.jsonl"

    api_key = get_api_key()
    client = OpenAI(api_key=api_key, base_url=DEEPSEEK_BASE_URL)

    if mode == "persona":
        # 自动查找已有的 trigger / catchphrase 数据
        tr_path = f"data/personas/triggers_{speaker}.json"
        cp_path = f"data/personas/catchphrase_{speaker}.json"
        for p in [tr_path, cp_path]:
            if Path(p).exists():
                print(f"  Found: {p}")
            else:
                print(f"  Not found: {p} (will generate without it)")

        out_yaml = args[2] if len(args) > 2 else f"data/personas/{speaker}.yaml"
        print(f"\n=== Persona Card Generator ===")
        print(f"Speaker: {speaker}")
        print(f"Source:  {jsonl_path}")
        print(f"Output:  {out_yaml}")

        generate_persona_card(
            client, MODEL_NAME, jsonl_path, speaker, out_yaml,
            trigger_path=tr_path if Path(tr_path).exists() else "",
            catchphrase_path=cp_path if Path(cp_path).exists() else "",
        )

    if mode in ("catchphrase", "all"):
        cp_out = args[2] if len(args) > 2 else f"data/personas/catchphrase_{speaker}.json"
        print(f"=== Catchphrase Scanner ===")
        scan_catchphrase(client, MODEL_NAME, jsonl_path, speaker, cp_out)
        print()

    if mode in ("trigger", "all"):
        tr_out = args[2] if len(args) > 2 and mode != "all" else f"data/personas/triggers_{speaker}.json"
        if mode == "all" and len(args) > 2:
            tr_out = f"data/personas/triggers_{speaker}.json"
        if mode == "all" and len(args) > 3:
            tr_out = args[3]
        print(f"=== Trigger Scanner ===")
        print(f"Speaker: {speaker}")
        print(f"Source:  {jsonl_path}")
        print(f"Output:  {tr_out}")
        scan_game_character(
            client=client,
            model=MODEL_NAME,
            jsonl_path=jsonl_path,
            speaker=speaker,
            output_path=tr_out,
            max_windows=300,
        )
