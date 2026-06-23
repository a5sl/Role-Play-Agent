"""
Roleplay Agent — 沉浸式角色对话

Phase 7: 连接 PersonaCard + 角色记忆检索 + 情感触发匹配，
让角色"记得"自己说过的话，对触发话题产生情绪反应。

与 QA Agent (core.py) 的本质区别：
- 不用 ReAct 循环，不用工具调用 —— 角色只是对话
- 每轮搜索记忆并注入 System Prompt 作为 dynamic_context
- 关键词匹配情感触发点，不靠 LLM 推理（快速免费）
"""
import json
import re
from typing import List, Optional
from openai import OpenAI

from src.config import (
    MODEL_NAME, DEEPSEEK_BASE_URL, get_api_key,
    RP_TEMPERATURE, RP_MAX_TOKENS, RP_MAX_TOKEN_LIMIT,
    RP_MEMORY_K, RP_MIN_INPUT_FOR_MEMORY, RP_MAX_CONTEXT_CHARS,
)
from src.character.persona import PersonaCard, EmotionalTrigger, create_minimal_persona
from src.character.prompt import build_system_prompt
from src.character.memory import (
    search_character_memory, get_memory_stats,
    retrieve_character_context,
)


# ============================================================
# 情感触发词词典 —— 从触发话题扩展到具体关键词
# ============================================================

_TRIGGER_KEYWORDS: dict = {
    "父母": ["父母", "爸妈", "爸爸", "妈妈", "父亲", "母亲", "双亲", "爹", "娘", "家长", "家里", "家人"],
    "家庭": ["家人", "家族", "亲戚", "回家", "老家", "叔叔", "阿姨", "爷爷", "奶奶", "哥哥", "姐姐", "弟弟", "妹妹"],
    "过去": ["过去", "以前", "从前", "曾经", "小时候", "童年", "往事", "回忆", "经历"],
    "死亡": ["死", "去世", "离开", "不在", "过世", "牺牲", "消逝", "没了"],
    "夸奖": ["厉害", "棒", "优秀", "了不起", "佩服", "赞", "好厉害", "真棒", "能干", "天才"],
    "笑容": ["笑", "笑容", "笑脸", "微笑", "开心", "快乐", "高兴"],
    "孤独": ["孤独", "寂寞", "一个人", "孤单", "独自"],
    "恐惧": ["怕", "害怕", "恐惧", "恐怖", "可怕", "吓"],
    "恋爱": ["喜欢", "爱", "恋爱", "感情", "心意", "告白", "约会"],
    "身高": ["身高", "个子", "个头", "矮", "体型", "身材"],
    "学校": ["学校", "上学", "校园", "同学", "老师", "班级", "教室", "课堂"],
    "肚子": ["肚子", "肚腩", "肚", "腹", "胖", "小腹"],
    "存在": ["注意到", "找到", "看见", "注意到我", "找你", "找我", "存在", "忽视", "忽略", "空气"],
    "性": ["做爱", "自慰", "性", "H", "色情", "工口", "勃起", "乳头", "摸我"],
    "食物": ["吃", "食物", "饭", "菜", "便当", "料理", "鸡蛋", "肉", "酱", "汤"],
}

_trigger_keywords_builtin = _TRIGGER_KEYWORDS

# surrogate 清理：游戏脚本可能含非法 unicode surrogate
_SURROGATE_RE = re.compile(r'[\ud800-\udfff]')


def _sanitize(text: str) -> str:
    """移除字符串中的非法 surrogate 字符"""
    if not text:
        return text
    return _SURROGATE_RE.sub('', text)


def _expand_trigger_keywords(trigger: str) -> List[str]:
    """将触发话题展开为关键词列表。先查词典（关键词覆盖触发文本），词典没有则从触发文本提取子串。"""
    for domain, keywords in _trigger_keywords_builtin.items():
        # domain 匹配触发文本 或 任意关键词匹配触发文本
        if domain in trigger or any(kw in trigger for kw in keywords):
            return keywords
    # fallback: 从 trigger 文本中提取所有 2-char 子串作为关键词
    keys = [trigger]
    for i in range(len(trigger) - 1):
        substr = trigger[i:i + 2]
        if substr not in keys:
            keys.append(substr)
    return keys


# ============================================================
# RpAgent
# ============================================================

class RpAgent:
    """
    角色扮演 Agent。

    每轮对话：
    1. 匹配用户输入是否触发角色的情绪触发点
    2. 搜索角色记忆（ChromaDB）中与话题相关的过往台词
    3. 将两者作为 dynamic_context 注入 System Prompt
    4. 管理对话历史（超预算时压缩旧消息）
    5. 调用 LLM 生成角色回复
    """

    def __init__(
        self,
        card: PersonaCard,
        model: str = MODEL_NAME,
        temperature: float = RP_TEMPERATURE,
        max_tokens: int = RP_MAX_TOKENS,
        memory_k: int = RP_MEMORY_K,
        collection_name: str = "character_memory",
        verbose: bool = False,
    ):
        self.card = card
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.memory_k = memory_k
        self.collection_name = collection_name
        self.verbose = verbose

        api_key = get_api_key()
        self.client = OpenAI(api_key=api_key, base_url=DEEPSEEK_BASE_URL)

        # 运行时状态
        self.emotional_state = card.emotional_baseline
        self._summary: Optional[str] = None
        self._recent_queries: List[str] = []    # 用于记忆去重
        self._last_memory_results: List[dict] = []
        self._last_triggers: List[EmotionalTrigger] = []

        # 检查记忆是否可用
        mem_stats = get_memory_stats(collection_name)
        self._memory_available = mem_stats.get("imported", False)

        # 构建初始系统 Prompt（无 dynamic_context）
        self.messages = [{
            "role": "system",
            "content": build_system_prompt(card),
        }]

        if self.verbose:
            mem_info = "available" if self._memory_available else "not imported"
            print(f"[RpAgent] {card.name} loaded | memory: {mem_info} | "
                  f"baseline: {card.emotional_baseline}")

    # ================================================================
    # 公开 API
    # ================================================================

    def reply(self, user_input: str) -> str:
        """
        处理一轮对话。返回角色的 in-character 回复。

        副作用：更新 self.messages, self.emotional_state, self._summary。
        """
        user_input = _sanitize(user_input.strip())
        if not user_input:
            return "..."

        # Step 1: 情感触发匹配
        matched_triggers = self._match_triggers(user_input)
        trigger_context = self._build_trigger_context(matched_triggers)

        # Step 2: 记忆检索
        memory_context = self._search_memory(user_input)

        # Step 3: 合并 dynamic context
        dynamic_context = self._build_dynamic_context(trigger_context, memory_context)

        # Step 4: 重建 System Prompt（注入 dynamic_context）
        self._inject_dynamic_context(dynamic_context)

        # Step 5: 记忆管理
        self._maybe_summarize()

        # Step 6: 添加用户消息
        self.messages.append({"role": "user", "content": user_input})

        # Step 7: LLM 生成
        reply_text = self._call_llm()

        # Step 8: 添加角色回复
        self.messages.append({"role": "assistant", "content": reply_text})

        # Step 9: 情绪衰减 —— 如果新消息不再匹配上一轮的 trigger，恢复基线
        if not matched_triggers and self.emotional_state != self.card.emotional_baseline:
            old_state = self.emotional_state
            self.emotional_state = self.card.emotional_baseline
            if self.verbose:
                print(f"  [mood] {old_state} → {self.emotional_state} (decayed)")

        return reply_text

    def reset(self):
        """重置对话，保留角色设定"""
        self.messages = [{
            "role": "system",
            "content": build_system_prompt(self.card),
        }]
        self.emotional_state = self.card.emotional_baseline
        self._summary = None
        self._recent_queries = []
        self._last_memory_results = []
        self._last_triggers = []

    def set_persona(self, card: PersonaCard):
        """热切换角色"""
        self.card = card
        self.reset()

    # ================================================================
    # 情感触发匹配
    # ================================================================

    def _match_triggers(self, user_input: str) -> List[EmotionalTrigger]:
        """
        关键词匹配：将用户输入与 PersonaCard 中每个 EmotionalTrigger
        进行比对。返回匹配到的 trigger 列表。
        """
        if not self.card.emotional_triggers:
            return []

        matched = []
        for trigger in self.card.emotional_triggers:
            keywords = _expand_trigger_keywords(trigger.trigger)
            for kw in keywords:
                if kw in user_input:
                    matched.append(trigger)
                    # 更新情绪状态
                    old_state = self.emotional_state
                    self.emotional_state = trigger.reaction
                    if self.verbose and old_state != self.emotional_state:
                        print(f"  [trigger] 「{trigger.trigger}」→ {trigger.reaction}")
                    break  # 一个 trigger 只匹配一次

        self._last_triggers = matched
        return matched

    def _build_trigger_context(self, matched: List[EmotionalTrigger]) -> str:
        """将匹配到的 trigger 格式化为情绪状态提示"""
        if not matched:
            return ""

        parts = ["[当前情绪状态]"]
        for t in matched:
            parts.append(f"用户提到了「{t.trigger}」—— {t.reaction}。")
        return "\n".join(parts)

    # ================================================================
    # 记忆检索
    # ================================================================

    def _search_memory(self, user_input: str) -> str:
        """
        在角色记忆库中搜索与用户输入相关的过往台词。

        守卫条件：
        - 记忆未导入 → 返回空
        - 输入太短 → 跳过
        - 话题与前几轮重复 → 跳过（复用上次结果）
        """
        if not self._memory_available:
            return ""

        if len(user_input) < RP_MIN_INPUT_FOR_MEMORY:
            return ""

        # 去重：最近 3 轮已搜索过的相似话题跳过
        if user_input in self._recent_queries:
            return self._build_memory_context(self._last_memory_results)

        self._recent_queries.append(user_input)
        if len(self._recent_queries) > 3:
            self._recent_queries.pop(0)

        # 执行搜索
        try:
            results = search_character_memory(
                user_input,
                speaker=self.card.name,
                k=self.memory_k,
                collection_name=self.collection_name,
            )
        except Exception as e:
            if self.verbose:
                print(f"  [memory] search error: {e}")
            return ""

        self._last_memory_results = results
        return self._build_memory_context(results)

    def _build_memory_context(self, results: List[dict]) -> str:
        """将记忆检索结果格式化为 dynamic_context 片段"""
        if not results:
            return ""

        # 过滤低相关度结果
        relevant = [r for r in results if r.get("score", 0) >= 0.3]
        if not relevant:
            return ""

        parts = ["[你记得这些相关的过去]"]
        for i, r in enumerate(relevant[:self.memory_k], 1):
            content = _sanitize(r.get("content", ""))
            parts.append(
                f"[{i}] {content}  "
                f"(相关度: {r.get('score', 0):.2f})"
            )

        return "\n".join(parts)

    # ================================================================
    # Dynamic Context 组装
    # ================================================================

    def _build_dynamic_context(self, trigger_context: str, memory_context: str) -> str:
        """合并情绪状态和记忆检索结果为 dynamic_context"""
        parts = []

        if trigger_context:
            parts.append(trigger_context)

        if memory_context:
            parts.append(memory_context)

        if self._summary:
            parts.append(f"[之前的对话摘要]\n{self._summary}")

        full = "\n\n".join(parts)

        # 长度控制
        if len(full) > RP_MAX_CONTEXT_CHARS:
            # 优先保留情绪状态，截断记忆部分
            if trigger_context and memory_context:
                remaining = RP_MAX_CONTEXT_CHARS - len(trigger_context) - 50
                if remaining > 200:
                    full = trigger_context + "\n\n" + memory_context[:remaining] + "\n..."
                else:
                    full = trigger_context + "\n\n[记忆已省略，对话过长]"
            else:
                full = full[:RP_MAX_CONTEXT_CHARS] + "\n..."

        return full

    def _inject_dynamic_context(self, dynamic_context: str):
        """将 dynamic_context 注入 System Prompt"""
        self.messages[0] = {
            "role": "system",
            "content": _sanitize(
                build_system_prompt(self.card, dynamic_context=dynamic_context)
            ),
        }

    # ================================================================
    # 记忆管理
    # ================================================================

    def _estimate_tokens(self) -> int:
        """粗略估算当前消息列表的 token 数"""
        total = 0
        for m in self.messages:
            content = m.get("content") or ""
            if isinstance(content, str):
                total += len(content)
        return total // 2

    def _maybe_summarize(self, max_tokens: int = RP_MAX_TOKEN_LIMIT):
        """
        对话历史过长时压缩旧消息。

        保留结构：
          [0] system prompt（完整 persona + dynamic_context）
          [1] summary（旧对话摘要，如果压缩过）
          [2..] 最近 6 条消息
        """
        if self._estimate_tokens() < max_tokens:
            return

        keep_recent = 6
        # system 在 index 0，summary 可能在 index 1
        summary_offset = 1 if self._summary else 0
        total_skip = 1 + summary_offset  # system + optional summary

        if len(self.messages) <= total_skip + keep_recent:
            return

        recent = self.messages[-keep_recent:]
        old = self.messages[total_skip:-keep_recent]

        # 构建对话记录
        transcript_parts = []
        for m in old:
            role = m.get("role", "?")
            content = m.get("content") or ""
            if content:
                transcript_parts.append(f"[{role}]: {content}")

        prev_summary = ""
        if self._summary:
            prev_summary = f"之前的对话摘要：{self._summary}\n\n"

        transcript = prev_summary + "\n".join(transcript_parts[-30:])

        # 用角色感知的提示让 LLM 压缩
        try:
            summary_response = self.client.chat.completions.create(
                model=self.model,
                temperature=0.1,
                max_tokens=400,
                messages=[{
                    "role": "user",
                    "content": (
                        f"请将以下{self.card.name}的对话记录压缩为一段简洁的摘要。"
                        "保留：\n"
                        "- 对话中讨论过的主要话题\n"
                        "- 角色的情绪变化和态度表达\n"
                        "- 用户与角色之间的关系进展\n"
                        "- 角色透露的个人信息\n"
                        f"以{self.card.name}的视角来写，保持角色口吻。"
                        f"\n\n{transcript}"
                    )
                }]
            )
            self._summary = summary_response.choices[0].message.content
        except Exception:
            self._summary = f"（之前的对话涉及多个话题，此处省略 {len(old)} 条消息）"

        # 重建消息列表
        self.messages = [
            self.messages[0],  # system prompt
        ]
        if self._summary:
            self.messages.append({
                "role": "system",
                "content": f"[对话摘要] {self._summary}"
            })
        self.messages.extend(recent)

    # ================================================================
    # LLM 调用
    # ================================================================

    def _call_llm(self) -> str:
        """单轮 LLM 调用 —— 无工具，无循环，只是角色在说话"""
        response = self.client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            messages=self.messages,
        )
        result = response.choices[0].message.content or "..."
        return _sanitize(result)

    # ================================================================
    # 调试信息
    # ================================================================

    def get_debug_info(self) -> dict:
        """返回当前轮次的调试信息"""
        return {
            "emotional_state": self.emotional_state,
            "last_triggers": [
                {"trigger": t.trigger, "reaction": t.reaction}
                for t in self._last_triggers
            ],
            "last_memory": [
                {"content": r["content"][:100], "score": r["score"]}
                for r in self._last_memory_results[:self.memory_k]
            ],
            "memory_available": self._memory_available,
            "estimated_tokens": self._estimate_tokens(),
            "message_count": len(self.messages),
            "has_summary": self._summary is not None,
        }
