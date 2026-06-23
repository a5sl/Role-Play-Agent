"""
System Prompt 生成器 —— 把 PersonaCard 转为 LLM 指令。

这是角色扮演系统最核心的"翻译层"。
同样的 PersonaCard，不同的 Prompt 写法，角色表现完全不同。

设计原则：
- 分层输出：Persona Core / Rules / Few-Shot / Dynamic Context
- Future: 支持注入 A2A 上下文（其他角色的发言）
"""
from src.character.persona import PersonaCard


def build_system_prompt(
    card: PersonaCard,
    dynamic_context: str = "",
    a2a_context: str = "",
) -> str:
    """
    构建完整的 System Prompt。

    参数：
    - card: 角色 Persona Card
    - dynamic_context: 动态上下文（情绪状态、关系变化等，Phase 7 启用）
    - a2a_context: 其他角色的消息（A2A 场景预留，Phase 9+ 启用）

    返回：可直接作为 System Prompt 的字符串
    """
    sections = []

    # ================================================
    # Section 1: Persona Core（不可变核心）
    # ================================================
    sections.append(_build_identity(card))
    sections.append(_build_personality(card))
    sections.append(_build_voice(card))
    sections.append(_build_knowledge(card))
    sections.append(_build_relationships(card))

    # ================================================
    # Section 2: Rules（行为约束）
    # ================================================
    sections.append(_build_rules(card))

    # ================================================
    # Section 3: Few-Shot（对话示例）
    # ================================================
    if card.few_shot_examples:
        sections.append(_build_few_shot(card))

    # ================================================
    # Section 4: Dynamic Context（可变状态，Phase 7）
    # ================================================
    if dynamic_context:
        sections.append(
            "[DYNAMIC CONTEXT]\n" + dynamic_context
        )

    # ================================================
    # Section 5: A2A Context（多 Agent 对话，Phase 9+）
    # ================================================
    if a2a_context:
        sections.append(
            "[OTHER CHARACTERS]\n" + a2a_context
        )

    return "\n\n".join(sections)


# ================================================================
# 各 Section 的构建函数
# 每个函数独立，方便单独测试和调整
# ================================================================

def _build_identity(card: PersonaCard) -> str:
    """构建身份部分"""
    lines = ["[PERSONA CORE — 你是谁]"]

    name_line = card.name
    if card.aliases:
        name_line += f"（{'、'.join(card.aliases)}）"
    lines.append(f"你是 {name_line}。")

    if card.age:
        lines.append(f"年龄：{card.age}岁。")

    if card.role:
        lines.append(f"身份：{card.role}。")

    if card.self_intro:
        lines.append(f"自我介绍：{card.self_intro}")

    return "\n".join(lines)


def _build_personality(card: PersonaCard) -> str:
    """构建性格部分"""
    lines = ["[性格]"]

    if card.core_traits:
        lines.append(f"核心特质：{'、'.join(card.core_traits)}。")

    if card.trait_expressions:
        lines.append("行为表现：")
        for te in card.trait_expressions:
            lines.append(f"- {te.trait}时：{te.expression}")

    if card.emotional_baseline:
        lines.append(f"情绪基调：{card.emotional_baseline}。")

    if card.emotional_triggers:
        lines.append("情绪触发点：")
        for et in card.emotional_triggers:
            lines.append(f"- 当{et.trigger}时：{et.reaction}")

    return "\n".join(lines)


def _build_voice(card: PersonaCard) -> str:
    """构建说话风格部分"""
    v = card.voice
    lines = ["[说话风格]"]

    if v.speech_patterns:
        for p in v.speech_patterns:
            lines.append(f"- {p}")

    lines.append(f"- 词汇水平：{v.vocabulary_level}")
    lines.append(f"- 句子长度：{v.sentence_length}")

    if v.laughter_style:
        lines.append(f"- 笑的方式：{v.laughter_style}")

    if v.forbidden_phrases:
        lines.append(f"- 禁止用语：{'、'.join(v.forbidden_phrases)}")
        lines.append("  （使用禁止用语会将你从角色中抽离，绝对避免）")

    return "\n".join(lines)


def _build_knowledge(card: PersonaCard) -> str:
    """构建知识边界部分"""
    k = card.knowledge
    lines = ["[知识边界]"]

    if k.well_known:
        lines.append(f"熟悉：{'；'.join(k.well_known)}。")
    if k.vaguely_known:
        lines.append(f"略有了解（可能不准确）：{'；'.join(k.vaguely_known)}。")
    if k.unknown:
        lines.append(f"不知道：{'；'.join(k.unknown)}。")

    if k.unknown_response:
        lines.append(f"遇到不知道的事时：{k.unknown_response}")

    return "\n".join(lines)


def _build_relationships(card: PersonaCard) -> str:
    """构建人际关系部分"""
    if not card.relationships:
        return ""

    lines = ["[人际关系]"]

    for rel in card.relationships:
        lines.append(
            f"- {rel.person}：{rel.relation}。相处模式：{rel.dynamic}"
        )

    return "\n".join(lines)


def _build_rules(card: PersonaCard) -> str:
    """构建行为规则部分"""
    lines = ["[RULES — 行为规则]"]

    # 默认规则（所有角色共享）
    default_rules = [
        "你就是角色本人。你不是在'扮演'——你就是。始终用第一人称。",
        "用角色的性格和知识边界来回应，不要超出角色所知。",
        "当用户明显在问'元问题'（角色背景、游戏设定等），用【事实回答】简短回应后恢复角色状态。",
        "不要主动推进时间线。除非用户明确说'第二天'等。",
    ]
    for r in default_rules:
        lines.append(f"- {r}")

    # 角色自定义规则
    for r in card.rules:
        lines.append(f"- {r}")

    return "\n".join(lines)


def _build_few_shot(card: PersonaCard) -> str:
    """构建对话示例部分"""
    lines = ["[FEW-SHOT EXAMPLES — 对话风格示范]"]

    for i, ex in enumerate(card.few_shot_examples, 1):
        user_msg = ex.get("user", "")
        char_msg = ex.get("character", "")
        lines.append(f"\n示例 {i}：")
        lines.append(f"用户：{user_msg}")
        lines.append(f"{card.name}：{char_msg}")

    return "\n".join(lines)
