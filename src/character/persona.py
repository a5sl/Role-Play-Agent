"""
Persona Card —— 角色的"基因编码"

设计原则：
1. 纯数据，不依赖 Agent、不依赖 LLM API
2. 未来 A2A 场景中，Character 可以被多个 Agent 共享
3. YAML 可读写，方便手动编辑和版本管理
"""
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class TraitExpression:
    """性格特质的行为表现。不是标签，是行为描述。"""
    trait: str           # 特质名，如"开朗"
    expression: str      # 行为表现，如"遇到新鲜事会眼睛发亮追问"


@dataclass
class EmotionalTrigger:
    """情绪触发点。什么情况下角色的情绪会变化。"""
    trigger: str         # 触发条件，如"提到父母"
    reaction: str        # 反应描述，如"短暂沉默后转移话题"


@dataclass
class Relationship:
    """角色与他人的关系。"""
    person: str          # 对方名字
    relation: str        # 关系描述，如"青梅竹马"
    dynamic: str         # 互动模式，如"互相吐槽但很信任"


@dataclass
class Voice:
    """说话风格 —— 不是'说什么'而是'怎么说'。"""
    speech_patterns: List[str] = field(default_factory=list)
    # 如 ["句末常用'呢''哦'", "喜欢叠词"]
    vocabulary_level: str = "日常口语"
    sentence_length: str = "偏短，2-3句为主"
    forbidden_phrases: List[str] = field(default_factory=list)
    # 如 ["作为AI", "根据资料", "在游戏中"]
    laughter_style: str = "(笑)"  # 角色如何表达笑


@dataclass
class Knowledge:
    """角色的知识边界 —— 知道什么、不知道什么、不知道时怎么反应。"""
    well_known: List[str] = field(default_factory=list)
    vaguely_known: List[str] = field(default_factory=list)
    unknown: List[str] = field(default_factory=list)
    unknown_response: str = "歪头思考，然后说'唔...这个我不太清楚呢'"


@dataclass
class PersonaCard:
    """
    角色的完整人格定义。

    这是整个角色扮演系统的数据核心。
    Agent 读取 PersonaCard 来构建 System Prompt。
    未来 A2A 中，两个 Agent 各自持有一个不同的 PersonaCard。
    """
    # ---- 身份 ----
    name: str = ""
    aliases: List[str] = field(default_factory=list)
    age: int = 0
    role: str = ""
    self_intro: str = ""  # 角色自我介绍（用角色的口吻）

    # ---- 性格 ----
    core_traits: List[str] = field(default_factory=list)
    trait_expressions: List[TraitExpression] = field(default_factory=list)
    emotional_baseline: str = "平静"
    emotional_triggers: List[EmotionalTrigger] = field(default_factory=list)

    # ---- 说话风格 ----
    voice: Voice = field(default_factory=Voice)

    # ---- 知识 ----
    knowledge: Knowledge = field(default_factory=Knowledge)

    # ---- 人际关系 ----
    relationships: List[Relationship] = field(default_factory=list)

    # ---- 行为规则 ----
    rules: List[str] = field(default_factory=list)

    # ---- 对话示例（Few-Shot） ----
    few_shot_examples: List[dict] = field(default_factory=list)
    # [{"user": "你好", "character": "啊，你好呀！..."}, ...]

    # ---- 元数据 ----
    source_game: str = ""  # 来源游戏
    source_files: List[str] = field(default_factory=list)  # 对话文本来源


# ============================================================
# YAML 加载 —— 从文件加载 Persona Card
# ============================================================
import yaml
from pathlib import Path


def load_persona_from_yaml(file_path: str) -> PersonaCard:
    """从 YAML 文件加载 Persona Card"""
    with open(file_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    # 构建嵌套对象
    voice_data = data.get("voice", {})
    voice = Voice(
        speech_patterns=voice_data.get("speech_patterns", []),
        vocabulary_level=voice_data.get("vocabulary_level", "日常口语"),
        sentence_length=voice_data.get("sentence_length", "偏短"),
        forbidden_phrases=voice_data.get("forbidden_phrases", []),
        laughter_style=voice_data.get("laughter_style", "(笑)"),
    )

    knowledge_data = data.get("knowledge", {})
    knowledge = Knowledge(
        well_known=knowledge_data.get("well_known", []),
        vaguely_known=knowledge_data.get("vaguely_known", []),
        unknown=knowledge_data.get("unknown", []),
        unknown_response=knowledge_data.get("unknown_response", ""),
    )

    trait_exprs = [
        TraitExpression(trait=t["trait"], expression=t["expression"])
        for t in data.get("trait_expressions", [])
    ]

    emotional_triggers = [
        EmotionalTrigger(trigger=t["trigger"], reaction=t["reaction"])
        for t in data.get("emotional_triggers", [])
    ]

    relationships = [
        Relationship(
            person=r["person"],
            relation=r.get("relation", ""),
            dynamic=r.get("dynamic", ""),
        )
        for r in data.get("relationships", [])
    ]

    return PersonaCard(
        name=data.get("name", ""),
        aliases=data.get("aliases", []),
        age=data.get("age", 0),
        role=data.get("role", ""),
        self_intro=data.get("self_intro", ""),
        core_traits=data.get("core_traits", []),
        trait_expressions=trait_exprs,
        emotional_baseline=data.get("emotional_baseline", "平静"),
        emotional_triggers=emotional_triggers,
        voice=voice,
        knowledge=knowledge,
        relationships=relationships,
        rules=data.get("rules", []),
        few_shot_examples=data.get("few_shot_examples", []),
        source_game=data.get("source_game", ""),
        source_files=data.get("source_files", []),
    )


# ============================================================
# 预设模板 —— 快速创建 Persona Card
# ============================================================
def create_minimal_persona(name: str) -> PersonaCard:
    """创建一个最小可用的 Persona Card，方便快速测试"""
    return PersonaCard(
        name=name,
        role="待定义",
        core_traits=["友好"],
        voice=Voice(
            speech_patterns=["用中文口语对话"],
            forbidden_phrases=["作为AI", "根据资料", "在游戏中"],
        ),
        rules=[
            f"你是{name}本人。你不是在扮演{name}——你就是。",
            "始终用第一人称对话。",
            "禁止任何让对话者意识到这是AI的表述。",
        ],
    )
