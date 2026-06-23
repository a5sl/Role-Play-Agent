# Build Agent — 从零学习 Agent 开发

一个渐进式 Agent 学习项目。从 RAG 管线开始，逐步构建为支持角色扮演的多功能 Agent 系统。

## 项目哲学

> 每个 Phase 产出能跑的代码，而不是一堆未验证的文件。

- **增量构建**：每个 Phase 只做一件事，跑通再进下一步
- **手写核心**：Agent 循环手写而非依赖框架黑盒
- **可扩展**：架构预留了多 Agent 协作的升级空间

---

## 架构总览

```
┌──────────────────────────────────────────────────────┐
│                    UI 层 (Streamlit)                   │
│          文档管理 / 角色选择 / 对话展示                   │
├──────────────────────────────────────────────────────┤
│                   Agent 层 (core.py)                   │
│        ReAct 循环 / 工具调度 / 记忆管理                   │
│        ┌─────────────┐  ┌──────────────────┐         │
│        │ QA Mode     │  │ Roleplay Mode    │         │
│        │ (检索→回答)  │  │ (Persona→对话)    │         │
│        └─────────────┘  └──────────────────┘         │
├──────────────────────────────────────────────────────┤
│                 Character 层 (character/)             │
│     Persona Card / Prompt 生成 / 对话解析 / 注册表      │
├──────────────────────────────────────────────────────┤
│                 Document 层 (document/)               │
│       文档加载 / 文本分块 / 向量嵌入 / 语义检索          │
├──────────────────────────────────────────────────────┤
│                    数据层                              │
│          ChromaDB (向量) / 文件系统 (原始文档)          │
└──────────────────────────────────────────────────────┘
```

### 数据流

```
QA 模式：
  用户问题 → Agent 判断用哪个工具 → 检索 ChromaDB → 拼接上下文 → 生成回答

RP 模式：
  用户消息 → Agent 以角色人格回应 → 按需检索角色记忆 → 更新动态上下文 → 生成对话
```

### 扩展预留

```
未来 A2A（Agent-to-Agent）：
  ┌──────────┐    ┌──────────────┐    ┌──────────┐
  │ Luna Agent│ ←→ │ Conversation │ ←→ │ Max Agent │
  └──────────┘    │   (消息总线)   │    └──────────┘
                  └──────────────┘
                         │
                  用户旁观 / 介入
```

**设计原则**：
- `Character` 是纯数据，不依赖任何 Agent
- `Agent` 接收 `Character` 配置，不关心具体角色
- 未来多 Agent：`Conversation` 管理 N 个 Agent，路由消息
- 消息总线接口预留在 `src/conversation/`（Phase 9+）

---

## 路线图

| Phase | 状态 | 内容 |
|-------|------|------|
| 1: RAG 管线 | ✅ | 文档→分块→嵌入→检索→回答 |
| 2: Agent 循环 | ✅ | ReAct + Tool Calling，手写循环 |
| 3: 对话记忆 | ✅ | 摘要缓冲，Token 预算管理 |
| 4: Streamlit UI | ✅ | 文档管理 + 对话界面 + 思考展示 |
| 5: 人格 Prompt | ✅ | Persona Card 结构 + 3层 Prompt 生成器 |
| **5a: 数据清洗** | ✅ | 多游戏解析器架构 + .ast 对话提取 + Trigger 自动扫描 |
| 6: 对话导入 | ✅ | 游戏对话入 ChromaDB + 角色记忆检索 |
| 7: 角色 Agent | ✅ | 动态上下文 + 情感线索记忆 |
| 8: 多角色 UI | 📋 | 角色切换 + Persona 编辑 |
| 9: A2A（规划） | 💡 | 多 Agent 自动对话 |

---

## 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 配置 API Key
cp .env.example .env
# 编辑 .env，填入 DEEPSEEK_API_KEY=sk-...

# 3. 运行
streamlit run src/ui/app.py          # Web UI（含文档管理 + 角色对话 + 记忆管理）
python -m src.agent_cli               # Agent CLI（QA 模式，含角色记忆检索）
python -m src.rag_cli                 # 纯 RAG CLI
python -m src.character.memory_cli    # 对话记忆管理 CLI（Phase 6）
python -m src.rp_cli                 # 角色扮演 CLI（Phase 7）
```

---

## 项目结构

```
build_agent/
├── src/
│   ├── config.py              # 全局配置
│   ├── document/              # 文档管线
│   │   ├── loader.py          #   PDF/TXT/MD 加载
│   │   ├── chunker.py         #   文本分块策略
│   │   ├── embedder.py        #   向量嵌入 + ChromaDB
│   │   └── retriever.py       #   语义检索接口
│   ├── agent/                 # Agent 核心
│   │   ├── core.py            #   ReAct 循环 + 记忆管理（QA Agent）
│   │   ├── rp_agent.py        #   角色扮演 Agent（Phase 7）
│   │   └── tools.py           #   工具定义（含角色记忆检索）
│   ├── character/             # 角色系统（Phase 5+）
│   │   ├── persona.py         #   Persona Card 数据结构 + YAML 加载
│   │   ├── prompt.py          #   3 层 System Prompt 生成器
│   │   ├── parser.py          #   数据清洗 CLI 入口
│   │   ├── trigger_scanner.py #   Trigger 自动扫描器（Phase 5a）
│   │   ├── memory.py          #   对话记忆导入 + 检索（Phase 6）
│   │   ├── memory_cli.py      #   记忆管理 CLI（Phase 6）
│   │   └── parsers/           #   多游戏解析器包
│   │       ├── __init__.py    #     游戏注册表
│   │       ├── base.py        #     GameParser 抽象基类 + 通用清洗管线
│   │       └── nukitashi_ast.py #   NUKITASHI .ast 解析器
│   ├── ui/
│   │   └── app.py             # Streamlit 界面
│   ├── rag_cli.py             # Phase 1 CLI
│   ├── agent_cli.py           # Phase 2 CLI
│   └── rp_cli.py              # Phase 7 CLI
├── data/
│   ├── game_scripts/          # 原始游戏脚本
│   │   └── NUKITASHI/         #   150 个 .ast 文件
│   ├── cleaned/               # 清洗后数据
│   │   └── NUKITASHI/         #   按路线分组的 JSONL
│   └── personas/              # Persona Card + Trigger 扫描结果
├── vector_db/                 # ChromaDB 持久化
├── requirements.txt
└── README.md
```

---

## 关键设计决策

| 决策 | 选择 | 理由 |
|------|------|------|
| Agent 循环 | 手写 ReAct | 学习目的，不用框架黑盒 |
| LLM | DeepSeek (OpenAI 兼容) | 国内可访问，Tool Calling 支持好 |
| 向量库 | ChromaDB | 零配置，Windows 友好 |
| 记忆策略 | 摘要缓冲 | 比纯截断保留更多上下文 |
| 角色-解耦 | Character 纯数据类 | 为 A2A 预留，Agent 不依赖具体角色 |
| A2A 预留 | Conversation 消息总线 | Phase 9+，当前只留接口设计 |
| 多游戏解析 | GameParser 抽象基类 | 每个游戏只需实现 parse_file()，下游全复用 |
| Trigger 提取 | LLM 批量扫描 + 启发式预过滤 | 从角色台词自动检测情绪触发点，人工审核确认 |

---

## Trigger 自动扫描器（Phase 5a）

`src/character/trigger_scanner.py` 从游戏对话中自动检测角色的情绪触发点：

```
角色对话 JSONL → 重建上下文窗口 → 启发式预过滤 → LLM 批量分析 → 聚合候选 trigger
```

**工作原理**：
1. 从清洗后的对话数据中，为角色的每一句台词提取上下文窗口（前 5 句 + 后 3 句）
2. 启发式预过滤：优先分析情绪回复（短回复、省略号、括号注释、情绪关键词）
3. 批量发送给 LLM（每次 8 个窗口），LLM 返回结构化 JSON：`{trigger_topic, emotion_shift, reaction, confidence}`
4. 聚合同话题 trigger，计算频率和置信度，按强弱分级：strong / moderate / weak

**输出示例**（文乃，100 窗口扫描）：
```
过去的生活 → 完全沉默（频率 3，moderate）
笑容 → 回避表情话题（频率 2，moderate）  
人身攻击 → 惊愕退缩（频率 1，weak）
```

**用法**：
```bash
python -m src.character.trigger_scanner 文乃 data/cleaned/NUKITASHI/route_fk.jsonl
```

**未来的 Persona Card 生成**：Trigger Scanner 提供情绪触发点 → 人审核 → 写入 Persona Card YAML。大部分 Persona Card 字段（性格、说话风格、知识边界）仍需人工精调。

---

## Phase 5a: 多游戏解析器架构

`src/character/parsers/` 实现了游戏无关的对话提取管线：

| 组件 | 职责 | 复用性 |
|------|------|--------|
| `GameParser`（抽象基类） | 定义 `parse_file()` 接口 | 所有游戏 |
| `LuaTableReader` | Lua table 语法解析工具 | `.ast` 格式游戏 |
| `clean_game_scripts()` | 通用清洗管线（JSONL 输出） | 所有游戏 |
| `NukitashiASTParser` | NUKITASHI .ast 格式实现 | 仅 NUKITASHI |
| `DialogueEntry` | 清洗后数据模型 | 所有游戏 |

**添加新游戏只需**：创建 `parsers/<game>_parser.py`，实现 `parse_file()` 方法，在注册表加一行。

---

## Phase 6: 对话记忆导入与检索

`src/character/memory.py` 将清洗后的游戏对话导入 ChromaDB，支持按角色/场景进行语义检索。这是 Phase 7（角色 Agent）的基础设施。

### 数据流

```
Cleaned JSONL → 逐行嵌入 → ChromaDB (collection: character_memory)
                                    ↓
User query → Embed query → Search (可按 speaker/route 过滤) → Retrieved dialogue context
```

### 核心 API

| 函数 | 用途 |
|------|------|
| `import_dialogues(jsonl_path)` | 将 JSONL 对话导入 ChromaDB |
| `search_character_memory(query, speaker)` | 检索特定角色的对话记忆 |
| `search_dialogue_memory(query, speaker, route)` | 通用对话搜索（可选过滤） |
| `retrieve_character_context(query, speaker)` | 返回格式化的上下文字符串，可直接注入 LLM Prompt |
| `get_memory_stats()` | 已导入对话的统计信息 |
| `delete_memory()` | 清空记忆 |

### Agent 工具

Phase 6 为 Agent 新增了两个工具：

| 工具 | 用途 |
|------|------|
| `search_character_dialogue(speaker, query)` | 搜索某角色关于某话题说过什么 |
| `search_game_scenes(query, speaker?)` | 搜索游戏场景对话（可选限定角色） |

### CLI 使用

```bash
# 导入对话
python -m src.character.memory_cli import data/cleaned/NUKITASHI/route_fk.jsonl
python -m src.character.memory_cli import data/cleaned/NUKITASHI/all_dialogues.jsonl --max 10000

# 查看统计
python -m src.character.memory_cli stats
python -m src.character.memory_cli characters

# 搜索
python -m src.character.memory_cli search --speaker 文乃 "过去的事"
python -m src.character.memory_cli search "战斗场景" --k 6

# 删除
python -m src.character.memory_cli delete
```

### 与 Phase 7 的关系

Phase 7（角色 Agent）使用 `retrieve_character_context()` 向 LLM 注入角色的动态记忆，使角色能够回忆过去、感知情绪。

---

## Phase 7: 角色 Agent

`src/agent/rp_agent.py` 是一个完整的角色扮演 Agent——连接 PersonaCard（身份）+ 记忆检索（记忆）+ 情感触发（情绪）。

### 与 QA Agent 的本质区别

| | QA Agent (core.py) | RP Agent (rp_agent.py) |
|---|---|---|
| 循环模式 | ReAct（Think→Act→Observe） | 对话（Listen→Remember→Reply） |
| 工具调用 | 有（6 个工具） | 无（只用记忆检索） |
| System Prompt | 固定 QA 导向 | 每轮重建（注入 dynamic_context） |
| 记忆角色 | 工具返回的检索结果 | 角色"记得"的过往台词 |
| Temperature | 0.5 | 0.8 |

### 每轮对话流程

```
用户消息
  → 关键词匹配 → 检查 PersonaCard 情绪触发点
  → 语义检索   → 搜索角色过往台词 (ChromaDB)
  → 动态上下文 → 合并情绪状态 + 记忆片段
  → System Prompt 重建（build_system_prompt 注入 dynamic_context）
  → LLM 生成   → 角色 in-character 回复
```

### 核心能力

| 能力 | 实现 |
|------|------|
| **角色人格** | PersonaCard → System Prompt（身份/性格/说话风格/知识边界/人际关系） |
| **对话记忆** | 每轮自动检索 ChromaDB，注入相关过往台词 |
| **情感触发** | 关键词词典 + fallback 子串匹配，触发时临时改变情绪状态 |
| **情绪衰减** | 话题转移后自动恢复基线情绪 |
| **长对话管理** | 角色感知的摘要压缩（保留情绪弧线和关系进展） |
| **优雅降级** | 记忆未导入时仍能以静态 Persona 模式运作 |

### 用法

```bash
# CLI
python -m src.rp_cli data/personas/美岬.yaml
# 对话中输入 "context" 查看幕后信息（情绪/记忆/token）

# Streamlit UI
streamlit run src/ui/app.py
# 切换到 "Roleplay" 标签 → 加载 Persona → 开始对话
```

### 情感触发机制

不使用 LLM 推理（降低成本），而是预建关键词词典 + 子串匹配：

```
触发话题 → 扩展关键词 → 匹配用户输入 → 临时覆盖情绪状态 → 注入 dynamic_context
```

内置词典覆盖：父母/家庭/过去/死亡/夸奖/笑容/孤独/恐惧/恋爱/身高/学校/肚子/存在/性/食物 共 15 个情感域。未覆盖的触发话题自动拆分为 2-char 子串匹配。

