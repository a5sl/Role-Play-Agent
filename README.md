# RPagent — AI Role-Playing Agent

A character-driven AI agent that role-plays as fictional characters using game dialogue as memory. Built with a hand-written ReAct loop on top of DeepSeek, ChromaDB, and Streamlit.

## What it does

- **QA Mode** — Ask questions about your documents, get answers backed by RAG retrieval
- **Roleplay Mode** — Talk to an AI character that stays in-character using Persona Cards, emotional triggers, and dialogue memory from actual game scripts

## Quick Start

```bash
# 1. Install
pip install -r requirements.txt

# 2. Configure
cp .env.example .env
# Edit .env, add your DEEPSEEK_API_KEY=sk-...

# 3. Launch the Web UI
streamlit run src/ui/app.py
```

## CLI Modes

```bash
python -m src.rag_cli                        # Pure RAG (document Q&A)
python -m src.agent_cli                      # Agent with tool-calling
python -m src.rp_cli data/personas/美岬.yaml  # Roleplay as a character
python -m src.character.memory_cli stats     # Dialogue memory stats
```

## How it works

```
User input → Agent thinks → picks a tool → retrieves context from ChromaDB → generates response
```

- **Agent Loop**: Hand-written ReAct pattern — no LangChain magic, fully transparent
- **Character System**: Persona Cards (YAML) define identity, personality, speech style, knowledge boundaries, and emotional triggers
- **Memory**: Game dialogues imported into ChromaDB, semantically retrieved per conversation turn, injected into the character's system prompt
- **Emotional Triggers**: Keyword-matched emotional states that temporarily shift the character's mood

## Project layout

```
src/
├── agent/          # ReAct loop, roleplay agent, tool definitions
├── character/      # Persona cards, prompt builder, dialogue parsers, memory
├── document/       # PDF/TXT loading, chunking, embedding, retrieval
├── ui/             # Streamlit app
├── config.py       # Global settings
├── agent_cli.py    # QA Agent CLI
├── rp_cli.py       # Roleplay CLI
└── rag_cli.py      # RAG CLI
```

## Philosophy

Every phase produces runnable code. The agent loop is handwritten for transparency — no framework black boxes. Character data is decoupled from agent logic so multi-character conversations can be added later.

## Dependencies

- **LLM**: DeepSeek (OpenAI-compatible API)
- **Vector DB**: ChromaDB with sentence-transformers for local embeddings
- **UI**: Streamlit
- **Docs parsing**: pypdf, markdown

---

*For architecture details, data flow diagrams, and the full roadmap, see [ARCHITECTURE.md](dev/ARCHITECTURE.md).*
