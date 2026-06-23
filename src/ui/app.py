"""
Phase 7: Streamlit UI — Knowledge Agent + Roleplay Agent

运行: streamlit run src/ui/app.py

界面布局：
  侧边栏：文档管理 / 角色选择 / 记忆管理
  主区域：Knowledge Agent (QA) | Roleplay (RP) 双标签
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import streamlit as st
from src.agent.core import Agent
from src.agent.rp_agent import RpAgent
from src.document.loader import load_document
from src.document.chunker import chunk_documents
from src.document.embedder import add_documents, delete_document, list_indexed_documents
from src.character.persona import load_persona_from_yaml, create_minimal_persona
from src.character.memory import import_dialogues, get_memory_stats, delete_memory

# ============================================================
# 页面配置
# ============================================================
st.set_page_config(
    page_title="Build Agent",
    page_icon="✨",
    layout="wide",
)


def _fmt_args_ui(args: dict) -> str:
    parts = []
    for k, v in args.items():
        s = str(v)
        if len(s) > 80:
            s = s[:80] + "..."
        parts.append(f"{k}={s}")
    return ", ".join(parts)


st.title("Build Agent")
st.caption("Phase 7 — Knowledge QA + Character Roleplay")

# ============================================================
# 初始化 Session State
# ============================================================
if "qa_agent" not in st.session_state:
    st.session_state.qa_agent = Agent()
if "qa_history" not in st.session_state:
    st.session_state.qa_history = []

# RP Session State
if "rp_agent" not in st.session_state:
    st.session_state.rp_agent = None
if "rp_history" not in st.session_state:
    st.session_state.rp_history = []
if "rp_persona_path" not in st.session_state:
    st.session_state.rp_persona_path = ""

# ============================================================
# 侧边栏
# ============================================================
with st.sidebar:
    st.header("Document Management")

    uploaded_file = st.file_uploader(
        "Upload a document",
        type=["pdf", "txt", "md"],
        help="Supports PDF, TXT, and Markdown files",
    )

    if uploaded_file is not None:
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Index Document", use_container_width=True):
                with st.spinner(f"Processing {uploaded_file.name}..."):
                    tmp_path = Path("data") / uploaded_file.name
                    with open(tmp_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    try:
                        docs = load_document(str(tmp_path))
                        chunks = chunk_documents(docs)
                        add_documents(chunks)
                        st.success(f"Indexed: {uploaded_file.name} ({len(chunks)} chunks)")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Failed: {e}")
        with col2:
            if st.button("Clear", use_container_width=True):
                st.rerun()

    st.divider()

    # --- 已索引文档 ---
    st.subheader("Indexed Documents")
    docs = list_indexed_documents()
    if not docs:
        st.info("No documents indexed yet.")
    else:
        for doc in docs:
            c1, c2 = st.columns([3, 1])
            with c1:
                st.caption(f"{doc['source']} ({doc['chunk_count']} chunks)")
            with c2:
                if st.button("Del", key=f"del_{doc['source']}"):
                    delete_document(doc["source"])
                    st.rerun()

    st.divider()

    # --- 角色记忆 ---
    st.subheader("Character Memory")
    mem_stats = get_memory_stats()
    if mem_stats.get("imported"):
        st.caption(
            f"{mem_stats['total_lines']} lines, "
            f"{len(mem_stats['speakers'])} speakers"
        )
        with st.expander("Speakers"):
            for sp, count in sorted(mem_stats["speakers"].items(), key=lambda x: -x[1])[:15]:
                st.caption(f"{sp}: {count}")
        if st.button("Clear Memory", use_container_width=True):
            delete_memory()
            st.rerun()
    else:
        st.caption("No memory imported.")
        route_files = sorted(Path("data/cleaned/NUKITASHI").glob("route_*.jsonl"))
        if route_files:
            selected = st.selectbox("Route:", [f.name for f in route_files])
            if st.button("Import Route", use_container_width=True):
                with st.spinner(f"Importing {selected}..."):
                    import_dialogues(
                        str(Path("data/cleaned/NUKITASHI") / selected),
                        collection_name="character_memory",
                    )
                    st.rerun()

    st.divider()

    # --- RP 角色选择 ---
    st.subheader("Roleplay Persona")
    persona_files = sorted(Path("data/personas").glob("*.yaml"))
    persona_options = [f.name for f in persona_files]
    if not persona_options:
        persona_options = ["(no personas found)"]

    selected_persona = st.selectbox(
        "Persona YAML:",
        persona_options,
        index=0 if persona_options else None,
    )

    if st.button("Load Persona", use_container_width=True):
        if persona_files and selected_persona != "(no personas found)":
            path = Path("data/personas") / selected_persona
            card = load_persona_from_yaml(str(path))
            st.session_state.rp_agent = RpAgent(card, verbose=False)
            st.session_state.rp_history = []
            st.session_state.rp_persona_path = str(path)
            st.rerun()
        else:
            # 创建最小可用 Persona 作为 fallback
            st.session_state.rp_agent = RpAgent(
                create_minimal_persona("Test"), verbose=False
            )
            st.session_state.rp_history = []
            st.rerun()

    if st.session_state.rp_agent:
        st.caption(f"Loaded: {st.session_state.rp_agent.card.name}")
        if st.button("Reset RP", use_container_width=True):
            st.session_state.rp_agent.reset()
            st.session_state.rp_history = []
            st.rerun()

    st.divider()

    with st.expander("Settings & Info"):
        st.caption(f"Model: deepseek-v4-flash")
        st.caption(f"Embedding: all-MiniLM-L6-v2 (384d)")
        st.caption(f"QA max iterations: 10")
        st.caption(f"RP temperature: 0.8")


# ============================================================
# 主区域 — 双标签
# ============================================================
tab_qa, tab_rp = st.tabs(["Knowledge Agent", "Roleplay"])

# ============================================================
# Tab 1: Knowledge Agent (QA)
# ============================================================
with tab_qa:
    st.subheader("Ask the Agent")

    if st.button("Reset QA Chat", key="reset_qa"):
        st.session_state.qa_agent.reset()
        st.session_state.qa_history = []
        st.rerun()

    # 对话历史
    for msg in st.session_state.qa_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and "steps" in msg and msg["steps"]:
                with st.expander("Thinking process", expanded=False):
                    for step in msg["steps"]:
                        iteration = step.get("iteration", "?")
                        if step.get("final"):
                            st.info(f"Iteration {iteration}: Final answer")
                        else:
                            action = step.get("action", "?")
                            args = step.get("args", {})
                            observation = step.get("observation", "")
                            st.markdown(f"**Iteration {iteration}**")
                            st.caption(f"Action: `{action}({_fmt_args_ui(args)})`")
                            st.text(observation[:500])

    if prompt := st.chat_input("Ask a question...", key="qa_input"):
        st.session_state.qa_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                result = st.session_state.qa_agent.run(prompt, verbose=False)
            answer = result["answer"]
            steps = result["steps"]
            st.markdown(answer)
            if steps:
                with st.expander("Thinking process", expanded=False):
                    for step in steps:
                        iteration = step.get("iteration", "?")
                        if step.get("final"):
                            st.info(f"Iteration {iteration}: Final answer")
                        else:
                            action = step.get("action", "?")
                            args = step.get("args", {})
                            observation = step.get("observation", "")
                            st.markdown(f"**Iteration {iteration}**")
                            st.caption(f"Action: `{action}({_fmt_args_ui(args)})`")
                            st.text(observation[:500])

        st.session_state.qa_history.append({
            "role": "assistant", "content": answer, "steps": steps,
        })

# ============================================================
# Tab 2: Roleplay (RP)
# ============================================================
with tab_rp:
    st.subheader("Character Roleplay")

    if not st.session_state.rp_agent:
        st.info(
            "Load a Persona from the sidebar to start roleplaying. "
            "Make sure character memory is imported for the full experience."
        )
    else:
        rp = st.session_state.rp_agent
        st.caption(
            f"Roleplaying as **{rp.card.name}** | "
            f"Mood: {rp.emotional_state} | "
            f"Memory: {'on' if rp._memory_available else 'off'}"
        )

        # 对话历史
        for msg in st.session_state.rp_history:
            role = msg["role"]
            with st.chat_message(role):
                st.markdown(msg["content"])
                if msg.get("debug"):
                    with st.expander("Agent internals", expanded=False):
                        d = msg["debug"]
                        if d.get("last_triggers"):
                            st.caption("Triggers matched:")
                            for t in d["last_triggers"]:
                                st.text(f"  {t['trigger']} -> {t['reaction']}")
                        if d.get("last_memory"):
                            st.caption("Memory retrieved:")
                            for m in d["last_memory"]:
                                st.text(f"  [{m['score']:.2f}] {m['content'][:120]}")

        if prompt := st.chat_input(f"Talk to {rp.card.name}...", key="rp_input"):
            # 记录用户消息
            st.session_state.rp_history.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            # 生成角色回复
            with st.chat_message("assistant"):
                with st.spinner(f"{rp.card.name} is thinking..."):
                    reply = rp.reply(prompt)
                debug_info = rp.get_debug_info()
                st.markdown(reply)

                # 显示幕后信息
                with st.expander("Agent internals", expanded=False):
                    st.caption(f"Mood: {debug_info['emotional_state']}")
                    st.caption(f"Tokens: ~{debug_info['estimated_tokens']} | "
                              f"Messages: {debug_info['message_count']}")

                    if debug_info.get("last_triggers"):
                        st.caption("Triggers matched:")
                        for t in debug_info["last_triggers"]:
                            st.text(f"  {t['trigger']} -> {t['reaction']}")

                    if debug_info.get("last_memory"):
                        st.caption("Memory retrieved:")
                        for m in debug_info["last_memory"]:
                            st.text(f"  [{m['score']:.2f}] {m['content'][:120]}")

            st.session_state.rp_history.append({
                "role": "assistant",
                "content": reply,
                "debug": debug_info,
            })
