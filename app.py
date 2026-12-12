"""
NEBULA AI - Immersive PDF Intelligence
Run with: python -m streamlit run app.py
"""

import html
import streamlit as st

from src import config
from src.llm_utils import friendly_error
from src.pdf_loader import load_pdfs
from src.rag_chain import build_inputs, get_llm, retrieve, source_list, stream_answer
from src.vector_store import build_vector_store, split_documents


st.set_page_config(
    page_title="NEBULA AI | PDF Intelligence",
    page_icon="🌌",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------- NEBULA VISUAL THEME ------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Space+Grotesk:wght@400;500;600;700&display=swap');

    :root {
        --bg: #070916;
        --panel: rgba(18, 23, 49, .78);
        --line: rgba(151, 139, 255, .22);
        --purple: #a78bfa;
        --cyan: #67e8f9;
        --text: #eef0ff;
        --muted: #9ba4c8;
    }

    .stApp {
        background:
          radial-gradient(ellipse at 12% 5%, rgba(91, 54, 180, .23), transparent 34%),
          radial-gradient(ellipse at 90% 18%, rgba(16, 132, 164, .16), transparent 30%),
          linear-gradient(145deg, #070916 0%, #0b1024 52%, #080b18 100%);
        color: var(--text);
        font-family: 'Space Grotesk', sans-serif;
    }

    [data-testid="stHeader"] { background: rgba(7, 9, 22, .72); }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, rgba(16, 19, 43, .98), rgba(8, 12, 29, .98));
        border-right: 1px solid var(--line);
    }
    [data-testid="stSidebar"] * { color: #e9eaff; }

    .block-container { padding-top: 2rem; max-width: 1180px; }
    h1, h2, h3, p, label { color: var(--text); }

    .nebula-topline {
        color: var(--cyan); font-family: 'DM Mono', monospace;
        font-size: .72rem; letter-spacing: .24em; text-transform: uppercase;
        margin-bottom: .65rem;
    }
    .nebula-title {
        font-size: clamp(2.6rem, 6vw, 4.8rem); line-height: .98;
        font-weight: 700; letter-spacing: -.065em; margin: 0;
        background: linear-gradient(100deg, #ffffff 8%, #c4b5fd 48%, #67e8f9 95%);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    }
    .nebula-subtitle {
        color: #aab2d5; font-size: 1.02rem; max-width: 720px;
        line-height: 1.65; margin-top: 1rem;
    }
    .hero {
        position: relative; overflow: hidden; padding: 2.2rem 2.1rem;
        border: 1px solid var(--line); border-radius: 26px;
        background: linear-gradient(120deg, rgba(31, 28, 73, .78), rgba(11, 35, 57, .64));
        box-shadow: 0 18px 70px rgba(0,0,0,.28), inset 0 1px rgba(255,255,255,.07);
        margin-bottom: 1.4rem;
    }
    .hero:after {
        content: ""; position: absolute; width: 260px; height: 260px;
        right: -70px; top: -100px; border-radius: 50%;
        background: radial-gradient(circle, rgba(103,232,249,.23), rgba(167,139,250,.06) 55%, transparent 72%);
        filter: blur(3px); pointer-events: none;
    }
    .orb-row { display:flex; gap:10px; align-items:center; margin-top:1.4rem; }
    .orb {
        width: 9px; height: 9px; border-radius: 50%;
        background: #67e8f9; box-shadow: 0 0 15px #67e8f9;
    }
    .orb-label { color:#b9c2e5; font: .72rem 'DM Mono', monospace; letter-spacing:.12em; }
    .metric-card, .glass-card {
        border: 1px solid var(--line); border-radius: 18px;
        background: linear-gradient(145deg, rgba(28,32,67,.78), rgba(13,22,43,.72));
        padding: 1rem 1.1rem; box-shadow: inset 0 1px rgba(255,255,255,.05);
    }
    .metric-label { color:#9ba7ce; font: .68rem 'DM Mono', monospace; letter-spacing:.13em; text-transform:uppercase; }
    .metric-value { color:#f3f2ff; font-size:1.7rem; font-weight:700; margin-top:.25rem; }
    .section-kicker { color:var(--cyan); font: .7rem 'DM Mono', monospace; letter-spacing:.18em; text-transform:uppercase; }
    .src-chip {
        display:inline-block; padding:5px 11px; margin:4px 5px 4px 0;
        border-radius:999px; background:rgba(103,232,249,.09);
        color:#a5f3fc; border:1px solid rgba(103,232,249,.25);
        font: .75rem 'DM Mono', monospace;
    }
    .token-note { color:#8490b7; font: .7rem 'DM Mono', monospace; margin-top:.6rem; }
    div[data-testid="stChatMessage"] {
        background: rgba(19, 24, 51, .72); border:1px solid rgba(151,139,255,.16);
        border-radius:18px; padding: .8rem 1rem; margin-bottom:.8rem;
    }
    .stButton > button {
        border-radius: 12px; border:1px solid rgba(167,139,250,.35);
        background:linear-gradient(100deg, rgba(124,58,237,.30), rgba(8,145,178,.20));
        color:#f5f3ff; font-weight:600; transition:all .2s ease;
    }
    .stButton > button:hover {
        border-color:#67e8f9; box-shadow:0 0 22px rgba(103,232,249,.16);
        color:white;
    }
    div[data-testid="stFileUploader"] {
        border:1px dashed rgba(103,232,249,.35); border-radius:15px;
        background:rgba(103,232,249,.035); padding:.5rem;
    }
    .stTextInput input, .stChatInput textarea {
        background:rgba(10,14,34,.9) !important; color:#fff !important;
        border:1px solid rgba(167,139,250,.3) !important;
    }
    hr { border-color:rgba(151,139,255,.18); }

    .nebula-stage { display:flex; align-items:center; justify-content:center; gap:2rem; flex-wrap:wrap; padding:1.2rem 0 1.7rem; }
    .brain-core { width:180px; height:180px; position:relative; display:grid; place-items:center; border-radius:50%; background:radial-gradient(circle,rgba(103,232,249,.18),rgba(124,58,237,.12) 48%,transparent 72%); filter:drop-shadow(0 0 22px rgba(103,232,249,.25)); animation:coreFloat 4s ease-in-out infinite; }
    .brain-core:before,.brain-core:after { content:""; position:absolute; inset:12px; border-radius:50%; border:1px solid rgba(103,232,249,.6); box-shadow:0 0 18px rgba(103,232,249,.15); animation:spinRing 9s linear infinite; }
    .brain-core:after { inset:0; border-color:rgba(167,139,250,.7); animation:spinRing 6s linear infinite reverse; }
    .brain-icon { font-size:5rem; filter:drop-shadow(0 0 18px rgba(167,139,250,.9)); animation:brainPulse 2.8s ease-in-out infinite; }
    .brain-scan { position:absolute; width:145px; height:2px; top:50%; background:linear-gradient(90deg,transparent,#67e8f9,transparent); box-shadow:0 0 12px #67e8f9; animation:scan 3s ease-in-out infinite; }
    .orbit-copy { max-width:420px; } .orbit-copy h3 { color:#e9e7ff; margin:0 0 .5rem; } .orbit-copy p { color:#aab2d5; line-height:1.6; }
    .signal-tag { display:inline-block; margin:.4rem .3rem 0 0; padding:.35rem .65rem; border:1px solid rgba(103,232,249,.24); border-radius:999px; background:rgba(103,232,249,.07); color:#a5f3fc; font: .66rem 'DM Mono',monospace; }
    .map-card { border:1px solid rgba(103,232,249,.22); border-radius:20px; padding:1rem; margin:.7rem 0 1.1rem; background:linear-gradient(135deg,rgba(16,32,61,.76),rgba(35,22,69,.62)); }
    .map-title { color:#a5f3fc; font: .7rem 'DM Mono',monospace; letter-spacing:.16em; }
    .map-flow { display:flex; align-items:center; justify-content:center; gap:.6rem; flex-wrap:wrap; padding:1.2rem .2rem .4rem; }
    .map-node { border:1px solid rgba(167,139,250,.4); border-radius:13px; padding:.7rem .8rem; min-width:100px; text-align:center; color:#f0edff; background:rgba(124,58,237,.14); font-size:.82rem; }
    .map-node.central { border-color:rgba(103,232,249,.55); background:rgba(8,145,178,.15); box-shadow:0 0 20px rgba(103,232,249,.12); }
    .map-arrow { color:#67e8f9; font:1.2rem 'DM Mono',monospace; }
    @keyframes spinRing { to { transform:rotate(360deg); } }
    @keyframes coreFloat { 0%,100% { transform:translateY(0); } 50% { transform:translateY(-9px); } }
    @keyframes brainPulse { 0%,100% { transform:scale(1); } 50% { transform:scale(1.09); } }
    @keyframes scan { 0% { transform:translateY(-55px); opacity:0; } 35% {opacity:1;} 75% {opacity:1;} 100% {transform:translateY(55px); opacity:0;} }

    </style>
    """,
    unsafe_allow_html=True,
)

SUGGESTIONS = [
    "Give me a simple summary",
    "What are the most important points?",
    "List important dates, names and numbers",
]


# --------------------------------- CACHED SERVICES --------------------------
@st.cache_resource(show_spinner=False)
def load_llm(api_key):
    """Create and reuse the Groq model for this API key."""
    return get_llm(api_key)


# -------------------------------- SESSION STATE -----------------------------
def init_state():
    defaults = {
        "messages": [],
        "vector_store": None,
        "stats": None,
        "indexed_signature": None,
        "warnings": [],
        "pending_question": None,
        "top_k": config.TOP_K,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def reset_documents():
    st.session_state.vector_store = None
    st.session_state.stats = None
    st.session_state.indexed_signature = None
    st.session_state.warnings = []
    st.session_state.messages = []


# -------------------------------- PDF INDEXING ------------------------------
def index_documents(files):
    """Read PDFs, split text, and build the keyword search store."""
    st.session_state.warnings = []

    with st.status("Preparing your knowledge galaxy...", expanded=True) as status:
        try:
            st.write("◈ Reading PDF pages...")
            documents, warnings = load_pdfs(files)
            st.session_state.warnings = warnings

            if not documents:
                status.update(label="No readable text found", state="error")
                return

            st.write("◈ Dividing content into searchable passages...")
            chunks = split_documents(documents)
            if not chunks:
                status.update(label="No readable text found", state="error")
                return

            st.write("◈ Building the document search map...")
            store = build_vector_store(chunks)

        except Exception as error:
            status.update(label="Indexing failed", state="error")
            st.error(f"Could not index the documents: {error}")
            return

        st.session_state.vector_store = store
        st.session_state.stats = {
            "files": len({d.metadata["source"] for d in documents}),
            "pages": len(documents),
            "chunks": len(chunks),
        }
        st.session_state.indexed_signature = tuple((f.name, f.size) for f in files)
        st.session_state.messages = []
        status.update(label="Knowledge galaxy is ready", state="complete", expanded=False)


# -------------------------------- SIDEBAR -----------------------------------
def render_sidebar():
    with st.sidebar:
        st.markdown("## 🌌 NEBULA AI")
        st.caption("PDF INTELLIGENCE SYSTEM")
        st.divider()

        st.markdown('<p class="section-kicker">01 / Upload knowledge</p>', unsafe_allow_html=True)
        files = st.file_uploader(
            "Drop your PDF files here",
            type=["pdf"],
            accept_multiple_files=True,
            help="Upload one or more text-based PDF documents.",
        )

        signature = tuple((f.name, f.size) for f in files) if files else None
        is_current = signature is not None and signature == st.session_state.indexed_signature

        if st.button(
            "✦  Build knowledge map",
            type="primary",
            use_container_width=True,
            disabled=not files or is_current,
        ):
            index_documents(files)
            if st.session_state.vector_store is not None:
                st.rerun()

        if st.session_state.stats:
            st.markdown(
                """
                <div class="nebula-stage">
                  <div class="brain-core"><div class="brain-icon">🧠</div><div class="brain-scan"></div></div>
                  <div class="orbit-copy">
                    <div class="section-kicker">LIVE · AI CORE VISUALIZATION</div>
                    <h3>Your document intelligence engine</h3>
                    <p>An animated AI core represents the intelligence interface. Upload a PDF
                    and ask questions to explore the information inside your documents.</p>
                    <span class="signal-tag">PDF INGESTION</span>
                    <span class="signal-tag">CONTEXT SEARCH</span>
                    <span class="signal-tag">GROQ RESPONSE</span>
                  </div>
                </div>
                <div class="map-card">
                  <div class="map-title">HOLOGRAPHIC KNOWLEDGE FLOW · CONCEPT VIEW</div>
                  <div class="map-flow">
                    <div class="map-node">📄 PDF FILES</div><div class="map-arrow">⟶</div>
                    <div class="map-node">✂ CHUNKS</div><div class="map-arrow">⟶</div>
                    <div class="map-node central">✧ SEARCH</div><div class="map-arrow">⟶</div>
                    <div class="map-node">🤖 AI ANSWER</div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            stats = st.session_state.stats
            st.success(
                f"Ready · {stats['files']} file(s) · {stats['pages']} pages · "
                f"{stats['chunks']} passages"
            )
            if files and not is_current:
                st.info("New files detected. Build the knowledge map again.")

        for warning in st.session_state.warnings:
            st.warning(warning)
        st.divider()
        st.markdown('<p class="section-kicker">02 / Search controls</p>', unsafe_allow_html=True)
        st.session_state.top_k = st.slider(
            "Passages per answer",
            1, 8, config.TOP_K,
            help="Number of document passages considered for each question.",
        )

        col1, col2 = st.columns(2)
        if col1.button("Clear chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
        if col2.button("Remove PDFs", use_container_width=True):
            reset_documents()
            st.rerun()

        st.divider()
        st.caption(f"MODEL · {config.GROQ_MODEL}")
        st.caption("LOCAL PDF SEARCH · GROQ ANSWERS")


# -------------------------------- SOURCE DISPLAY ---------------------------
def render_sources(sources):
    if not sources:
        return

    seen, chips = set(), []
    for source in sources:
        key = (source["source"], source["page"])
        if key not in seen:
            seen.add(key)
            chips.append(
                f"<span class='src-chip'>◈ {html.escape(str(source['source']))} · "
                f"PAGE {source['page']}</span>"
            )

    st.markdown("".join(chips), unsafe_allow_html=True)

    with st.expander("Explore retrieved passages"):
        for source in sources:
            st.markdown(f"**{source['source']} · Page {source['page']}**")
            st.text(source["text"])


def render_message(message):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            render_sources(message.get("sources"))
            if message.get("tokens"):
                st.markdown(
                    f"<div class='token-note'>CONTEXT · {message['tokens']:,} INPUT TOKENS</div>",
                    unsafe_allow_html=True,
                )


# -------------------------------- CHAT ANSWERING ---------------------------
def answer_question(question, api_key):
    history = list(st.session_state.messages)

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            docs = retrieve(
                st.session_state.vector_store,
                question,
                k=st.session_state.top_k,
            )
            inputs, tokens = build_inputs(question, docs, history)

            placeholder = st.empty()
            placeholder.markdown("◈ Connecting to the knowledge galaxy...")
            answer = ""

            for piece in stream_answer(load_llm(api_key), inputs):
                answer += piece
                placeholder.markdown(answer + "▌")

            placeholder.markdown(
                answer or "_The model returned an empty answer. Please try again._"
            )

        except Exception as error:
            st.error(friendly_error(error))
            return

        if not answer.strip():
            return

        sources = source_list(docs)
        render_sources(sources)
        st.markdown(
            f"<div class='token-note'>CONTEXT · {tokens:,} INPUT TOKENS</div>",
            unsafe_allow_html=True,
        )

    st.session_state.messages.append({"role": "user", "content": question})
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "sources": sources,
            "tokens": tokens,
        }
    )


# ------------------------------ GENERAL CHAT -------------------------------
def answer_general_question(question, api_key):
    """Answer general questions without requiring a PDF upload."""
    history = list(st.session_state.messages)

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            llm = load_llm(api_key)
            chat_messages = [
                ("system", "You are NEBULA AI, a helpful, friendly, accurate assistant. "
                           "Answer general questions clearly. Explain technical topics "
                           "step by step when useful. If unsure, say so honestly.")
            ]
            for item in history[-12:]:
                chat_messages.append((item["role"], item["content"]))
            chat_messages.append(("human", question))

            placeholder = st.empty()
            placeholder.markdown("◈ Connecting to NEBULA AI...")
            answer = ""
            for piece in llm.stream(chat_messages):
                content = getattr(piece, "content", "")
                if isinstance(content, str):
                    answer += content
                elif isinstance(content, list):
                    answer += "".join(
                        part.get("text", "") for part in content
                        if isinstance(part, dict)
                    )
                placeholder.markdown(answer + "▌")

            placeholder.markdown(
                answer or "_The model returned an empty answer. Please try again._"
            )
        except Exception as error:
            st.error(friendly_error(error))
            return

    if answer.strip():
        st.session_state.messages.append({"role": "user", "content": question})
        st.session_state.messages.append(
            {"role": "assistant", "content": answer, "sources": [], "tokens": None}
        )


# -------------------------------- MAIN PAGE ---------------------------------
def main():
    init_state()

    api_key = config.get_api_key()
    if not api_key:
        st.error(
            "Groq API key not found. Check that your .env file contains "
            "GROQ_API_KEY=your_key, then restart the app."
        )
        st.stop()

    render_sidebar()

    st.markdown(
        """
        <section class="hero">
          <div class="nebula-topline">INTELLIGENCE BEYOND DOCUMENTS · SYSTEM ONLINE</div>
          <h1 class="nebula-title">NEBULA AI</h1>
          <p class="nebula-subtitle">
            Your documents. One intelligent universe. Upload PDFs, build a searchable
            knowledge map, and ask questions with page-level source references.
          </p>
          <div class="orb-row">
            <span class="orb"></span>
            <span class="orb-label">NEURAL INTERFACE READY</span>
          </div>
        </section>
        """,
        unsafe_allow_html=True,
    )

    stats = st.session_state.stats
    ready = st.session_state.vector_store is not None

    metric1, metric2, metric3 = st.columns(3)
    metric_values = [
        ("DOCUMENTS", stats["files"] if stats else "—"),
        ("PAGES SCANNED", stats["pages"] if stats else "—"),
        ("SEARCH PASSAGES", stats["chunks"] if stats else "—"),
    ]
    for column, (label, value) in zip((metric1, metric2, metric3), metric_values):
        with column:
            st.markdown(
                f"<div class='metric-card'><div class='metric-label'>{label}</div>"
                f"<div class='metric-value'>{value}</div></div>",
                unsafe_allow_html=True,
            )

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<p class="section-kicker">03 / Ask the knowledge galaxy</p>', unsafe_allow_html=True)

    if ready:
        st.caption("PDF MODE · Answers are grounded in your uploaded document.")
    else:
        st.markdown(
            """
            <div class="glass-card">
              <h3>✧ NEBULA AI is ready to chat</h3>
              <p style="color:#aab2d5">
                Ask general questions without uploading a PDF. You can upload a PDF
                later to switch to document-based answers.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption("GENERAL CHAT MODE · NO PDF REQUIRED")

    for message in st.session_state.messages:
        render_message(message)

    placeholder_text = (
        "Ask anything about your uploaded PDFs..." if ready
        else "Ask NEBULA AI anything..."
    )
    user_input = st.chat_input(placeholder_text)
    question = st.session_state.pending_question or user_input
    st.session_state.pending_question = None

    if not st.session_state.messages and not question:
        st.caption("TRY ASKING")
        suggestions = (
            SUGGESTIONS if ready else
            ["Explain Python in simple words", "What is Generative AI?", "Help me prepare for an interview"]
        )
        suggestion_columns = st.columns(3)
        for column, suggestion in zip(suggestion_columns, suggestions):
            with column:
                if st.button(suggestion, use_container_width=True):
                    st.session_state.pending_question = suggestion
                    st.rerun()

    if question:
        if ready:
            answer_question(question, api_key)
        else:
            answer_general_question(question, api_key)


main()
