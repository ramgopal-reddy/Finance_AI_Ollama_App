# import app as st
import streamlit as st
import ollama
import os
from datetime import datetime

st.set_page_config(page_title="FinanaceAdvisor AI — RAG Assistant", layout="wide", page_icon="💰")

# ============================================================
#  GLOBAL STYLE — Finance / Money themed modern UI
# ============================================================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Poppins:wght@600;700;800&display=swap');

    html, body, [class*="css"]  {
        font-family: 'Inter', sans-serif;
    }

    .main .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        max-width: 1000px;
    }

    /* ---------- Hero header ---------- */
    .fin-hero {
        background: linear-gradient(135deg, #064e3b 0%, #065f46 45%, #047857 100%);
        border-radius: 20px;
        padding: 2.2rem 2rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 10px 30px rgba(4, 120, 87, 0.25);
        position: relative;
        overflow: hidden;
    }
    .fin-hero::after {
        content: "";
        position: absolute;
        right: -40px; top: -40px;
        width: 180px; height: 180px;
        background: radial-gradient(circle, rgba(251,191,36,0.25) 0%, rgba(251,191,36,0) 70%);
        border-radius: 50%;
    }
    .fin-hero h1 {
        font-family: 'Poppins', sans-serif;
        color: #ffffff;
        font-size: 2rem;
        margin: 0 0 0.35rem 0;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    .fin-hero p {
        color: #d1fae5;
        font-size: 0.95rem;
        max-width: 640px;
        margin: 0;
    }
    .fin-badge {
        display: inline-block;
        background: rgba(251, 191, 36, 0.15);
        color: #fbbf24;
        border: 1px solid rgba(251, 191, 36, 0.4);
        border-radius: 999px;
        padding: 0.15rem 0.7rem;
        font-size: 0.72rem;
        font-weight: 600;
        margin-top: 0.9rem;
        letter-spacing: 0.03em;
    }

    /* ---------- Metric cards ---------- */
    .metric-card {
        background: var(--background-color, #ffffff);
        border: 1px solid rgba(4, 120, 87, 0.15);
        border-radius: 14px;
        padding: 0.9rem 1.1rem;
        text-align: left;
        box-shadow: 0 2px 10px rgba(0,0,0,0.03);
    }
    .metric-card .m-label {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #6b7280;
        font-weight: 600;
    }
    .metric-card .m-value {
        font-size: 1.4rem;
        font-weight: 800;
        color: #047857;
        font-family: 'Poppins', sans-serif;
    }
    .metric-card .m-icon { font-size: 1.3rem; }

    /* ---------- Chat bubbles ---------- */
    div[data-testid="stChatMessage"] {
        border-radius: 16px;
        padding: 0.6rem 0.9rem;
        border: 1px solid rgba(4, 120, 87, 0.08);
    }

    /* ---------- Context / insight cards ---------- */
    .context-card {
        background: linear-gradient(135deg, rgba(4,120,87,0.06), rgba(251,191,36,0.05));
        border-left: 3px solid #059669;
        border-radius: 10px;
        padding: 0.65rem 0.9rem;
        margin-bottom: 0.55rem;
        font-size: 0.85rem;
    }
    .score-badge {
        display: inline-block;
        background: #059669;
        color: white;
        border-radius: 999px;
        padding: 0.05rem 0.6rem;
        font-size: 0.7rem;
        font-weight: 700;
        margin-bottom: 0.3rem;
    }

    /* ---------- Sidebar ---------- */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #000000 0%, #000000 100%);
        border-right: 1px solid rgba(4,120,87,0.1);
    }
    section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3 {
        color: #065f46;
        font-family: 'Poppins', sans-serif;
    }

    div[data-testid="stStatusWidget"] { display: none; }
    footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# Model Configurations
EMBEDDING_MODEL = 'hf.co/CompendiumLabs/bge-base-en-v1.5-gguf:Q4_K_M'
LANGUAGE_MODEL = 'hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF:latest'

# --- 1. Vector DB Setup & Caching ---
@st.cache_resource
def initialize_vector_db():
    """Loads the dataset and computes embeddings once, caching the results."""
    dataset_path = 'finance-point.txt'
    
    # Check if file exists to prevent crashing
    if not os.path.exists(dataset_path):
        # Creating a fallback file for demonstration if it doesn't exist
        with open(dataset_path, 'w') as f:
            f.write("Money is a medium of exchange used to buy goods and services.\n")
            f.write("Personal finance is the process of managing income, expenses, savings, investments, and debt.\n")
            f.write("Financial literacy is the ability to understand and make informed financial decisions.\n")
            f.write("Budgeting helps prepare for major future expenses and life events.\n")
            f.write("A savings goal provides motivation and direction for consistent saving.\n")

    with open(dataset_path, 'r',encoding='utf-8') as file:
        dataset = file.readlines()
    
    vector_db = []
    
    # Progress bar for visual feedback during startup embedding generation
    status_text = st.empty()
    progress_bar = st.progress(0)
    
    for i, chunk in enumerate(dataset):
        chunk = chunk.strip()
        if not chunk:
            continue
        status_text.text(f"Embedding chunk {i+1}/{len(dataset)}...")
        try:
            embedding = ollama.embed(model=EMBEDDING_MODEL, input=chunk)['embeddings'][0]
            vector_db.append((chunk, embedding))
        except Exception as e:
            st.error(f"Error connecting to Ollama: {e}")
            return []
        progress_bar.progress((i + 1) / len(dataset))
        
    # Clear the loading indicators when done
    status_text.empty()
    progress_bar.empty()
    return vector_db

# Initialize the database
with st.spinner("Initializing Vector Database and generating embeddings..."):
    VECTOR_DB = initialize_vector_db()


# --- 2. Helper Functions ---
def cosine_similarity(a, b):
    dot_product = sum([x * y for x, y in zip(a, b)])
    norm_a = sum([x**2 for x in a])**0.5
    norm_b = sum([x**2 for x in b])**0.5
    if int(norm_a * norm_b) == 0:
        return 0
    return dot_product / (norm_a * norm_b)

## Retrieval function that takes a user query, computes its embedding, and finds the most similar chunks in the VECTOR_DB based on cosine similarity.
def retrieve(query, top_n=3):
  query_embedding = ollama.embed(model=EMBEDDING_MODEL, input=query)['embeddings'][0]
  # temporary list to store (chunk, similarity) pairs
  similarities = []
  for chunk, embedding in VECTOR_DB:
    similarity = cosine_similarity(query_embedding, embedding)
    similarities.append((chunk, similarity))
  # sort by similarity in descending order, because higher similarity means more relevant chunks
  similarities.sort(key=lambda x: x[1], reverse=True)
  # finally, return the top N most relevant chunks
  return similarities[:top_n]


# ============================================================
#  3. UI AND INTERACTION — Finance / Money themed dashboard
# ============================================================

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "queries_asked" not in st.session_state:
    st.session_state.queries_asked = 0
if "pending_query" not in st.session_state:
    st.session_state.pending_query = None

# ---------- Hero header ----------
st.markdown(f"""
<div class="fin-hero">
    <h1> FinanaceAdvisor AI</h1>
    <p>Your personal knowledge assistant for money matters — ask about budgeting, savings,
    taxes, and financial literacy. Every answer is grounded in your local knowledge base
    using retrieval-augmented generation.</p>
    <span class="fin-badge"> RUNNING 100% LOCALLY VIA OLLAMA</span>
</div>
""", unsafe_allow_html=True)

# ---------- Metric row (dashboard feel) ----------
m1, m2, m3, m4 = st.columns(4)
with m1:
    st.markdown(f"""
    <div class="metric-card"><span class="m-icon"></span><br>
    <span class="m-label">Knowledge Chunks</span><br>
    <span class="m-value">{len(VECTOR_DB)}</span></div>
    """, unsafe_allow_html=True)
with m2:
    st.markdown(f"""
    <div class="metric-card"><span class="m-icon"></span><br>
    <span class="m-label">Questions Asked</span><br>
    <span class="m-value">{st.session_state.queries_asked}</span></div>
    """, unsafe_allow_html=True)
with m3:
    st.markdown(f"""
    <div class="metric-card"><span class="m-icon"></span><br>
    <span class="m-label">Status</span><br>
    <span class="m-value">{"Live" if VECTOR_DB else "Offline"}</span></div>
    """, unsafe_allow_html=True)
with m4:
    st.markdown(f"""
    <div class="metric-card"><span class="m-icon"></span><br>
    <span class="m-label">Session Time</span><br>
    <span class="m-value">{datetime.now().strftime('%H:%M')}</span></div>
    """, unsafe_allow_html=True)

st.write("")

# ---------- Sidebar: finance advisor console ----------
with st.sidebar:
    st.header(" Advisor Console")

    if VECTOR_DB:
        st.success(f" {len(VECTOR_DB)} finance chunks loaded")
    else:
        st.error("⚠️ No data loaded — check Ollama connection")

    st.markdown("---")
    st.subheader(" Retrieval Settings")
    top_n = st.slider("Chunks to retrieve", min_value=1, max_value=10, value=5)
    show_scores = st.checkbox("💯 Show similarity scores", value=True)

    st.markdown("---")
    st.subheader(" Model Info")
    st.caption(f"**Embedding:** `{EMBEDDING_MODEL.split('/')[-1]}`")
    st.caption(f"**Language model:** `{LANGUAGE_MODEL.split('/')[-1]}`")

    st.markdown("---")
    st.subheader("🔎 Retrieved Insights")
    context_placeholder = st.container()
    with context_placeholder:
        st.info("💡 Ask a money-related question to see matching insights here.")

    st.markdown("---")
    if st.button("🗑️ Clear conversation", use_container_width=True):
        st.session_state.chat_history = []
        st.session_state.queries_asked = 0
        st.rerun()

# ---------- Suggested finance questions ----------
if not st.session_state.chat_history:
    st.markdown("##### 💡 Try asking about:")
    suggestions = [
        "💵 What is personal finance?",
        "📈 How do I build a budget?",
        "🎯 Why set a savings goal?",
        "🧠 What is financial literacy?",
    ]
    cols = st.columns(len(suggestions))
    for col, s in zip(cols, suggestions):
        if col.button(s, use_container_width=True):
            st.session_state.pending_query = s.split(" ", 1)[1]

st.markdown("---")

# ---------- Render chat history ----------
for msg in st.session_state.chat_history:
    avatar = "🧑‍💼" if msg["role"] == "user" else "💰"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])

# ---------- Chat input ----------
typed_query = st.chat_input("💬 Ask FinAdvisor AI about budgeting, savings, taxes, or money...")
input_query = st.session_state.pending_query or typed_query
st.session_state.pending_query = None

if input_query:
    st.session_state.queries_asked += 1

    # Show and store the user message
    st.session_state.chat_history.append({"role": "user", "content": input_query})
    with st.chat_message("user", avatar="🧑‍💼"):
        st.markdown(input_query)

    # Perform Retrieval
    with st.spinner("📊 Analyzing your financial knowledge base..."):
        retrieved_knowledge = retrieve(input_query, top_n=top_n)

    # Update the sidebar with the retrieved chunks for this query
    with st.sidebar:
        with context_placeholder:
            context_placeholder.empty()
        with context_placeholder:
            for chunk, similarity in retrieved_knowledge:
                badge = f'<span class="score-badge">💰 {similarity:.2f}</span>' if show_scores else ""
                st.markdown(
                    f'<div class="context-card">{badge}<br>{chunk}</div>',
                    unsafe_allow_html=True,
                )

    context_str = '\n'.join([f' - {chunk}' for chunk, similarity in retrieved_knowledge])

    instruction_prompt = f"""You are a helpful chatbot.
Use only the following pieces of context to answer the question. Don't make up any new information:
{context_str}
"""

    # Assistant response, streamed into a chat bubble
    with st.chat_message("assistant", avatar="💰"):
        response_placeholder = st.empty()
        full_response = ""

        with st.expander("📎 Financial context used for this answer", expanded=False):
            for chunk, similarity in retrieved_knowledge:
                st.markdown(f"**💯 {similarity:.2f}** — {chunk}")

        try:
            stream = ollama.chat(
                model=LANGUAGE_MODEL,
                messages=[
                    {'role': 'system', 'content': instruction_prompt},
                    {'role': 'user', 'content': input_query},
                ],
                stream=True,
            )

            for chunk in stream:
                token = chunk['message']['content']
                full_response += token
                response_placeholder.markdown(full_response + "▌")

            response_placeholder.markdown(full_response)

        except Exception as e:
            full_response = f"⚠️ Error generating chat response: {e}"
            response_placeholder.error(full_response)

    # Store assistant reply in history
    st.session_state.chat_history.append({"role": "assistant", "content": full_response})