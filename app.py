import streamlit as st
import duckdb
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import json
import time
import os
from groq import Groq

from utils.schema import get_schema_context
from utils.db import init_database, run_query
from utils.charts import render_chart
from utils.rag import RAGPipeline          # ← CHANGE 1: import RAG

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="BI Agent · Instacart",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:ital,wght@0,400;0,500;1,400&family=DM+Sans:ital,opsz,wght@0,9..40,300;0,9..40,500;0,9..40,700;1,9..40,300&display=swap');

html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}

.stApp { background: #0d0f14; color: #e8e6df; }

[data-testid="stSidebar"] {
    background: #12151c !important;
    border-right: 1px solid #1e2330;
}
.user-msg {
    background: #1a1f2e;
    border: 1px solid #252b3d;
    border-radius: 12px;
    padding: 14px 18px;
    margin: 8px 0;
    font-size: 15px;
    color: #c8c5bc;
}
.assistant-msg {
    background: #111420;
    border: 1px solid #1e2330;
    border-left: 3px solid #4ade80;
    border-radius: 0 12px 12px 0;
    padding: 14px 18px;
    margin: 8px 0;
    font-size: 15px;
    color: #e8e6df;
}
.sql-block {
    background: #0a0c12;
    border: 1px solid #1e2330;
    border-radius: 8px;
    padding: 12px 16px;
    font-family: 'DM Mono', monospace;
    font-size: 12px;
    color: #7dd3fc;
    overflow-x: auto;
    margin: 8px 0;
}
.badge {
    display: inline-block;
    background: #1a2e1a;
    color: #4ade80;
    border: 1px solid #166534;
    border-radius: 4px;
    font-size: 11px;
    font-family: 'DM Mono', monospace;
    padding: 2px 8px;
    margin: 2px;
}
h1, h2, h3 { font-family: 'DM Sans', sans-serif; font-weight: 700; }
.stTextInput > div > div > input,
.stTextArea > div > div > textarea {
    background: #1a1f2e !important;
    border: 1px solid #252b3d !important;
    color: #e8e6df !important;
    border-radius: 8px !important;
    font-family: 'DM Sans', sans-serif !important;
}
.stButton > button {
    background: #166534 !important;
    color: #4ade80 !important;
    border: 1px solid #15803d !important;
    border-radius: 8px !important;
    font-family: 'DM Mono', monospace !important;
    font-size: 13px !important;
    font-weight: 500 !important;
}
.stButton > button:hover {
    background: #15803d !important;
    border-color: #4ade80 !important;
}
details {
    background: #0f1218 !important;
    border: 1px solid #1e2330 !important;
    border-radius: 8px !important;
}
</style>
""", unsafe_allow_html=True)

# ── Session state ─────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "db" not in st.session_state:
    st.session_state.db = None
if "db_ready" not in st.session_state:
    st.session_state.db_ready = False
if "schema_context" not in st.session_state:
    st.session_state.schema_context = ""
if "stats" not in st.session_state:
    st.session_state.stats = {}
if "rag" not in st.session_state:                # ← CHANGE 2: RAG state slot
    st.session_state.rag = None

# ── Groq client ───────────────────────────────────────────────────────────────
@st.cache_resource
def get_client():
    api_key = os.environ.get("GROQ_API_KEY", "")
    if not api_key:
        return None
    return Groq(api_key=api_key)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🛒 BI Agent")
    st.markdown("<div style='height:1px;background:#1e2330;margin:8px 0 16px'></div>", unsafe_allow_html=True)

    api_key = st.text_input(
        "Groq API Key",
        type="password",
        value=os.environ.get("GROQ_API_KEY", ""),
        help="Free key at console.groq.com — no billing needed"
    )
    if api_key:
        os.environ["GROQ_API_KEY"] = api_key

    st.markdown("<div style='height:1px;background:#1e2330;margin:16px 0'></div>", unsafe_allow_html=True)

    data_dir = st.text_input(
        "Data Directory",
        value="./data",
        help="Folder containing the 6 Instacart CSV files"
    )

    load_btn = st.button("⚡ Load Dataset", use_container_width=True)

    if load_btn or st.session_state.db_ready:
        if not st.session_state.db_ready:
            with st.spinner("Loading CSVs into DuckDB..."):
                try:
                    abs_data_dir = os.path.abspath(data_dir)
                    db_obj, stats_obj = init_database(abs_data_dir)
                    schema_ctx = get_schema_context(db_obj)
                    st.session_state.db = db_obj
                    st.session_state.stats = stats_obj
                    st.session_state.schema_context = schema_ctx

                    # ── CHANGE 3: Build RAG index at load time ──────────────
                    with st.spinner("Building RAG index..."):
                        st.session_state.rag = RAGPipeline(schema_ctx)
                    # ────────────────────────────────────────────────────────

                    st.session_state.db_ready = True
                    st.success("✓ Dataset loaded")
                except Exception as e:
                    st.error(f"Error: {e}")
        else:
            st.markdown("<span class='badge'>✓ CONNECTED</span>", unsafe_allow_html=True)

    if st.session_state.db_ready and st.session_state.stats:
        st.markdown("<div style='height:1px;background:#1e2330;margin:16px 0'></div>", unsafe_allow_html=True)
        st.markdown("**Dataset Stats**")
        for label, val in st.session_state.stats.items():
            st.markdown(
                f"<div style='display:flex;justify-content:space-between;font-size:12px;margin:4px 0'>"
                f"<span style='color:#6b7280'>{label}</span>"
                f"<span style='color:#4ade80;font-family:DM Mono,monospace'>{val}</span>"
                f"</div>",
                unsafe_allow_html=True
            )

        # Show enriched RAG metadata
        if st.session_state.rag:
            rag_meta = st.session_state.rag.metadata_summary()
            for label, val in [
                ("RAG chunks",   rag_meta.get("total_chunks", st.session_state.rag.chunk_count)),
                ("Vocab terms",  rag_meta.get("vocab_terms", "—")),
                ("QA turns",     rag_meta.get("qa_turns_indexed", 0)),
                ("Est. tokens",  f"{rag_meta.get('total_token_estimate', 0):,}"),
            ]:
                st.markdown(
                    f"<div style='display:flex;justify-content:space-between;font-size:12px;margin:4px 0'>"
                    f"<span style='color:#6b7280'>{label}</span>"
                    f"<span style='color:#4ade80;font-family:DM Mono,monospace'>{val}</span>"
                    f"</div>",
                    unsafe_allow_html=True
                )
            # Indexed tables tooltip
            indexed = rag_meta.get("indexed_tables", [])
            if indexed:
                st.markdown(
                    f"<div style='font-size:11px;color:#4b5563;margin-top:4px'>"
                    f"Indexed: {', '.join(indexed)}</div>",
                    unsafe_allow_html=True
                )

    st.markdown("<div style='height:1px;background:#1e2330;margin:16px 0'></div>", unsafe_allow_html=True)
    st.markdown("**Example Queries**")
    for q in [
        "Top 10 departments by order volume",
        "What hour of day has the most orders?",
        "Which aisles have the highest reorder rate?",
        "Top 5 products by reorder count",
        "Average basket size by day of week",
        "Show reorder rate vs avg cart position by department",
    ]:
        if st.button(q, key=f"ex_{q}", use_container_width=True):
            st.session_state.pending_query = q

    if st.button("🗑 Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ── Main area ─────────────────────────────────────────────────────────────────
col_title, col_status = st.columns([3, 1])
with col_title:
    st.markdown("# Conversational BI Agent")
    st.markdown(
        "<p style='color:#6b7280;font-size:14px;margin-top:-12px'>"
        "Ask questions in plain English · Instacart Market Basket · 3.4M orders</p>",
        unsafe_allow_html=True
    )
with col_status:
    if st.session_state.db_ready:
        st.markdown(
            "<div style='text-align:right;padding-top:20px'>"
            "<span class='badge'>🟢 DB READY</span></div>",
            unsafe_allow_html=True
        )

st.markdown("<div style='height:1px;background:#1e2330;margin:0 0 20px'></div>", unsafe_allow_html=True)

# ── Chat history ──────────────────────────────────────────────────────────────
with st.container():
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            st.markdown(f"<div class='user-msg'>💬 {msg['content']}</div>", unsafe_allow_html=True)
        else:
            data = msg.get("data", {})
            st.markdown(f"<div class='assistant-msg'>🤖 {data.get('explanation', msg['content'])}</div>", unsafe_allow_html=True)
            if data.get("error"):
                st.error(f"Query error: {data['error']}")
            elif data.get("df_json"):
                df = pd.read_json(data["df_json"])
                render_chart(df, data.get("chart_type", "table"), data.get("chart_title", ""))
                with st.expander("📊 View data table"):
                    st.dataframe(df, use_container_width=True)
            if data.get("sql"):
                with st.expander("🔍 View generated SQL"):
                    st.markdown(f"<div class='sql-block'>{data['sql']}</div>", unsafe_allow_html=True)

# ── Input ─────────────────────────────────────────────────────────────────────
st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)

pending = st.session_state.get("pending_query", "")
user_input = st.chat_input("Ask anything about the Instacart dataset...", disabled=not st.session_state.db_ready)
if pending and not user_input:
    user_input = pending
    st.session_state.pending_query = ""

# ── LLM pipeline ─────────────────────────────────────────────────────────────
def build_system_prompt(focused_context: str) -> str:
    # ── CHANGE 4: accepts focused_context from RAG instead of full schema ──
    return f"""You are an expert data analyst and SQL engineer working with the Instacart Market Basket Analysis dataset.

RETRIEVED CONTEXT (schema + facts relevant to this query):
{focused_context}

SQL RULES:
- Always use the view order_products_all instead of order_products_prior or order_products_train directly.
- For percentage calculations, use CAST(x AS FLOAT) to avoid integer division.
- Always LIMIT results to at most 50 rows unless the user explicitly asks for all.
- Use column aliases that are human-readable.
- For reorder rate: SUM(reordered) / COUNT(*) as a float.

CHART SELECTION RULES:
- bar: rankings, comparisons by category (top N departments, products)
- line: time series, trends, sequential data (hour of day, day of week)
- pie: proportions (only if fewer than 7 categories)
- scatter: correlations between two numeric variables
- histogram: distributions
- table: when data has many columns or the user asks for a list

You must ALWAYS respond with valid JSON in this exact format:
{{
  "sql": "SELECT ...",
  "chart_type": "bar|line|pie|scatter|histogram|table",
  "chart_title": "Human readable title",
  "explanation": "1-2 sentence plain English explanation of what you found and why you wrote the query this way",
  "x_col": "column name for x axis",
  "y_col": "column name for y axis"
}}

If a question cannot be answered from the available data, respond with:
{{
  "sql": null,
  "chart_type": "table",
  "chart_title": "",
  "explanation": "I can't answer this because [reason]. The dataset contains [what it does contain].",
  "x_col": null,
  "y_col": null
}}

Do not include any text outside the JSON object. No markdown, no preamble, no explanation outside the JSON.
"""


def call_llm(user_question: str, history: list, focused_context: str) -> dict:
    # ── uses focused_context (RAG output) instead of raw schema_context ──
    client = get_client()
    if not client:
        return {"error": "No API key set.", "sql": None, "explanation": "Please enter your Groq API key in the sidebar."}

    messages = [{"role": "system", "content": build_system_prompt(focused_context)}]
    for m in history[-6:]:
        if m["role"] == "user":
            messages.append({"role": "user", "content": m["content"]})
        else:
            content = m.get("data", {}).get("raw_response", "")
            if content:
                messages.append({"role": "assistant", "content": content})
    messages.append({"role": "user", "content": user_question})

    try:
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            max_tokens=1500,
            temperature=0,
            messages=messages,
        )
        raw = response.choices[0].message.content.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        raw = raw.strip()
        result = json.loads(raw)
        result["raw_response"] = raw
        return result
    except json.JSONDecodeError as e:
        return {"error": f"LLM returned invalid JSON: {e}", "sql": None, "explanation": "Parsing error."}
    except Exception as e:
        return {"error": str(e), "sql": None, "explanation": "API call failed."}


def run_with_retry(db, sql, llm_result, focused_context, history):
    client = get_client()
    for attempt in range(3):
        df, error = run_query(db, sql)
        if error is None:
            return df, None, llm_result
        if attempt < 2 and client:
            retry_result = call_llm(
                f"The following SQL failed with error: {error}\n\nFailed SQL:\n{sql}\n\nPlease fix the SQL and return the same JSON format.",
                history, focused_context
            )
            new_sql = retry_result.get("sql")
            if new_sql:
                sql = new_sql
                llm_result = retry_result
            else:
                break
        else:
            break
    return None, error, llm_result


# ── Process input ─────────────────────────────────────────────────────────────
if user_input and user_input.strip():
    if not st.session_state.db_ready:
        st.warning("Please load the dataset first (sidebar → Load Dataset).")
    elif not os.environ.get("GROQ_API_KEY"):
        st.warning("Please enter your Groq API key in the sidebar. Get a free one at console.groq.com")
    else:
        st.session_state.messages.append({"role": "user", "content": user_input})

        with st.spinner("🤖 Thinking..."):

            # ── CHANGE 4 (cont): retrieve focused context via RAG ──────────
            rag: RAGPipeline = st.session_state.rag
            focused_context = rag.retrieve(
                query=user_input,
                messages=st.session_state.messages[:-1],   # history before this turn
                top_k=4,
            )
            # ──────────────────────────────────────────────────────────────

            llm_result = call_llm(user_input, st.session_state.messages[:-1], focused_context)
            msg_data = {}

            if llm_result.get("error") and not llm_result.get("sql"):
                msg_data = {"explanation": llm_result.get("explanation", "Something went wrong."), "error": llm_result.get("error", ""), "raw_response": ""}
            elif llm_result.get("sql") is None:
                msg_data = {"explanation": llm_result.get("explanation", "Can't answer this."), "sql": None, "raw_response": ""}
            else:
                sql = llm_result["sql"]
                df, error, final_result = run_with_retry(
                    st.session_state.db, sql, llm_result,
                    focused_context,                        # pass focused_context to retry
                    st.session_state.messages
                )
                msg_data = {
                    "explanation": final_result.get("explanation", ""),
                    "sql": final_result.get("sql", sql),
                    "chart_type": final_result.get("chart_type", "table"),
                    "chart_title": final_result.get("chart_title", ""),
                    "x_col": final_result.get("x_col"),
                    "y_col": final_result.get("y_col"),
                    "raw_response": final_result.get("raw_response", ""),
                    "error": error or "",
                    "df_json": df.to_json() if df is not None else "",
                }

        st.session_state.messages.append(
            {"role": "assistant", "content": msg_data.get("explanation", ""), "data": msg_data}
        )

        # ── Index this Q&A turn so future queries can retrieve it ──────────
        st.session_state.rag.index_qa(st.session_state.messages[-2:])
        # ──────────────────────────────────────────────────────────────────

        st.rerun()

# ── Empty state ───────────────────────────────────────────────────────────────
if not st.session_state.messages and st.session_state.db_ready:
    st.markdown("""
    <div style='text-align:center;padding:60px 20px;color:#4b5563'>
        <div style='font-size:48px;margin-bottom:16px'>🛒</div>
        <div style='font-size:18px;font-weight:600;color:#9ca3af;margin-bottom:8px'>Ready to answer questions</div>
        <div style='font-size:14px'>Try: <em>"Top 10 products by reorder rate"</em> or pick an example from the sidebar</div>
    </div>
    """, unsafe_allow_html=True)
elif not st.session_state.db_ready:
    st.markdown("""
    <div style='text-align:center;padding:60px 20px;color:#4b5563'>
        <div style='font-size:48px;margin-bottom:16px'>⚡</div>
        <div style='font-size:18px;font-weight:600;color:#9ca3af;margin-bottom:8px'>Load your dataset to begin</div>
        <div style='font-size:14px'>Enter your Groq API key and data directory in the sidebar, then click <strong>Load Dataset</strong></div>
    </div>
    """, unsafe_allow_html=True)
