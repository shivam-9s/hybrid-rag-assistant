from html import escape
from presentation import format_answer
import hashlib
import os
from io import BytesIO
from pathlib import Path

import streamlit as st

from rag_chain import answer
from retriever import Search, read_pdf

st.set_page_config(page_title="Hybrid RAG · PDF Assistant", page_icon="📚", layout="wide")
st.markdown("<style>" + Path(__file__).with_name("style.css").read_text() + "</style>",
            unsafe_allow_html=True)


@st.cache_resource
def encoder():
    from fastembed import TextEmbedding
    return TextEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2", threads=2)


@st.cache_data
def example():
    from reportlab.pdfgen.canvas import Canvas
    buffer = BytesIO()
    pdf = Canvas(buffer)
    for title, line in [
        ("Campus garden | Pilot", "The pilot starts on 12 August. Volunteers will plant 80 trees."),
        ("Campus garden | Budget", "The approved budget is INR 24,000 for saplings and equipment."),
    ]:
        pdf.drawString(50, 750, title)
        pdf.drawString(50, 700, line)
        pdf.showPage()
    pdf.save()
    return buffer.getvalue()


def show(turn, latest):
    question, reply, sources = turn
    pages = {page for page, _ in sources}
    motion = " reveal" if latest else ""
    body = format_answer(reply, pages)
    st.html(f"""
    <div class="exchange{motion}">
      <div class="ask"><b>YOU</b><span>{escape(question)}</span></div>
      <div class="result">
        <div class="byline"><span>✦ &nbsp; PDF ASSISTANT</span>
        <small>{len(sources)} passages retrieved</small></div>
        <div class="prose">{body}</div>
      </div>
    </div>""")
    if sources:
        with st.expander("View source passages", expanded="Source search ·" in reply):
            for page, excerpt in sources:
                st.html(f'<div class="excerpt"><b>PAGE {page}</b>{escape(excerpt)}</div>')


state = st.session_state
compact = " compact" if state.get("history") else ""
st.html(f"""
<div class="sky" aria-hidden="true"></div>
<div class="cover{compact}"><small>✦ &nbsp; HYBRID RAG &nbsp; / &nbsp; PDF ASSISTANT</small>
<h1>Ask your PDF.<br><em>Check the source.</em></h1>
<p>Find answers across your document and read the exact passages behind them.</p>
<div class="art" aria-hidden="true"><i></i><u></u><s></s></div></div>
""")

upload = st.file_uploader("Choose a searchable PDF", type=["pdf"])
if upload is not None:
    state.demo = False
elif st.button("Try a sample PDF", disabled=state.get("demo", False)):
    state.demo = True
demo = state.get("demo", False)
data = upload.getvalue() if upload is not None else example() if demo else None
identity = hashlib.sha256(data).hexdigest() if data is not None else None
if identity != state.get("identity"):
    state.identity = identity
    state.pop("search", None)
    state.history = []

st.caption("Up to 150 pages · When you ask a question, Groq receives your question and selected excerpts.")
if data is None:
    with st.expander("How does search work?"):
        st.write("Keyword search finds exact terms. Semantic search finds related ideas. "
                 "Their combined rankings select up to four passages per question. "
                 "Changing the PDF clears this chat.")
    st.stop()

if demo:
    st.download_button("Download sample PDF", data, "garden.pdf", "application/pdf")
if "search" not in state:
    if not demo and not st.button("Process PDF", type="primary"):
        st.stop()
    with st.spinner("Reading pages and building your search index…"):
        try:
            chunks = read_pdf(data)
        except ValueError as error:
            st.error(str(error))
            st.stop()
        except Exception:
            st.error("Could not open this PDF. Try an unlocked, valid copy.")
            st.stop()
        search = Search(chunks)
        try:
            search.add_vectors(encoder())
        except Exception:
            pass  # Keep keyword search available during model download outages.
        state.search = search
    st.rerun()

search = state.search
mode = "Hybrid search" if search.index is not None else "Keyword search · semantic model unavailable"
st.html(f'<div class="status"><i></i>{mode} <span>{len(search.chunks)} passages indexed</span></div>')
if state.history:
    left, right = st.columns(2)
    if left.button("Clear chat", icon=":material/restart_alt:", use_container_width=True):
        state.history = []
        st.rerun()
    transcript = "\n\n".join(f"Q: {q}\nA: {a}\n" + "\n".join(
        f"Page {p}: {t}" for p, t in refs) for q, a, refs in state.history)
    right.download_button("Export chat", transcript, "chat.txt", "text/plain", icon=":material/download:", use_container_width=True)
for index, turn in enumerate(state.history):
    show(turn, index == len(state.history) - 1)

prompt = None
if not state.history:
    suggestions = (["What is the approved budget?", "When does the pilot start?"] if demo else
                   ["What are the main points?", "Which dates are mentioned?"])
    for col, label in zip(st.columns(2), suggestions):
        if col.button(label, use_container_width=True):
            prompt = label
question = st.chat_input("Ask about this PDF…", max_chars=1200) or prompt
if question and question.strip():
    with st.spinner("Checking the source passages…"):
        try:
            sources = search.find(question)
        except Exception:
            search.index = None
            sources = search.find(question)
        key = os.getenv("GROQ_API_KEY")
        if not key:
            try:
                key = st.secrets.get("GROQ_API_KEY")
            except FileNotFoundError:
                key = None
        state.history.append((question, answer(question, sources, key), sources))
    st.rerun()
