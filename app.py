import hashlib
import io
import os
import tempfile
import uuid
from pathlib import Path

import chromadb
from pypdf import PdfReader
import streamlit as st

st.set_page_config(
    page_title="AI voice RAG assistant",
    page_icon=":material/mic:",
    layout="wide",
)

try:
    os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]
except Exception:
    pass

from src.generation import (
    MIN_SCORE,
    MODEL,
    SYSTEM,
    answer_question,
    build_context,
    client as groq_client,
    verify_citations,
)
from src.ingestion import chunk_text
from src.retrieval import model as embed_model


@st.cache_resource
def load_whisper_model():
    import whisper

    return whisper.load_model("base")


def get_session_chroma_client() -> chromadb.ClientAPI:
    if "upload_chroma_client" not in st.session_state:
        st.session_state["upload_chroma_client"] = chromadb.EphemeralClient()
    if "upload_session_id" not in st.session_state:
        st.session_state["upload_session_id"] = uuid.uuid4().hex[:12]
    return st.session_state["upload_chroma_client"]


def clear_uploaded_collection() -> None:
    col_name = st.session_state.pop("upload_collection_name", None)
    st.session_state.pop("upload_pdf_hash", None)
    st.session_state.pop("upload_chunk_count", None)
    st.session_state.pop("upload_pdf_name", None)
    if col_name and "upload_chroma_client" in st.session_state:
        try:
            st.session_state["upload_chroma_client"].delete_collection(col_name)
        except Exception:
            pass


def index_uploaded_pdf(pdf_name: str, pdf_bytes: bytes) -> tuple[str | None, int]:
    pdf_hash = hashlib.sha256(pdf_bytes).hexdigest() + ":" + pdf_name
    if (
        st.session_state.get("upload_pdf_hash") == pdf_hash
        and st.session_state.get("upload_collection_name")
    ):
        return (
            st.session_state["upload_collection_name"],
            st.session_state.get("upload_chunk_count", 0),
        )

    clear_uploaded_collection()
    chroma_client = get_session_chroma_client()
    reader = PdfReader(io.BytesIO(pdf_bytes))

    ids: list[str] = []
    docs: list[str] = []
    metas: list[dict] = []
    stem = Path(pdf_name).stem

    for page_no, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            continue
        chunks = chunk_text(text) or [text]
        for j, chunk in enumerate(chunks):
            cid = hashlib.md5(f"{pdf_name}-{page_no}-{j}".encode()).hexdigest()
            ids.append(cid)
            docs.append(chunk)
            metas.append({"title": stem, "page": page_no, "source": pdf_name})

    if not docs:
        return None, 0

    col_name = f"upload_{st.session_state['upload_session_id']}_{uuid.uuid4().hex[:6]}"
    collection = chroma_client.create_collection(
        col_name, metadata={"hnsw:space": "cosine"}
    )
    embeddings = embed_model.encode(docs, show_progress_bar=False).tolist()
    collection.add(ids=ids, documents=docs, embeddings=embeddings, metadatas=metas)

    st.session_state["upload_pdf_hash"] = pdf_hash
    st.session_state["upload_collection_name"] = col_name
    st.session_state["upload_chunk_count"] = len(docs)
    st.session_state["upload_pdf_name"] = pdf_name
    return col_name, len(docs)


def answer_from_collection(question: str, col_name: str, k: int) -> dict:
    chroma_client = get_session_chroma_client()
    collection = chroma_client.get_collection(col_name)
    count = collection.count()
    if count == 0:
        return {
            "answer": "I could not find this in the documents.",
            "citations_flagged": [],
            "chunks": [],
        }

    emb = embed_model.encode([question]).tolist()
    res = collection.query(query_embeddings=emb, n_results=min(k, count))
    chunks = [
        {"text": d, "title": m["title"], "page": m["page"], "score": round(1 - dist, 3)}
        for d, m, dist in zip(
            res["documents"][0], res["metadatas"][0], res["distances"][0]
        )
    ]

    if not chunks or chunks[0]["score"] < MIN_SCORE:
        return {
            "answer": "I could not find this in the documents.",
            "citations_flagged": [],
            "chunks": chunks,
        }

    prompt = f"Context:\n{build_context(chunks)}\n\nQuestion: {question}"
    r = groq_client.chat.completions.create(
        model=MODEL,
        temperature=0,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt},
        ],
    )
    answer = r.choices[0].message.content
    return {
        "answer": answer,
        "citations_flagged": verify_citations(answer, chunks),
        "chunks": chunks,
    }


st.title("AI voice RAG assistant", icon=":material/mic:")
st.caption(
    "Ask a question by voice or text. Answers come only from your documents, and every claim shows its source."
)

with st.sidebar:
    st.header("About", icon=":material/info:")
    st.write(f"Model: `{MODEL}`")
    k = st.slider("Passages to retrieve", 3, 10, 5)
    st.caption("Answers are checked against the retrieved passages.")
    sidebar_source = st.empty()

active_collection: str | None = None
voice_triggered = False

with st.container(border=True):
    question = st.text_input(
        "Ask a question about your documents",
        placeholder="Type your question here...",
        icon=":material/search:",
    )

    col_upload, col_voice = st.columns(2)
    with col_upload:
        with st.container(border=True, height="stretch"):
            uploaded = st.file_uploader(
                "Upload a document",
                type=["pdf"],
                help="Upload a PDF to query it in its own session collection",
            )
            if uploaded is not None:
                try:
                    with st.spinner("Indexing uploaded PDF..."):
                        active_collection, chunk_count = index_uploaded_pdf(
                            uploaded.name, uploaded.getvalue()
                        )
                    if active_collection:
                        st.success(
                            f"Indexed: {uploaded.name} ({chunk_count} chunks)",
                            icon=":material/check_circle:",
                        )
                    else:
                        st.warning(
                            "No extractable text found in this PDF.",
                            icon=":material/warning:",
                        )
                except Exception as e:
                    st.error(f"Could not process PDF: {e}", icon=":material/error:")
            else:
                clear_uploaded_collection()

    with col_voice:
        with st.container(border=True, height="stretch"):
            audio = st.audio_input("Ask by voice")
            if audio is not None:
                audio_bytes = audio.getvalue()
                audio_hash = hashlib.sha256(audio_bytes).hexdigest()
                if st.session_state.get("last_audio_hash") != audio_hash:
                    with st.spinner("Transcribing audio..."):
                        whisper_model = load_whisper_model()
                        tmp_path = None
                        try:
                            with tempfile.NamedTemporaryFile(
                                suffix=".wav", delete=False
                            ) as tmp:
                                tmp.write(audio_bytes)
                                tmp_path = tmp.name
                            result = whisper_model.transcribe(tmp_path)
                            transcript = (result.get("text") or "").strip()
                        finally:
                            if tmp_path and os.path.exists(tmp_path):
                                os.remove(tmp_path)
                    st.session_state["last_audio_hash"] = audio_hash
                    st.session_state["last_voice_question"] = transcript
                    voice_triggered = bool(transcript)
                question = st.session_state.get("last_voice_question", "")
                st.write("You asked:", question)
            else:
                st.session_state.pop("last_audio_hash", None)
                st.session_state.pop("last_voice_question", None)

    ask_clicked = st.button("Ask", type="primary", icon=":material/auto_awesome:")

if active_collection is not None:
    sidebar_source.caption(
        f"Active source: `{st.session_state['upload_pdf_name']}` "
        f"({st.session_state.get('upload_chunk_count', 0)} chunks)"
    )
else:
    sidebar_source.caption("Active source: fixed document corpus")

if (ask_clicked or voice_triggered) and question.strip():
    with st.spinner("Searching and answering..."):
        try:
            if active_collection is not None:
                out = answer_from_collection(question.strip(), active_collection, k=k)
            else:
                out = answer_question(question.strip(), k=k)
        except Exception as e:
            st.error(f"Something went wrong: {e}", icon=":material/error:")
            st.stop()

    with st.container(border=True):
        st.subheader("Answer", icon=":material/auto_awesome:")
        st.write(out["answer"])

    if out["citations_flagged"]:
        st.warning(
            "These citations were not found in the retrieved passages: "
            + ", ".join(out["citations_flagged"]),
            icon=":material/warning:",
            title="Unverified citations",
        )

    st.subheader("Sources", icon=":material/menu_book:")
    for c in out["chunks"]:
        with st.expander(
            f"{c['title']} - page {c['page']} (score {c['score']})",
            icon=":material/description:",
        ):
            st.write(c["text"])
