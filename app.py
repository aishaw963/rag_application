import csv
from datetime import datetime, timezone
import hashlib
import io
import os
import tempfile
import uuid
from pathlib import Path

import chromadb
import pandas as pd
from pypdf import PdfReader
import streamlit as st

st.set_page_config(
    page_title="Pakistan Tax & Rules Assistant",
    page_icon=":material/gavel:",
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

DATA_DIR = Path("data")
EVAL_FILE = DATA_DIR / "eval" / "eval_final.csv"
FEEDBACK_FILE = DATA_DIR / "feedback.csv"
ABSTENTION_TEXT = "i could not find this in the documents"

EXAMPLE_QUESTIONS = [
    "What is the rate of tax deducted at source on profit on debt from securities issued by the Federal Government?",
    "Is income from the sale of trees exempt from tax for a grower in Pakistan?",
    "If my spouse declares alienage, will I lose my Pakistani citizenship?",
    "What happens if I don't use my indicators during the practical driving test?",
]

# Subtle spacing and card-style polish on top of .streamlit/config.toml theme tokens
st.html(
    """
    <style>
    .st-key-header_card {
        padding-bottom: 0.25rem;
    }
    .app-footer {
        margin-top: 1.5rem;
        padding-top: 0.75rem;
        border-top: 1px solid rgba(128, 128, 128, 0.2);
        font-size: 0.8rem;
        opacity: 0.75;
        text-align: center;
    }
    .st-key-eval_card [data-testid="stMetric"] {
        padding: 0.55rem 0.75rem;
        border-radius: 8px;
        border: 1px solid rgba(128, 128, 128, 0.22);
    }
    </style>
    """
)


@st.cache_resource
def load_whisper_model():
    import whisper

    return whisper.load_model("base")


def list_corpus_documents() -> list[str]:
    if not DATA_DIR.exists():
        return []
    return sorted(p.name for p in DATA_DIR.glob("*.pdf"))


def load_eval_summary() -> dict | None:
    if not EVAL_FILE.exists():
        return None
    try:
        df = pd.read_csv(EVAL_FILE)
        total = len(df)
        if total == 0:
            return None
        hit_count = int(
            (df["retrieval_hit"].astype(str).str.strip().str.lower() == "yes").sum()
        )
        acc_count = int(
            (df["answer_correct"].astype(str).str.strip().str.lower() == "yes").sum()
        )
        return {
            "total": total,
            "hits": hit_count,
            "hit_rate": (hit_count * 100) / total,
            "correct": acc_count,
            "accuracy": (acc_count * 100) / total,
        }
    except Exception:
        return None


def log_feedback(msg_id: str) -> None:
    raw = st.session_state.get(f"feedback_{msg_id}")
    if raw is None:
        return
    rating = "up" if raw == 1 else "down"
    msg = next(
        (m for m in st.session_state.get("messages", []) if m.get("id") == msg_id),
        None,
    )
    if msg is None:
        return
    FEEDBACK_FILE.parent.mkdir(parents=True, exist_ok=True)
    write_header = not FEEDBACK_FILE.exists()
    with FEEDBACK_FILE.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(
                ["timestamp", "message_id", "question", "answer", "rating", "source_mode"]
            )
        writer.writerow(
            [
                datetime.now(timezone.utc).isoformat(),
                msg_id,
                msg.get("question", ""),
                msg.get("content", ""),
                rating,
                msg.get("source_mode", "fixed_corpus"),
            ]
        )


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


def render_assistant_message(msg: dict) -> None:
    if msg.get("abstained"):
        st.info(
            "I could not find this in the documents. Try rephrasing with more specific "
            "keywords, section numbers, or upload a relevant PDF in the sidebar.",
            icon=":material/search_off:",
        )
    else:
        st.markdown(msg["content"])

    if msg.get("citations_flagged"):
        st.warning(
            "These citations were not found in the retrieved passages: "
            + ", ".join(msg["citations_flagged"]),
            icon=":material/warning:",
            title="Unverified citations",
        )

    chunks = msg.get("chunks") or []
    if chunks:
        st.markdown("**Sources**")
        for c in chunks:
            with st.expander(
                f"{c['title']} — page {c['page']} (score {c['score']})",
                icon=":material/description:",
            ):
                st.write(c["text"])

    st.feedback(
        "thumbs",
        key=f"feedback_{msg['id']}",
        on_change=log_feedback,
        args=(msg["id"],),
    )


if "messages" not in st.session_state:
    st.session_state.messages = []

active_collection: str | None = None
voice_prompt: str | None = None

with st.sidebar:
    st.header("Assistant controls", icon=":material/tune:")

    with st.container(border=True):
        st.markdown("**:material/info: How it works**")
        st.caption(
            "Retrieves the top matching passages from official documents using "
            "ChromaDB and `all-MiniLM-L6-v2` embeddings, then generates a cited "
            "answer with `openai/gpt-oss-20b`. Abstains when confidence is too low."
        )

    with st.container(border=True):
        uploaded = st.file_uploader(
            ":material/upload_file: Upload a PDF (optional)",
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

    with st.container(border=True):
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
                if transcript:
                    voice_prompt = transcript
            if st.session_state.get("last_voice_question"):
                st.caption(f"Transcript: {st.session_state['last_voice_question']}")
        else:
            st.session_state.pop("last_audio_hash", None)
            st.session_state.pop("last_voice_question", None)

    k = st.slider("Passages to retrieve", 3, 10, 5)

    with st.expander("Source documents", icon=":material/library_books:"):
        corpus_docs = list_corpus_documents()
        if corpus_docs:
            for name in corpus_docs:
                st.caption(f"• {name}")
        else:
            st.caption("No PDFs found in `data/`.")

    if st.button("Clear chat", icon=":material/delete:", width="stretch"):
        st.session_state.messages = []
        st.rerun()

    with st.container(border=True, key="eval_card"):
        st.markdown("**:material/analytics: Evaluation**")
        eval_summary = load_eval_summary()
        if eval_summary is not None:
            st.metric(
                "Retrieval hit rate",
                f"{eval_summary['hit_rate']:.1f}%",
                delta=f"{eval_summary['hits']}/{eval_summary['total']} hits",
                delta_color="off",
                width="stretch",
            )
            st.metric(
                "Answer accuracy",
                f"{eval_summary['accuracy']:.1f}%",
                delta=f"{eval_summary['correct']}/{eval_summary['total']} correct",
                delta_color="off",
                width="stretch",
            )
            st.metric(
                "Questions evaluated",
                str(eval_summary["total"]),
                width="stretch",
            )
            st.caption(f"k=5 · {eval_summary['total']} questions")
        else:
            st.caption("No evaluation results found (`data/eval/eval_final.csv`).")

# Header
with st.container(border=True, key="header_card"):
    h_left, h_right = st.columns([4, 1], vertical_alignment="center")
    with h_left:
        st.title("Pakistan Tax & Rules Assistant", icon=":material/gavel:")
        st.caption(
            "Ask questions across official tax, citizenship, passport, and driving documents with page-level citations."
        )
    with h_right:
        if active_collection is not None:
            st.badge(
                f"PDF: {st.session_state['upload_pdf_name']}",
                icon=":material/description:",
                color="violet",
            )
        else:
            st.badge(
                "Fixed corpus",
                icon=":material/library_books:",
                color="blue",
            )

# Past chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "user":
            st.markdown(msg["content"])
        else:
            render_assistant_message(msg)

# Empty-state example buttons
clicked_example: str | None = None
if not st.session_state.messages:
    with st.container(border=True):
        st.markdown("**:material/lightbulb: Try an example question**")
        col1, col2 = st.columns(2)
        for i, q in enumerate(EXAMPLE_QUESTIONS):
            target = col1 if i % 2 == 0 else col2
            with target:
                if st.button(q, key=f"example_{i}", width="stretch"):
                    clicked_example = q

# Chat input
typed_prompt = st.chat_input(
    "Ask a question about Pakistan tax, citizenship, passports, or driving rules..."
)
prompt = typed_prompt or voice_prompt or clicked_example

if prompt and prompt.strip():
    clean_prompt = prompt.strip()
    source_mode = (
        f"uploaded:{st.session_state['upload_pdf_name']}"
        if active_collection is not None
        else "fixed_corpus"
    )
    st.session_state.messages.append(
        {"id": uuid.uuid4().hex, "role": "user", "content": clean_prompt}
    )

    with st.chat_message("user"):
        st.markdown(clean_prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents..."):
            try:
                if active_collection is not None:
                    out = answer_from_collection(clean_prompt, active_collection, k=k)
                else:
                    out = answer_question(clean_prompt, k=k)
            except Exception as e:
                st.error(f"Something went wrong: {e}", icon=":material/error:")
                st.stop()

        answer_text = (out.get("answer") or "").strip()
        is_abstained = ABSTENTION_TEXT in answer_text.lower()
        assistant_msg = {
            "id": uuid.uuid4().hex,
            "role": "assistant",
            "question": clean_prompt,
            "content": answer_text,
            "chunks": out.get("chunks") or [],
            "citations_flagged": out.get("citations_flagged") or [],
            "abstained": is_abstained,
            "source_mode": source_mode,
        }
        st.session_state.messages.append(assistant_msg)
    st.rerun()

# Footer disclaimer
st.html(
    '<div class="app-footer">'
    "Answers are generated from official documents and are not professional tax or legal advice. "
    "Verify with FBR or a qualified advisor."
    "</div>"
)
