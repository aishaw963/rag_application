import os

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

from src.generation import MODEL, answer_question

st.title("AI voice RAG assistant", icon=":material/mic:")
st.caption(
    "Ask a question by voice or text. Answers come only from your documents, and every claim shows its source."
)

with st.sidebar:
    st.header("About", icon=":material/info:")
    st.write(f"Model: `{MODEL}`")
    k = st.slider("Passages to retrieve", 3, 10, 5)
    st.caption("Answers are checked against the retrieved passages.")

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
                help="Upload a PDF and ask questions about it",
            )
            if uploaded is not None:
                st.success(f"Loaded: {uploaded.name}", icon=":material/check_circle:")

    with col_voice:
        with st.container(border=True, height="stretch"):
            audio = st.audio_input("Ask by voice")
            if audio is not None:
                import whisper

                model = whisper.load_model("base")
                with open("temp_question.wav", "wb") as f:
                    f.write(audio.getbuffer())
                result = model.transcribe("temp_question.wav")
                question = result["text"]
                st.write("You asked:", question)

    ask_clicked = st.button("Ask", type="primary", icon=":material/auto_awesome:")

if ask_clicked and question.strip():
    with st.spinner("Searching and answering..."):
        try:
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
