import streamlit as st

st.set_page_config(page_title="AI Voice RAG Assistant", page_icon="🎙️", layout="wide")

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 50%, #312e81 100%);
    color: #e2e8f0;
}
h1 {
    text-align: center;
    font-weight: 800;
    background: linear-gradient(90deg, #38bdf8, #a78bfa, #f472b6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
section[data-testid="stSidebar"] {
    background: rgba(15, 23, 42, 0.85);
    backdrop-filter: blur(10px);
}
.stButton > button {
    background: linear-gradient(90deg, #6366f1, #8b5cf6);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 0.6rem 1.4rem;
    font-weight: 600;
    transition: all 0.25s ease;
}
.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 20px rgba(99, 102, 241, 0.45);
}
.stTextInput input, .stTextArea textarea {
    background: rgba(255, 255, 255, 0.07);
    color: #f1f5f9;
    border: 1px solid rgba(255, 255, 255, 0.15);
    border-radius: 12px;
}
[data-testid="stChatMessage"] {
    background: rgba(255, 255, 255, 0.06);
    border: 1px solid rgba(255, 255, 255, 0.1);
    border-radius: 16px;
    padding: 1rem;
    margin-bottom: 0.8rem;
}
#MainMenu, footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

st.title("🎙️ AI Voice RAG Assistant")
st.caption("Ask a question by voice or text and get answers from your documents.")

import os
import streamlit as st

try:
    os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]
except Exception:
    pass

from src.generation import MODEL, answer_question


st.set_page_config(page_title="Document Q&A", page_icon="📄", layout="wide")
# import streamlit as st

# from src.generation import MODEL, answer_question

# st.set_page_config(page_title="Document Q&A", page_icon="📄", layout="wide")
st.title("📄 Document Q&A with Citations")
st.caption("Answers come only from your documents. Every claim shows its source.")

with st.sidebar:
    st.header("About")
    st.write(f"Model: `{MODEL}`")
    k = st.slider("Passages to retrieve", 3, 10, 5)
    st.write("Answers are checked against the retrieved passages.")

question = st.text_input("Ask a question about your documents")

uploaded = st.file_uploader(
    "📄 Upload a document",
    type=["pdf"],
    help="Upload a PDF and ask questions about it",
)

if uploaded is not None:
    st.success(f"Loaded: {uploaded.name}")


audio = st.audio_input("🎤 Ask by voice")

if audio is not None:
    import whisper
    model = whisper.load_model("base")
    with open("temp_question.wav", "wb") as f:
        f.write(audio.getbuffer())
    result = model.transcribe("temp_question.wav")
    question = result["text"]
    st.write("You asked:", question)

if st.button("Ask") and question.strip():
    with st.spinner("Searching and answering..."):
        try:
            out = answer_question(question.strip(), k=k)
        except Exception as e:
            st.error(f"Something went wrong: {e}")
            st.stop()

    st.subheader("Answer")
    st.write(out["answer"])

    if out["citations_flagged"]:
        st.warning(
            "These citations were not found in the retrieved passages: "
            + ", ".join(out["citations_flagged"])
        )

    st.subheader("Sources")
    for c in out["chunks"]:
        with st.expander(f"{c['title']} - page {c['page']} (score {c['score']})"):
            st.write(c["text"])
            