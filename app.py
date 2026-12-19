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