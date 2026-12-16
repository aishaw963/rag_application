import os
import re
import sys

from dotenv import load_dotenv
from groq import Groq

from src.retrieval import retrieve

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))
MODEL = "openai/gpt-oss-20b"
MIN_SCORE = 0.25

SYSTEM = (
    "You answer questions using ONLY the provided context. "
    "Cite every fact like [Title, p.PAGE]. "
    "If the context does not contain the answer, reply exactly: "
    "I could not find this in the documents."
)


def build_context(chunks: list[dict]) -> str:
    return "\n\n".join(
        f"[{c['title']}, p.{c['page']}]\n{c['text']}" for c in chunks
    )


def verify_citations(answer: str, chunks: list[dict]) -> list[str]:
    valid = {(c["title"], str(c["page"])) for c in chunks}
    bad = []
    for title, page in re.findall(r"\[([^\]]+?),\s*p\.(\d+)\]", answer):
        if (title.strip(), page) not in valid:
            bad.append(f"{title}, p.{page}")
    return bad


def answer_question(question: str, k: int = 5) -> dict:
    chunks = retrieve(question, k)
    if not chunks or chunks[0]["score"] < MIN_SCORE:
        return {
            "answer": "I could not find this in the documents.",
            "citations_flagged": [],
            "chunks": chunks,
        }
    prompt = f"Context:\n{build_context(chunks)}\n\nQuestion: {question}"
    r = client.chat.completions.create(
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


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "What is this document about?"
    out = answer_question(q)
    print(out["answer"])
    if out["citations_flagged"]:
        print("\nWARNING, unsupported citations:", out["citations_flagged"])