import sys

import chromadb
from sentence_transformers import SentenceTransformer

DB_DIR = "data/processed/chroma"
model = SentenceTransformer("all-MiniLM-L6-v2")
collection = chromadb.PersistentClient(path=DB_DIR).get_collection("docs")


def retrieve(question: str, k: int = 5) -> list[dict]:
    emb = model.encode([question]).tolist()
    res = collection.query(query_embeddings=emb, n_results=k)
    return [
        {"text": d, "title": m["title"], "page": m["page"], "score": round(1 - dist, 3)}
        for d, m, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
    ]


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "What is this document about?"
    for r in retrieve(q):
        print(f"[{r['title']} p.{r['page']}] score={r['score']}")
        print(r["text"][:300], "\n")