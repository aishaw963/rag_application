import hashlib
from pathlib import Path

import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

RAW_DIR = Path("data")
DB_DIR = "data/processed/chroma"
CHUNK_WORDS = 350
OVERLAP_WORDS = 50
MODEL_NAME = "all-MiniLM-L6-v2"


def chunk_text(text: str) -> list[str]:
    words = text.split()
    step = CHUNK_WORDS - OVERLAP_WORDS
    chunks = []
    for start in range(0, len(words), step):
        piece = words[start:start + CHUNK_WORDS]
        if len(piece) >= 40:
            chunks.append(" ".join(piece))
    return chunks


def load_pdf(path: Path) -> list[tuple[int, str]]:
    reader = PdfReader(str(path))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append((i, text))
    return pages


def build_index() -> None:
    pdfs = sorted(RAW_DIR.glob("*.pdf"))
    if not pdfs:
        print("No PDFs found in data")
        return

    client = chromadb.PersistentClient(path=DB_DIR)
    try:
        client.delete_collection("docs")
    except Exception:
        pass
    collection = client.create_collection("docs", metadata={"hnsw:space": "cosine"})
    model = SentenceTransformer(MODEL_NAME)

    total_pages, total_chunks, failed = 0, 0, []
    for pdf in pdfs:
        try:
            pages = load_pdf(pdf)
        except Exception as e:
            failed.append((pdf.name, str(e)))
            continue
        if not pages:
            failed.append((pdf.name, "no extractable text"))
            continue

        ids, docs, metas = [], [], []
        for page_no, text in pages:
            total_pages += 1
            for j, chunk in enumerate(chunk_text(text)):
                cid = hashlib.md5(f"{pdf.name}-{page_no}-{j}".encode()).hexdigest()
                ids.append(cid)
                docs.append(chunk)
                metas.append({"title": pdf.stem, "page": page_no, "source": pdf.name})

        if docs:
            embeddings = model.encode(docs, show_progress_bar=False).tolist()
            collection.add(ids=ids, documents=docs, embeddings=embeddings, metadatas=metas)
            total_chunks += len(docs)
        print(f"Indexed {pdf.name}: {len(docs)} chunks")

    avg_len = 0
    if total_chunks:
        sample = collection.get(limit=min(total_chunks, 500))["documents"]
        avg_len = sum(len(d.split()) for d in sample) / len(sample)

    print("\n--- Data quality report ---")
    print("PDFs found:", len(pdfs))
    print("Pages with text:", total_pages)
    print("Chunks created:", total_chunks)
    print("Avg chunk length (words):", round(avg_len))
    print("Failed files:", failed if failed else "none")


if __name__ == "__main__":
    build_index()