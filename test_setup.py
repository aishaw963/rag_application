import chromadb
from sentence_transformers import SentenceTransformer

print("Chroma version:", chromadb.__version__)
model = SentenceTransformer("all-MiniLM-L6-v2")
print("Embedding dimension:", model.get_sentence_embedding_dimension())