"""Build the vector database from files in data/raw/ (PDF, TXT, MD).
Run:  python -m src.ingest
"""
import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

from . import config


def read_file(path):
    """Yield (page_number, text) pairs."""
    if path.suffix.lower() == ".pdf":
        for i, page in enumerate(PdfReader(str(path)).pages, start=1):
            yield i, page.extract_text() or ""
    else:
        yield 1, path.read_text(encoding="utf-8", errors="ignore")


def chunk(text, size=config.CHUNK_WORDS, overlap=config.CHUNK_OVERLAP):
    words = text.split()
    step = size - overlap
    for start in range(0, len(words), step):
        piece = " ".join(words[start:start + size])
        if len(piece.split()) > 30:  # skip tiny fragments
            yield piece


def tag_hazard(text):
    low = text.lower()
    hits = [h for h, kws in config.HAZARD_KEYWORDS.items() if any(k in low for k in kws)]
    return ",".join(hits) or "general"


def main():
    files = [p for p in config.RAW_DIR.rglob("*") if p.suffix.lower() in {".pdf", ".txt", ".md"}]
    if not files:
        print(f"No documents found in {config.RAW_DIR}. Add files first (see docs/sources.md).")
        return

    model = SentenceTransformer(config.EMBED_MODEL)
    client = chromadb.PersistentClient(path=str(config.DB_DIR))
    try:
        client.delete_collection(config.COLLECTION)
    except Exception:
        pass
    col = client.create_collection(config.COLLECTION, metadata={"hnsw:space": "cosine"})

    ids, docs, metas = [], [], []
    for path in files:
        for page, text in read_file(path):
            for j, piece in enumerate(chunk(text)):
                ids.append(f"{path.stem}-p{page}-c{j}")
                docs.append(piece)
                metas.append({"source": path.name, "page": page, "hazard": tag_hazard(piece)})
        print("Processed", path.name)

    for i in range(0, len(docs), 128):
        batch = docs[i:i + 128]
        embs = model.encode(batch, normalize_embeddings=True).tolist()
        col.add(ids=ids[i:i + 128], documents=batch, embeddings=embs, metadatas=metas[i:i + 128])
    print(f"Indexed {len(docs)} chunks from {len(files)} files.")


if __name__ == "__main__":
    main()
