
from pathlib import Path
import re
import chromadb
from chromadb.utils import embedding_functions

# Folders
chunks_folder = Path("data/chunks")
database_folder = Path("data/chroma_db")

database_folder.mkdir(parents=True, exist_ok=True)

print("Loading embedding model...")

embedding_function = (
    embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )
)

client = chromadb.PersistentClient(
    path=str(database_folder)
)

collection_name = "disaster_knowledge"

# Rebuild the collection to remove old metadata
existing = [
    c.name for c in client.list_collections()
]

if collection_name in existing:
    client.delete_collection(name=collection_name)

collection = client.create_collection(
    name=collection_name,
    embedding_function=embedding_function,
    metadata={"hnsw:space": "cosine"}
)

chunk_files = sorted(chunks_folder.glob("*.txt"))

print("Total chunks found:", len(chunk_files))

batch_size = 100

for start in range(0, len(chunk_files), batch_size):
    batch_files = chunk_files[start:start + batch_size]

    documents = []
    ids = []
    metadatas = []

    for file_path in batch_files:
        text = file_path.read_text(encoding="utf-8")

        # Extract original PDF page and chunk numbers
        match = re.search(
            r"_page_(\d+)_chunk_(\d+)\.txt$",
            file_path.name
        )

        if not match:
            raise ValueError(
                f"Invalid chunk filename: {file_path.name}"
            )

        page_number = int(match.group(1))
        chunk_number = int(match.group(2))

        source = file_path.name.split("_page_")[0]

        documents.append(text)
        ids.append(file_path.stem)

        metadatas.append({
            "source": source,
            "page": page_number,
            "chunk_number": chunk_number,
            "chunk_file": file_path.name
        })

    collection.upsert(
        ids=ids,
        documents=documents,
        metadatas=metadatas
    )

    print(
        f"Stored {min(start + batch_size, len(chunk_files))}"
        f" / {len(chunk_files)} chunks"
    )

print("\nPage-aware embedding and storage completed!")
print("Total documents:", collection.count())
print("Database location:", database_folder)
