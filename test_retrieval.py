
import chromadb
from chromadb.utils import embedding_functions

embedding_function = (
    embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )
)

client = chromadb.PersistentClient(
    path="data/chroma_db"
)

collection = client.get_collection(
    name="disaster_knowledge",
    embedding_function=embedding_function
)

questions = [
    "What caused the 2024 Thame Valley GLOF?",
    "What were the major impacts of the 2015 Nepal earthquake?",
    "What causes landslides in Nepal?",
    "What are the major flood risks in Nepal?",
    "Who won the FIFA World Cup in 2022?"
]

for question in questions:

    results = collection.query(
        query_texts=[question],
        n_results=5,
        include=["metadatas", "distances"]
    )

    print("\nQUESTION:", question)

    for i, metadata in enumerate(results["metadatas"][0]):
        print(
            f"Result {i+1}: "
            f"Distance={results['distances'][0][i]:.4f}, "
            f"Source={metadata['source']}, "
            f"Page={metadata['page']}"
        )
