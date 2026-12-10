import chromadb
from sentence_transformers import SentenceTransformer


# 1. Load the embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")


# 2. Connect to the existing database
client = chromadb.PersistentClient(path="./chroma_db")


# 3. Access the existing collection
collection = client.get_collection(name="document_chunks")


# 4. Ask a question
question = "What machine learning algorithms were used in the system?"


# 5. Convert the question into an embedding
question_embedding = model.encode([question])


# 6. Search ChromaDB
results = collection.query(
    query_embeddings=question_embedding.tolist(),
    n_results=3,
    include=["documents", "distances"],
)


# 7. Display the retrieved results
for i, document in enumerate(results["documents"][0]):
    print(f"\nResult {i + 1}")

    print("Distance:", round(results["distances"][0][i], 4))

    print("Content:", document)
