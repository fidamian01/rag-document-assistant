import chromadb

# Create a persistent ChromaDB client
client = chromadb.PersistentClient(path="./chroma_db")

# Create a collection
collection = client.get_or_create_collection(name="document_chunks")

# Display collection information
print("ChromaDB database created successfully!")

print("Collection name:", collection.name)

print("Number of stored documents:", collection.count())
