import chromadb
from sentence_transformers import SentenceTransformer
from extract_text import extract_text_from_pdf, chunk_text


# 1. Load the embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")


# 2. Extract text from the PDF
pdf_path = "documents/sample.pdf"

text = extract_text_from_pdf(pdf_path)


# 3. Divide the text into chunks
chunks = chunk_text(text)


# 4. Generate embeddings
embeddings = model.encode(chunks)


# 5. Connect to ChromaDB
client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_or_create_collection(name="document_chunks")


# 6. Store chunks and embeddings
collection.add(
    ids=[str(i) for i in range(len(chunks))],
    documents=chunks,
    embeddings=embeddings.tolist(),
)


# 7. Display storage information
print("Documents stored successfully!")

print("Total chunks:", len(chunks))

print("Stored documents:", collection.count())
