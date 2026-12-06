from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from extract_text import extract_text_from_pdf, chunk_text

# Load the embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Extract and divide the PDF
pdf_path = "documents/sample.pdf"

text = extract_text_from_pdf(pdf_path)

chunks = chunk_text(text)

# Generate embeddings for all document chunks
chunk_embeddings = model.encode(chunks)


# Create a search function


def retrieve_chunks(question, top_k=3):

    question_embedding = model.encode([question])

    similarities = cosine_similarity(question_embedding, chunk_embeddings)[0]

    top_indices = similarities.argsort()[::-1][:top_k]

    results = []

    for index in top_indices:
        results.append(
            {"content": chunks[index], "similarity": float(similarities[index])}
        )

    return results


# Test the retrieval system

question = "How does the system protect user passwords?"

results = retrieve_chunks(question)

for rank, result in enumerate(results, start=1):
    print(f"\nResult {rank}")
    print("Similarity:", round(result["similarity"], 4))
    print("Content:", result["content"])
