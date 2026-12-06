from sentence_transformers import SentenceTransformer
from extract_text import extract_text_from_pdf, chunk_text

# Load the embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Extract text from the PDF
pdf_path = "documents/sample.pdf"

text = extract_text_from_pdf(pdf_path)

# Divide extracted text into chunks
chunks = chunk_text(text)

# Generate embeddings for each chunk
embeddings = model.encode(chunks)

# Display the results
print("Total chunks:", len(chunks))

print("Embeddings shape:", embeddings.shape)

print("First chunk embedding dimensions:", len(embeddings[0]))
