from sentence_transformers import SentenceTransformer

# Load a pre-trained embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Three sentences
sentences = [
    "What causes malaria?",
    "What are the symptoms of malaria?",
    "How do I bake a chocolate cake?",
]

# Convert sentences into numerical vectors
embeddings = model.encode(sentences)

# Display the results
for sentence, embedding in zip(sentences, embeddings):
    print("\nSentence:", sentence)

    print("Embedding:", embedding)

    print("Number of dimensions:", len(embedding))
