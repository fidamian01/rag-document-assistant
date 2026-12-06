from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Load the embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Our sentences
sentences = [
    "What causes malaria?",
    "What are the reasons people get malaria?",
    "How do I bake a chocolate cake?",
]

# Generate embeddings
embeddings = model.encode(sentences)

# Compare the first sentence with the others
similarities = cosine_similarity([embeddings[0]], embeddings[1:])

# Display similarity scores
for sentence, score in zip(sentences[1:], similarities[0]):
    print("\nSentence:", sentence)
    print("Similarity score:", round(float(score), 4))
