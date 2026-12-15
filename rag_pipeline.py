import os
import chromadb

from dotenv import load_dotenv
from google import genai
from sentence_transformers import SentenceTransformer


# 1. Load the embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")


# 2. Connect to ChromaDB
client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_collection(name="document_chunks")


# 3. Create the retrieval function
def retrieve_context(question, top_k=3):

    # Convert the question into an embedding
    question_embedding = model.encode([question])

    # Retrieve relevant chunks from ChromaDB
    results = collection.query(
        query_embeddings=question_embedding.tolist(),
        n_results=top_k,
        include=["documents", "distances"],
    )

    # Extract the retrieved documents
    retrieved_documents = results["documents"][0]

    # Combine the documents into one context
    context = "\n\n".join(retrieved_documents)

    return context


def generate_answer(question):

    # Retrieve relevant information from the PDF
    context = retrieve_context(question)

    # Create the prompt
    prompt = f"""
    You are a document question-answering assistant.

    Answer the user's question using only the information
    provided in the document context below.

    If the answer cannot be found in the context,
    clearly say that the document does not provide
    enough information.

    Do not invent facts or introduce unsupported information.

    DOCUMENT CONTEXT:
    {context}

    USER QUESTION:
    {question}

    ANSWER:
    """

    # Send the prompt to Gemini
    response = gemini_client.models.generate_content(
        model="gemini-3.5-flash-lite", contents=prompt
    )

    return response.text


# Load environment variables
load_dotenv()

# Retrieve API key
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY was not found")

# Create Gemini client
gemini_client = genai.Client(api_key=api_key)


# 4. Test the retrieval function
if __name__ == "__main__":
    question = "What machine learning algorithms were used in the system?"

    answer = generate_answer(question)

    print("\nQuestion:")
    print(question)

    print("\nGenerated Answer:")
    print(answer)
