import os
import re
import chromadb
from dotenv import load_dotenv
from google import genai
from sentence_transformers import SentenceTransformer


def extract_page_numbers(text):
    # Find all page numbers in the text
    page_numbers = re.findall(r"--- Page (\d+) ---", text)

    # Convert page numbers from strings to integers
    page_numbers = [int(page) for page in page_numbers]

    # Remove duplicate page numbers
    page_numbers = sorted(set(page_numbers))

    return page_numbers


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

    # Extract documents and distances
    retrieved_documents = results["documents"][0]
    distances = results["distances"][0]

    distance_threshold = 1.3

    filtered_documents = []
    source_pages = set()

    # Filter chunks and extract their page numbers
    for i, (document, distance) in enumerate(zip(retrieved_documents, distances)):
        print(f"Chunk {i + 1} distance: {distance:.4f}")

        if distance <= distance_threshold:
            filtered_documents.append(document)

            pages = extract_page_numbers(document)

            source_pages.update(pages)

    # Check whether relevant information was retrieved
    if not filtered_documents:
        return None, []

    # Combine the retrieved documents
    context = "\n\n".join(filtered_documents)

    return context, sorted(source_pages)


def generate_answer(question):

    # Retrieve relevant information from the PDF
    context = retrieve_context(question)
    if context is None:
        return "I could not find sufficiently relevant information in the document to answer this question."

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
    question = "What is the capital city of Japan?"

    answer = generate_answer(question)

    print("\nQuestion:")
    print(question)

    print("\nGenerated Answer:")
    print(answer)

if __name__ == "__main__":
    sample_text = """
    This is some document text.
    --- Page 22 ---
    More document content.
    --- Page 23 ---
    Additional content.
    """

    print(extract_page_numbers(sample_text))
