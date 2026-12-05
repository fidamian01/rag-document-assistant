import pymupdf


def extract_text_from_pdf(pdf_path):

    # Open the PDF document
    document = pymupdf.open(pdf_path)

    extracted_text = ""

    # Extract text from every page
    for page_number, page in enumerate(document, start=1):
        page_text = page.get_text()

        extracted_text += f"\n--- Page {page_number} ---\n"
        extracted_text += page_text

    document.close()

    return extracted_text


def chunk_text(text, chunk_size=1000, overlap=200):

    words = text.split()

    chunks = []

    current_chunk = []
    current_length = 0

    for word in words:
        word_length = len(word) + 1

        if current_length + word_length > chunk_size:
            chunks.append(" ".join(current_chunk))

            # Preserve overlapping words
            overlap_words = []

            overlap_length = 0

            for previous_word in reversed(current_chunk):
                if overlap_length + len(previous_word) + 1 > overlap:
                    break

                overlap_words.insert(0, previous_word)

                overlap_length += len(previous_word) + 1

            current_chunk = overlap_words
            current_length = overlap_length

        current_chunk.append(word)

        current_length += word_length

    # Save the remaining words
    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks


# Test the function

if __name__ == "__main__":
    pdf_path = "documents/sample.pdf"

    text = extract_text_from_pdf(pdf_path)

    chunks = chunk_text(text)

    print("Total characters:", len(text))
    print("Total chunks:", len(chunks))

    print("\nFirst chunk:\n")
    print(chunks[0])

    print("\nSecond chunk:\n")
    print(chunks[1])

    print("\nFirst chunk length:", len(chunks[0]))
    print("Second chunk length:", len(chunks[1]))
