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
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


# Test the function
if __name__ == "__main__":
    pdf_path = "documents/sample.pdf"

    text = extract_text_from_pdf(pdf_path)

    chunks = chunk_text(text)
    print("\nOverlap Verified:", chunks[0][-200:] == chunks[1][:200])

    print("Total characters :", len(text))
    print("Total chunks:", len(chunks))

    print("\nFirst chunk:\n")
    print(chunks[0])

    print("\nSecond chunk:\n")
    print(chunks[1])
