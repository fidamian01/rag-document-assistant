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


# Test the function
if __name__ == "__main__":
    pdf_path = "documents/sample.pdf"

    text = extract_text_from_pdf(pdf_path)

    print(text[:2000])

    print("\nTotal characters extracted:", len(text))
