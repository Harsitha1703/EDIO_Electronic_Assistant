import pymupdf
import re
from pathlib import Path

books_folder = Path("data/books")
output_folder = Path("data/processed")

output_folder.mkdir(parents=True, exist_ok=True)

def clean_text(text):
    # Remove URLs
    text = re.sub(r'https?://\S+|www\.\S+', '', text)

    # Remove common publishing boilerplate
    unwanted_phrases = [
        "for more information or feedback",
        "low cost print version",
        "latest edition",
        "published by",
    ]

    lines = text.splitlines()
    cleaned_lines = []

    for line in lines:
        if any(phrase in line.lower() for phrase in unwanted_phrases):
            continue
        cleaned_lines.append(line)

    return "\n".join(cleaned_lines)


for pdf_file in books_folder.glob("*.pdf"):

    doc = pymupdf.open(pdf_file)
    all_text = ""

    for page_number, page in enumerate(doc):

        page_text = page.get_text()

        page_text = clean_text(page_text)

        all_text += f"\n--- Page {page_number + 1} ---\n"
        all_text += page_text

    output_file = output_folder / f"{pdf_file.stem}.txt"

    output_file.write_text(all_text, encoding="utf-8")

    print("Saved:", output_file.name)

    doc.close()

print("\nAll books processed!")