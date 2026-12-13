
from pathlib import Path
from pypdf import PdfReader

input_folder = Path("data/raw")
output_folder = Path("data/processed")

output_folder.mkdir(parents=True, exist_ok=True)

for pdf_file in input_folder.glob("*.pdf"):
    print(f"\nProcessing: {pdf_file.name}")

    reader = PdfReader(str(pdf_file))
    extracted_text = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        if text.strip():
            extracted_text.append(
                f"\n--- Page {page_number} ---\n{text}"
            )

    full_text = "\n".join(extracted_text)

    output_file = output_folder / f"{pdf_file.stem}.txt"
    output_file.write_text(full_text, encoding="utf-8")

    print(f"Pages: {len(reader.pages)}")
    print(f"Characters extracted: {len(full_text)}")
    print(f"Saved: {output_file}")

print("\nAll PDFs processed!")
