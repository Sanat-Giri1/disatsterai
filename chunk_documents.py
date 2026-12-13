
from pathlib import Path
import re
from langchain_text_splitters import RecursiveCharacterTextSplitter

input_folder = Path("data/processed")
output_folder = Path("data/chunks")

output_folder.mkdir(parents=True, exist_ok=True)

# Remove old chunks to avoid mixing old and new formats
for old_file in output_folder.glob("*.txt"):
    old_file.unlink()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    separators=["\n\n", "\n", ". ", " ", ""]
)

total_chunks = 0

for file_path in input_folder.glob("*.txt"):
    print(f"\nProcessing: {file_path.name}")

    text = file_path.read_text(encoding="utf-8")

    # Extract individual PDF pages using page markers
    pages = re.split(r"--- Page (\d+) ---", text)

    document_chunks = 0

    # Each page number is followed by its page text
    for i in range(1, len(pages), 2):
        page_number = int(pages[i])
        page_text = pages[i + 1].strip()

        if not page_text:
            continue

        chunks = splitter.split_text(page_text)

        for chunk_number, chunk in enumerate(chunks, start=1):
            chunk_file = (
                f"{file_path.stem}_page_{page_number}"
                f"_chunk_{chunk_number}.txt"
            )

            output_file = output_folder / chunk_file
            output_file.write_text(chunk, encoding="utf-8")

            document_chunks += 1

    print(f"Chunks created: {document_chunks}")
    total_chunks += document_chunks

print("\nPage-aware chunking completed!")
print("Total chunks:", total_chunks)
