
from pathlib import Path
from pypdf import PdfReader

folder = Path("data/raw")

for pdf in folder.glob("*.pdf"):
    reader = PdfReader(str(pdf))
    
    text = ""
    for page in reader.pages[:5]:
        text += page.extract_text() or ""

    print("\n" + "=" * 60)
    print("PDF:", pdf.name)
    print("Pages:", len(reader.pages))
    print("Extracted characters (first 5 pages):", len(text))
    
    if len(text.strip()) > 100:
        print("STATUS: TEXT AVAILABLE")
        print("Preview:", text[:200].replace("\n", " "))
    else:
        print("STATUS: POSSIBLY SCANNED - NEEDS CHECKING")
