from pathlib import Path
from pypdf import PdfReader

pdf_path = Path("documents/ece_notes.pdf")

if not pdf_path.exists():
    print(f"PDF not found: {pdf_path}")
    print("Check that the PDF is inside the documents folder.")
    raise SystemExit

reader = PdfReader(str(pdf_path))

print(f"Number of pages: {len(reader.pages)}")

all_text = ""

for page_number, page in enumerate(reader.pages, start=1):
    page_text = page.extract_text() or ""
    all_text += f"\n--- Page {page_number} ---\n"
    all_text += page_text

print("\nFirst 3000 characters of extracted text:\n")
print(all_text[:3000])