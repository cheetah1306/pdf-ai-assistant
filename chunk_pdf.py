from pathlib import Path
from pypdf import PdfReader
import json

pdf_path = Path("documents/ece_notes.pdf")
output_path = Path("documents/chunks.json")

reader = PdfReader(str(pdf_path))

full_text = ""

for page in reader.pages:
    full_text += (page.extract_text() or "") + "\n"

chunk_size = 1000
overlap = 200

chunks = []

start = 0

while start < len(full_text):
    end = start + chunk_size
    chunk_text = full_text[start:end].strip()

    if chunk_text:
        chunks.append({
            "chunk_id": len(chunks),
            "text": chunk_text
        })

    start += chunk_size - overlap

with open(output_path, "w", encoding="utf-8") as file:
    json.dump(chunks, file, indent=2, ensure_ascii=False)

print(f"Created {len(chunks)} chunks.")
print(f"Saved to: {output_path}")