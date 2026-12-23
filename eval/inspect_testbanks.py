"""Quickly inspect textbook Test Bank PDFs to see how MCQs and answer keys are formatted."""
from pathlib import Path
import fitz

REF = Path(r"D:\Saeed\Materials\Refrences")
TEST_BANKS = [
    REF / "Physics" / "Serway" / "Serway Test_Bank.pdf",
    REF / "Physics" / "Giancoli" / "Giancoli Test Bank.pdf",
    REF / "Physics" / "Haliday" / "Halliday Test Bank.pdf",
    REF / "Chemistry" / "Zumdahl Ninth Edition Test Bank.pdf",
]

for p in TEST_BANKS:
    print("=" * 80)
    print(f"FILE: {p.name} (exists={p.exists()})")
    if not p.exists():
        continue
    doc = fitz.open(p)
    print(f"Pages: {len(doc)}")
    for idx in [5, 10, 20]:
        if idx < len(doc):
            txt = doc[idx].get_text("text")
            print(f"--- Page {idx+1} (len={len(txt)}) ---")
            print(txt[:900])
    doc.close()
