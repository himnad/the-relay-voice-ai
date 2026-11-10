import pymupdf
from pathlib import Path
import json

PAPERS_DIR = Path(__file__).resolve().parent.parent / "papers"
OUTPUT_DIR = PAPERS_DIR.parent / "data"
OUTPUT_DIR.mkdir(exist_ok=True)

def extract_papers():
    all_pages = []
    for pdf_path in PAPERS_DIR.glob("*.pdf"):
        print("\nProcessing:", pdf_path.name)
        doc = pymupdf.open(pdf_path)
        for page_num, page in enumerate(doc, start=1):
            text = page.get_text().strip()
            if text:
                all_pages.append({
                    "source": pdf_path.name,
                    "page": page_num,
                    "text": text
                })
        print("Pages extracted:", len(doc))
        doc.close()
    output_file = OUTPUT_DIR / "extracted_pages.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(all_pages, f, ensure_ascii=False, indent=2)
    print("\nTotal pages extracted:", len(all_pages))
    print("Saved to:", output_file)

if __name__ == "__main__":
    extract_papers()
