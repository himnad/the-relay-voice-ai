import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = BASE_DIR / "data" / "extracted_pages.json"
OUTPUT_FILE = BASE_DIR / "data" / "chunks.json"

CHUNK_SIZE = 500
OVERLAP = 100

def create_chunks():
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        pages = json.load(f)
    chunks = []
    chunk_id = 0
    for page in pages:
        words = page["text"].split()
        start = 0
        while start < len(words):
            end = min(start + CHUNK_SIZE, len(words))
            chunk_text = " ".join(words[start:end])
            chunks.append({
                "chunk_id": chunk_id,
                "source": page["source"],
                "page": page["page"],
                "text": chunk_text,
                "word_count": end - start
            })
            chunk_id += 1
            if end == len(words):
                break
            start = end - OVERLAP
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)
    print("Total chunks:", len(chunks))
    print("Saved to:", OUTPUT_FILE)
    print("Chunk size:", CHUNK_SIZE, "words")
    print("Overlap:", OVERLAP, "words")

if __name__ == "__main__":
    create_chunks()
