
import json
import faiss
from pathlib import Path
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

CHUNKS_FILE = DATA_DIR / "chunks.json"
INDEX_FILE = DATA_DIR / "faiss.index"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def retrieve(question, top_k=5):
    # Load chunks and FAISS index
    with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    index = faiss.read_index(str(INDEX_FILE))

    # Load embedding model
    model = SentenceTransformer(MODEL_NAME)

    # Convert question into an embedding
    query_embedding = model.encode(
        [question],
        normalize_embeddings=True
    ).astype("float32")

    # Retrieve most similar chunks
    scores, indices = index.search(query_embedding, top_k)

    print("\nQUESTION:", question)
    print("\nRETRIEVED PASSAGES:")

    for rank, (score, idx) in enumerate(
        zip(scores[0], indices[0]), start=1
    ):
        if idx < 0:
            continue

        chunk = chunks[idx]

        print(f"\n--- Result {rank} ---")
        print("Source:", chunk["source"])
        print("Page:", chunk["page"])
        print("Similarity:", round(float(score), 4))
        print("Text:", chunk["text"][:800])


if __name__ == "__main__":
    question = input("Enter your question: ")
    retrieve(question)
