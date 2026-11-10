
import csv
import json
import time
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer, CrossEncoder


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
EXPERIMENT_DIR = BASE_DIR / "experiments"

PAGES_FILE = DATA_DIR / "extracted_pages.json"
OUTPUT_FILE = EXPERIMENT_DIR / "retrieval_results.csv"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

QUESTIONS = [
    {
        "id": "Q1",
        "question": "How does the Transformer use self-attention to process input sequences?"
    },
    {
        "id": "Q2",
        "question": "What are queries, keys and values in scaled dot-product attention?"
    },
    {
        "id": "Q3",
        "question": "How does multi-head attention work in the Transformer architecture?"
    },
    {
        "id": "Q4",
        "question": "What is the main architecture and purpose of the Moshi speech-text model?"
    },
    {
        "id": "Q5",
        "question": "How does Moshi support real-time spoken dialogue?"
    },
    {
        "id": "Q6",
        "question": "What is dynamic chunking and why is it useful in hierarchical sequence modeling?"
    },
    {
        "id": "Q7",
        "question": "How does hierarchical sequence modeling process sequences at different levels?"
    },
    {
        "id": "Q8",
        "question": "What problem does the Dynamic Chunking paper attempt to address?"
    },
        {
        "id": "Q9",
        "question": "Why does the Transformer use positional encoding, and how is it calculated?"
    },
    {
        "id": "Q10",
        "question": "What is the purpose of residual connections and layer normalization in the Transformer?"
    },
    {
        "id": "Q11",
        "question": "What role does the Mimi audio tokenizer play in the Moshi architecture?"
    },
    {
        "id": "Q12",
        "question": "How does Moshi use its Inner Monologue approach during speech generation?"
    },
    {
        "id": "Q13",
        "question": "How does the proposed dynamic chunking method determine or adjust chunk boundaries?"
    },
    {
        "id": "Q14",
        "question": "What role does hierarchical structure play in the proposed sequence modeling approach?"
    },
    {
        "id": "Q15",
        "question": "What experiments and evaluation measures are used to assess the proposed dynamic chunking method?"
    }
]


# --------------------------------------------------
# LOAD PAPER PAGES
# --------------------------------------------------

def load_pages():
    with open(PAGES_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


# --------------------------------------------------
# CREATE CHUNKS
# --------------------------------------------------

def create_chunks(pages, chunk_size, overlap):
    chunks = []

    chunk_id = 0

    for page in pages:

        words = page["text"].split()

        start = 0

        while start < len(words):

            end = min(start + chunk_size, len(words))

            text = " ".join(words[start:end])

            chunks.append({
                "chunk_id": chunk_id,
                "source": page["source"],
                "page": page["page"],
                "text": text,
                "word_count": end - start
            })

            chunk_id += 1

            if end == len(words):
                break

            start = end - overlap

    return chunks


# --------------------------------------------------
# BUILD FAISS INDEX
# --------------------------------------------------

def build_index(chunks, embedding_model):

    texts = [chunk["text"] for chunk in chunks]

    embeddings = embedding_model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True
    )

    embeddings = np.asarray(
        embeddings,
        dtype="float32"
    )

    index = faiss.IndexFlatIP(embeddings.shape[1])

    index.add(embeddings)

    return index


# --------------------------------------------------
# RETRIEVE PASSAGES
# --------------------------------------------------

def retrieve(
    question,
    chunks,
    index,
    embedding_model,
    top_k
):

    start = time.perf_counter()

    query_embedding = embedding_model.encode(
        [question],
        normalize_embeddings=True
    )

    query_embedding = np.asarray(
        query_embedding,
        dtype="float32"
    )

    scores, indices = index.search(
        query_embedding,
        top_k
    )

    elapsed_ms = (
        time.perf_counter() - start
    ) * 1000

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if idx < 0:
            continue

        chunk = chunks[int(idx)]

        results.append({
            "chunk_id": chunk["chunk_id"],
            "source": chunk["source"],
            "page": chunk["page"],
            "text": chunk["text"],
            "similarity": float(score),
            "rerank_score": None
        })

    return results, elapsed_ms


# --------------------------------------------------
# RERANK PASSAGES
# --------------------------------------------------

def rerank(question, candidates, cross_encoder):

    if not candidates:
        return []

    pairs = [
        [question, item["text"]]
        for item in candidates
    ]

    scores = cross_encoder.predict(
        pairs,
        show_progress_bar=False
    )

    for item, score in zip(candidates, scores):
        item["rerank_score"] = float(score)

    candidates.sort(
        key=lambda item: item["rerank_score"],
        reverse=True
    )

    return candidates[:5]


# --------------------------------------------------
# RUN ONE RETRIEVAL CONFIGURATION
# --------------------------------------------------

def run_configuration(
    setting_name,
    chunk_size,
    overlap,
    retrieve_k,
    use_reranker,
    pages,
    embedding_model,
    cross_encoder=None
):

    print("\n" + "=" * 60)
    print("RUNNING:", setting_name)
    print("=" * 60)

    chunks = create_chunks(
        pages,
        chunk_size,
        overlap
    )

    print("Chunk size:", chunk_size)
    print("Overlap:", overlap)
    print("Total chunks:", len(chunks))

    index = build_index(
        chunks,
        embedding_model
    )

    print("FAISS index built successfully.")

    rows = []

    for question_data in QUESTIONS[8:]:

        question_id = question_data["id"]
        question = question_data["question"]

        print("\nQuestion:", question_id)
        print(question)

        candidates, retrieval_ms = retrieve(
            question,
            chunks,
            index,
            embedding_model,
            retrieve_k
        )

        if use_reranker:

            rerank_start = time.perf_counter()

            final_results = rerank(
                question,
                candidates,
                cross_encoder
            )

            rerank_ms = (
                time.perf_counter() - rerank_start
            ) * 1000

        else:

            final_results = candidates[:5]
            rerank_ms = 0.0

        total_ms = retrieval_ms + rerank_ms

        print("Retrieval time:", round(retrieval_ms, 2), "ms")
        print("Reranking time:", round(rerank_ms, 2), "ms")

        for rank, item in enumerate(
            final_results,
            start=1
        ):

            print(
                f"Rank {rank}: "
                f"{item['source']} | "
                f"Page {item['page']} | "
                f"Similarity {item['similarity']:.4f}"
            )

            if item["rerank_score"] is not None:
                print(
                    "Rerank score:",
                    round(item["rerank_score"], 4)
                )

            rows.append({
                "question_id": question_id,
                "question": question,
                "setting": setting_name,
                "chunk_size": chunk_size,
                "overlap": overlap,
                "retrieve_k": retrieve_k,
                "reranking": use_reranker,
                "rank": rank,
                "source": item["source"],
                "page": item["page"],
                "similarity_score": round(
                    item["similarity"], 6
                ),
                "rerank_score": (
                    round(item["rerank_score"], 6)
                    if item["rerank_score"] is not None
                    else "not applicable"
                ),
                "retrieval_ms": round(retrieval_ms, 2),
                "reranking_ms": round(rerank_ms, 2),
                "total_ms": round(total_ms, 2),
                "retrieved_text": item["text"]
            })

    return rows


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

def save_results(rows):

    fields = [
        "question_id",
        "question",
        "setting",
        "chunk_size",
        "overlap",
        "retrieve_k",
        "reranking",
        "rank",
        "source",
        "page",
        "similarity_score",
        "rerank_score",
        "retrieval_ms",
        "reranking_ms",
        "total_ms",
        "retrieved_text"
    ]

    file_exists = OUTPUT_FILE.exists()

    with open(
        OUTPUT_FILE,
        "a",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        if not file_exists:
            writer.writeheader()

        writer.writerows(rows)

    print("\nSaved retrieval results to:")
    print(OUTPUT_FILE)


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    EXPERIMENT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    pages = load_pages()

    print("Total paper pages:", len(pages))

    print("\nLoading embedding model...")

    embedding_model = SentenceTransformer(
        EMBEDDING_MODEL
    )

    print("Embedding model loaded.")

    print("\nLoading cross-encoder reranker...")

    cross_encoder = CrossEncoder(
        RERANKER_MODEL
    )

    print("Reranker loaded.")

    all_results = []

    # Configuration A:
    # Original 500-word chunks, top 5, no reranking.

    all_results.extend(
        run_configuration(
            setting_name="A_baseline",
            chunk_size=500,
            overlap=100,
            retrieve_k=5,
            use_reranker=False,
            pages=pages,
            embedding_model=embedding_model
        )
    )

    # Configuration B:
    # Smaller 250-word chunks, top 5, no reranking.

    all_results.extend(
        run_configuration(
            setting_name="B_small_chunks",
            chunk_size=250,
            overlap=50,
            retrieve_k=5,
            use_reranker=False,
            pages=pages,
            embedding_model=embedding_model
        )
    )

    # Configuration C:
    # Retrieve 10 candidates and rerank to top 5.

    all_results.extend(
        run_configuration(
            setting_name="C_reranked",
            chunk_size=500,
            overlap=100,
            retrieve_k=10,
            use_reranker=True,
            pages=pages,
            embedding_model=embedding_model,
            cross_encoder=cross_encoder
        )
    )

    save_results(all_results)

    print("\n" + "=" * 60)
    print("RETRIEVAL EXPERIMENT COMPLETED")
    print("=" * 60)

    print("Questions:", len(QUESTIONS))
    print("Configurations: 3")
    print("Expected result rows:", len(QUESTIONS) * 3 * 5)
    print("Actual result rows:", len(all_results))


if __name__ == "__main__":
    main()
