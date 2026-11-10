
import os
import json
from pathlib import Path
from contextlib import asynccontextmanager

import faiss
import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from groq import Groq

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

load_dotenv(BASE_DIR / ".env")

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
GROQ_MODEL = "openai/gpt-oss-20b"

# Resources loaded once when the API starts
resources = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise RuntimeError("GROQ_API_KEY is missing")

    with open(DATA_DIR / "chunks.json", encoding="utf-8") as f:
        resources["chunks"] = json.load(f)

    resources["index"] = faiss.read_index(
        str(DATA_DIR / "faiss.index")
    )

    resources["embedding_model"] = SentenceTransformer(MODEL_NAME)
    resources["groq"] = Groq(api_key=api_key)

    yield

    resources.clear()


app = FastAPI(
    title="The Relay API",
    description="Research-grounded LLM pipeline",
    version="1.0",
    lifespan=lifespan
)


class Question(BaseModel):
    question: str


def retrieve_context(question, top_k=5):
    model = resources["embedding_model"]

    embedding = model.encode(
        [question],
        normalize_embeddings=True
    ).astype("float32")

    scores, indices = resources["index"].search(
        embedding, top_k
    )

    passages = []

    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue

        chunk = resources["chunks"][idx]

        passages.append({
            "source": chunk["source"],
            "page": chunk["page"],
            "similarity": round(float(score), 4),
            "text": chunk["text"]
        })

    return passages


@app.get("/")
def home():
    return {
        "message": "Welcome to The Relay API",
        "status": "running"
    }


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/ask")
def ask(request: Question):
    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty"
        )

    passages = retrieve_context(question)

    if not passages:
        raise HTTPException(
            status_code=404,
            detail="No relevant research passages found"
        )

    context = "\n\n".join(
        f"Source: {p['source']}, Page: {p['page']}\n"
        f"Content: {p['text']}"
        for p in passages
    )

    prompt = f"""
You are a research assistant.

Answer the question using only the research
passages provided below.

Rules:
1. Do not invent information.
2. If the passages do not support an answer,
   clearly say that the information is not available.
3. Cite the paper name and page number for claims.

Research passages:
{context}

Question:
{question}
"""

    def generate():
        stream = resources["groq"].chat.completions.create(
            model=GROQ_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_completion_tokens=1024,
            reasoning_effort="low",
            stream=True,
            include_reasoning=False
        )

        for chunk in stream:
            if chunk.choices:
                content = chunk.choices[0].delta.content

                if content:
                    yield content

    return StreamingResponse(
        generate(),
        media_type="text/plain"
    )
