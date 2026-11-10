# The Relay

A small Python project that tests how a research-grounded AI system behaves when the backend is slow, failing, or rate-limited.

Getting a model to answer a question is the easy part. The harder questions are where the answer comes from, how fast it reaches the user, and what happens when the service is under pressure. The Relay explores those questions.

## What it does

- **Retrieval from research papers:** finds relevant passages before answering.
- **Streaming answers:** uses the Groq API to generate responses token by token.
- **Reliability testing:** measures what happens when requests are delayed, fail, or hit rate limits.

To avoid loading the real API, I also built a small simulated backend for traffic experiments.

## How it works

```text
Research papers (PDFs)
        |
Text extraction
        |
Chunking
        |
Embeddings (Sentence Transformers)
        |
FAISS index
        |
User question -> retrieve relevant context
        |
Groq API (streaming)
        |
Answer
```

Next to this pipeline, a FastAPI stand-in service simulates delays, failures, refusals, concurrent requests, and rate limits.

## Papers used

1. **Attention Is All You Need**: the Transformer and self-attention.
2. **Moshi: A Speech-Text Foundation Model for Real-Time Dialogue**: real-time spoken dialogue systems.
3. **Dynamic Chunking for End-to-End Hierarchical Sequence Modeling**: dynamic chunking and hierarchical modeling.

Each paper is split into overlapping chunks, embedded, and stored in a FAISS index.

## Experiments

**1. Retrieval.** I compared three setups: baseline, smaller chunks, and reranking. I looked at retrieved passages, answer quality, citation support, and latency.

**2. Real API.** I tested streaming with the `openai/gpt-oss-20b` model on Groq and recorded Time to First Token (TTFT), total response time, response status, and the rate-limit details in provider headers.

**3. Stand-in service.** The FastAPI service simulates processing delays, random failures, rate-limit responses, refusals, and higher latency under concurrent load.

**4. Load testing.** I tried three traffic patterns:

- **Steady:** requests arrive at a regular pace.
- **Burst:** many requests arrive at once.
- **Sustained overload:** requests keep arriving faster than the service can handle.

## Tech stack

| Part | Tool |
|---|---|
| Language | Python |
| LLM API | Groq (GPT-OSS-20B) |
| Embeddings | Sentence Transformers |
| Vector search | FAISS |
| Backend simulation | FastAPI + Uvicorn |
| Data processing | Pandas, NumPy |
| PDF extraction | PyMuPDF |

## Project structure

```text
The-Relay/
├── papers/                  # Research papers
├── src/
│   ├── extract_papers.py    # Extract text from PDFs
│   ├── chunk_papers.py      # Split text into chunks
│   ├── build_index.py       # Build the FAISS index
│   ├── retrieve.py          # Retrieve relevant passages
│   ├── answer_experiment.py
│   ├── retrieval_experiment.py
│   ├── standin_service.py   # Simulated backend
│   ├── load_test.py         # Load testing
│   └── ...                  # Other experiment scripts
├── data/                    # Extracted text, chunks, index
├── experiments/             # Experiment outputs and CSVs
├── results.csv              # Request-level results
├── requirements.txt
├── README.md
└── The_Relay_Final_Report.pdf
```

## Getting started

1. Clone the repository:

```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>
```

2. Create and activate a virtual environment:

```bash
python -m venv venv
venv\Scripts\activate     # Windows
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Add your Groq API key to a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
```

Never commit this file or share your key.

5. Build the index:

```bash
python -m src.extract_papers
python -m src.chunk_papers
python -m src.build_index
```

6. Start the simulated service, and run load tests from a second terminal:

```bash
python -m uvicorn src.standin_service:app --host 127.0.0.1 --port 8002
```

## What I learned

- Chunk size and retrieval strategy directly affect the quality of the context.
- A model should decline to answer when the evidence doesn't support one.
- Streaming and TTFT matter a lot for real-time apps.
- Backend latency and concurrency shape the user experience.
- Rate limits, retries, and failure handling need to be designed in, not added later.

A more advanced retrieval method is not automatically better. Reranking, for example, can pick better passages, but it also adds processing time.

## Limitations

This is an experimental prototype, not a production voice assistant. It does not include a full microphone-to-microphone conversation loop.

Some provider limits and failure cases were not measured on the real API. The load tests ran against the stand-in service, so those results should not be read as real Groq performance.

## Final note

I built The Relay to understand what happens behind an AI app after a user sends a question. It let me study retrieval, LLM integration, streaming, latency, and reliability together instead of as separate topics.

---

**Author:** Akhil Himnad
**Focus:** ML Engineering, Retrieval Systems, LLM Integration, Backend Reliability
