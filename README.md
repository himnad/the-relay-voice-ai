\# The Relay 

\### A Small Experiment in Building a Reliable, Research-Grounded AI Voice Pipeline



The Relay is a Python-based project built to explore how an AI system can retrieve information from research papers, generate responses in real time, and handle situations where the backend becomes slow, overloaded, or rate-limited.



The idea behind this project is simple: getting an AI model to generate an answer is only one part of building a reliable AI application. We also need to think about where the information comes from, how quickly the response reaches the user, and what happens when the service is under pressure.



That's what I explored through this project.



\## What does the project do?



The project brings together three main parts:



\- \*\*Research-based retrieval:\*\* Finds relevant information from research papers before generating an answer.

\- \*\*AI response generation:\*\* Uses the Groq API to generate responses with streaming.

\- \*\*Service reliability testing:\*\* Studies how the system behaves when requests are delayed, fail, or exceed rate limits.



I also built a small simulated backend to experiment with different traffic conditions without putting unnecessary load on the real API.



\## How it works



The overall workflow looks like this:



```text

Research Papers (PDFs)

&#x20;       |

&#x20;       v

Text Extraction

&#x20;       |

&#x20;       v

Text Chunking

&#x20;       |

&#x20;       v

Sentence Transformers

&#x20;       |

&#x20;       v

FAISS Vector Index

&#x20;       |

&#x20;       v

User Question

&#x20;       |

&#x20;       v

Relevant Context Retrieval

&#x20;       |

&#x20;       v

Groq API (Streaming)

&#x20;       |

&#x20;       v

Generated Response

```



Alongside this pipeline, a FastAPI-based stand-in service simulates delays, failures, refusals, concurrent requests, and rate limits.



\## Research papers used



I used three papers as the knowledge source for the retrieval experiments:



1\. \*\*Attention Is All You Need\*\* – Understanding the Transformer architecture and self-attention.

2\. \*\*Moshi: A Speech-Text Foundation Model for Real-Time Dialogue\*\* – Exploring real-time spoken dialogue systems.

3\. \*\*Dynamic Chunking for End-to-End Hierarchical Sequence Modeling\*\* – Understanding dynamic chunking and hierarchical sequence modelling.



The papers are extracted, divided into smaller overlapping chunks, converted into embeddings, and stored in a FAISS index.



\## Experiments I performed



I wanted to understand not just whether the pipeline works, but also how it behaves under different conditions.



\### 1. Retrieval experiments



I compared three retrieval configurations:



\- Baseline retrieval.

\- Smaller text chunks.

\- Retrieval with reranking.



I compared the retrieved information, answer quality, citation support, and response latency.



\### 2. Real API testing



I integrated the Groq API using the `openai/gpt-oss-20b` model and tested streaming responses.



I recorded metrics such as:



\- Time to First Token (TTFT).

\- Total response time.

\- API response status.

\- Rate-limit information available from provider headers.



\### 3. Stand-in service testing



I created a FastAPI service to simulate backend behaviour, including:



\- Processing delays.

\- Random failures.

\- Rate-limit responses.

\- Refusals.

\- Increased latency under concurrent load.



\### 4. Load testing



I tested three traffic patterns:



\- \*\*Steady traffic:\*\* Requests arrive at a regular pace.

\- \*\*Burst traffic:\*\* Multiple requests arrive together.

\- \*\*Sustained overload:\*\* Requests continue to arrive faster than the service can comfortably handle.



The results helped me understand how latency, success rates, and rate-limit errors change as traffic increases.



\## Technology stack



| Component | Technology |

|---|---|

| Language | Python |

| LLM API | Groq |

| Model | GPT-OSS-20B |

| Embeddings | Sentence Transformers |

| Vector search | FAISS |

| Backend simulation | FastAPI |

| Server | Uvicorn |

| Data processing | Pandas, NumPy |

| PDF extraction | PyMuPDF |



\## Project structure



```text

The-Relay/

│

├── papers/                 # Research papers

│

├── src/

│   ├── extract\_papers.py   # Extract text from PDFs

│   ├── chunk\_papers.py     # Split text into chunks

│   ├── build\_index.py      # Build FAISS index

│   ├── retrieve.py         # Retrieve relevant passages

│   ├── answer\_experiment.py

│   ├── retrieval\_experiment.py

│   ├── standin\_service.py  # Simulated backend

│   ├── load\_test.py        # Load testing

│   └── ...                 # Other experiment scripts

│

├── data/                   # Extracted text, chunks and index

├── experiments/            # Experiment outputs and CSV files

├── results.csv             # Recorded request-level results

├── requirements.txt

├── README.md

└── The\_Relay\_Final\_Report.pdf

```



\## Getting started



\### 1. Clone the repository



```bash

git clone https://github.com/YOUR\_USERNAME/the-relay-voice-ai.git

cd the-relay-voice-ai

```



\### 2. Create a virtual environment



```bash

python -m venv venv

```



Activate it on Windows:



```cmd

venv\\Scripts\\activate

```



\### 3. Install dependencies



```bash

pip install -r requirements.txt

```



\### 4. Configure the Groq API key



Create a `.env` file in the project root:



```env

GROQ\_API\_KEY=your\_groq\_api\_key

```



Never commit your `.env` file or expose your API key.



\### 5. Run the experiments



Run the relevant scripts from the project root:



```bash

python -m src.extract\_papers

python -m src.chunk\_papers

python -m src.build\_index

```



For the simulated service:



```bash

python -m uvicorn src.standin\_service:app --host 127.0.0.1 --port 8002

```



Keep the service running in one terminal while executing the load tests from another terminal.



\## What I learned



This project helped me understand that building an AI application involves much more than connecting an LLM API.



Some of the important things I explored were:



\- How chunk size and retrieval strategy affect the quality of retrieved context.

\- Why a model should avoid answering when the available evidence does not support an answer.

\- Why streaming and Time to First Token matter in real-time applications.

\- How backend latency and concurrency affect user experience.

\- Why rate limits, retries, and failure handling need to be considered when designing AI services.



One important observation was that a more sophisticated retrieval strategy does not automatically produce a better or faster system. Reranking, for example, can improve passage selection but also adds processing time.



\## Limitations



This is an experimental prototype, not a production-ready voice assistant.



The project focuses on research retrieval, streamed text generation, backend simulation, and service reliability. It does not implement a complete microphone-to-microphone voice conversation system.



Some provider limits and failure scenarios were not fully measured on the real API. The stand-in service was used for controlled load experiments, and simulated results should not be interpreted as actual Groq service performance.



\## Final note



I built The Relay to get a better understanding of what happens behind an AI application after a user sends a question.



It was a practical way to explore retrieval, LLM integration, streaming, latency, and backend reliability together rather than studying them as completely separate topics.



\---



\*\*Author:\*\* Akhil Himnad  

\*\*Project:\*\* The Relay  

\*\*Focus:\*\* ML Engineering | Retrieval Systems | LLM Integration | Backend Reliability



