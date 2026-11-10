import asyncio
import random
import time
from collections import deque

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

app = FastAPI(title="The Relay - Stand-in Model Service")

# Simulation configuration
BASE_LATENCY = 0.8
TOKENS_PER_SECOND = 25
MAX_REQUESTS_PER_MINUTE = 10
FAILURE_RATE = 0.05

# Runtime tracking
request_times = deque()
active_requests = 0

SAMPLE_ANSWER = (
    "Self-attention allows every token to interact with other tokens "
    "in a sequence. It calculates attention scores using queries and keys, "
    "then uses these scores to combine value vectors. This helps the "
    "Transformer capture long-range dependencies."
)


@app.get("/")
async def home():
    return {
        "service": "The Relay Stand-in Model",
        "status": "running",
        "model": "standin-v1"
    }


@app.get("/health")
async def health():
    now = time.monotonic()

    while request_times and now - request_times[0] > 60:
        request_times.popleft()

    return {
        "status": "healthy",
        "active_requests": active_requests,
        "requests_in_window": len(request_times)
    }


@app.post("/generate")
async def generate(request: Request):
    global active_requests

    data = await request.json()
    prompt = data.get("prompt", "")

    if not prompt:
        return JSONResponse(
            status_code=400,
            content={"error": "Prompt is required"}
        )

    now = time.monotonic()

    # Remove requests older than one minute
    while request_times and now - request_times[0] > 60:
        request_times.popleft()

    # Simulate per-minute rate limiting
    if len(request_times) >= MAX_REQUESTS_PER_MINUTE:
        return JSONResponse(
            status_code=429,
            content={
                "error": "Rate limit exceeded",
                "retry_after": 10
            },
            headers={"Retry-After": "10"}
        )

    request_times.append(now)

    # Simulate temporary provider failures
    if random.random() < FAILURE_RATE:
        return JSONResponse(
            status_code=503,
            content={"error": "Simulated service unavailable"}
        )

    active_requests += 1

    # More concurrent requests produce additional latency
    load_delay = max(0, active_requests - 1) * 0.4
    total_delay = BASE_LATENCY + load_delay

    # Simulate refusal for selected prompts
    if "refuse" in prompt.lower():
        answer = (
            "I cannot provide an answer because the requested "
            "information is not supported by the available evidence."
        )
    else:
        answer = SAMPLE_ANSWER

    async def stream_answer():
        global active_requests

        try:
            # Simulate initial model processing latency
            await asyncio.sleep(total_delay)

            # Stream the answer piece by piece
            for word in answer.split():
                yield word + " "
                await asyncio.sleep(1 / TOKENS_PER_SECOND)

        finally:
            # Decrease active count only after streaming finishes
            active_requests -= 1

    return StreamingResponse(
        stream_answer(),
        media_type="text/plain",
        headers={
            "X-Model": "standin-v1",
            "X-Simulated-Latency": str(total_delay)
        }
    )
